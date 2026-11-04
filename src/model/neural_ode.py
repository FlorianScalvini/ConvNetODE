"""
Neural ODE-based longitudinal brain MRI registration model.

Architecture overview
---------------------
The module is built around three tightly coupled classes that together
implement a continuous-time deformable registration pipeline:

1. **VelocityNet** – a time-conditioned 3-D U-Net that takes the
   concatenation of the source image, the currently warped image, and the
   target image as input and predicts a dense 3-D velocity field ``v(t)``.
   Temporal context (current integration time *t*, start age *tA*, end age
   *tB*) is encoded with sinusoidal embeddings and injected into every
   encoder / decoder block through a shared time MLP.

2. **ODEFunction** – wraps :class:`VelocityNet` as the right-hand side
   ``f(t, φ_t)`` of the neural ODE ``dφ/dt = v(t, φ_t)``.  At each
   solver evaluation it also accumulates a velocity regularisation loss
   (e.g. :class:`monai.losses.DiffusionLoss`) along the trajectory.

3. **LongitudinalODERegistration** – the top-level ``nn.Module`` consumed
   by the Lightning training loop.  It integrates :class:`ODEFunction`
   from *ages[0]* to *ages[-1]* using the RK4 solver from
   `torchdiffeq <https://github.com/rtqichen/torchdiffeq>`_ and returns
   the full deformation trajectory (one field per acquisition age) together
   with the cumulative regularisation loss.

Coordinate convention
---------------------
Images use shape ``(B, C, D, H, W)``. Deformation grids and velocity fields
use ``(B, 3, D, H, W)``. ``phi_t`` is an absolute sampling grid in normalized
``[-1, 1]`` coordinates, with its three channels ordered for
``grid_sample``. Voxel displacement fields are relative to the identity grid
and use spatial component order ``(D, H, W)``. The identity grid is produced
by :func:`utils.registration.generate_grid3d_tensor`.

Author : Florian Scalvini
"""

# --- Third-party ---
import monai
import torch
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm
from torchdiffeq import odeint_adjoint as odeint

# --- Local ---
import utils.registration as registration
from losses.losses import NonDetJacobianPenalty
from .unet import EncoderUnet, UnetUpBlock
from .time_encoding import SinusoidalPositionEmbeddings


# ──────────────────────────────────────────────────────────────────────────────
#  Top-level registration model
# ──────────────────────────────────────────────────────────────────────────────

class LongitudinalODERegistration(nn.Module):
    """Longitudinal registration model driven by a neural ODE.

    Given a pair of images and a sorted sequence of acquisition ages, the
    model integrates a time-varying velocity field from ``ages[0]`` to
    ``ages[-1]`` and returns the deformation trajectories together with
    the cumulative regularisation loss.

    Parameters
    ----------
    shape : list of int
        Spatial dimensions ``[D, H, W]`` of the input volumes.
    step_time : float
        Fixed step size passed to the RK4 ODE solver.  Smaller values
        increase accuracy at the cost of more :class:`VelocityNet` forward
        passes per training step.
    """

    def __init__(self, shape: list[int] = [192, 224, 192], step_time: float = 0.05) -> None:
        """Build the velocity network and configure its fixed RK4 step size."""
        super().__init__()
        self.velocity_net = VelocityNet(shape=shape)
        output_layer = self.velocity_net.reg_head[-1]
        if not isinstance(output_layer, nn.Conv3d):
            raise TypeError("VelocityNet.reg_head must end with a Conv3d layer")
        # Start the ODE close to the identity: a large random initial velocity
        # can create folded deformations before the model has learned anything.
        nn.init.normal_(output_layer.weight, mean=0.0, std=1e-3)
        if output_layer.bias is not None:
            nn.init.zeros_(output_layer.bias)
        for module in self.velocity_net.modules():
            if isinstance(module, nn.Conv3d) and module is not output_layer:
                spectral_norm(module, n_power_iterations=1)
        self.jacobian_loss = NonDetJacobianPenalty(temperature=0.02)
        self.step_time = step_time

    def forward(
        self,
        imageA: torch.Tensor,
        imageB: torch.Tensor,
        ages: torch.Tensor,
        ages_target: torch.Tensor,
        grid: torch.Tensor,
        loss_v: nn.Module = monai.losses.DiffusionLoss(normalize=True), # type: ignore
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Integrate the velocity field over *ages* and return deformation trajectories.

        Parameters
        ----------
        imageA : torch.Tensor
            Source (baseline) image of shape ``(B, 1, D, H, W)``.
        imageB : torch.Tensor
            Target (follow-up) image of shape ``(B, 1, D, H, W)``.
        ages : torch.Tensor
            Sorted integration times of shape ``(N,)``.  ``ages[0]`` is the
            starting age *t₀* and ``ages[-1]`` is the final age.
        grid : torch.Tensor
            Identity grid of shape ``(B, 3, D, H, W)`` with coordinates in
            ``[-1, 1]``, used as the initial deformation state ``φ₀``.
        loss_v : nn.Module
            Velocity regularisation loss applied at each ODE evaluation
            step (default: :class:`monai.losses.DiffusionLoss`).

        Returns
        -------
        phi_traj : torch.Tensor
            Deformation field at each integration time, shape
            ``(N, B, 3, D, H, W)``.
        loss_reg : torch.Tensor
            Cumulative velocity regularisation loss at each requested time,
            with shape ``(N,)``.
        loss_jac : torch.Tensor
            Cumulative Jacobian regularisation loss at each requested time,
            with shape ``(N,)``.
        """
        ode_func = ODEFunction(
            self.velocity_net,
            imageA,
            imageB,
            ages[0],
            ages_target,
            identity_grid=grid,
            loss_jac=self.jacobian_loss,
            loss_v=loss_v,
        )
        zero = imageA.new_zeros(())
        phi_traj, loss_reg_traj, loss_jac_traj = odeint(
            ode_func,
            (
                grid,
                zero,
                zero.clone(),
            ),  # initial state: (phi=Id, loss_reg = 0, loss_jac = 0)
            ages,
            method="rk4",
            options={"step_size": self.step_time},
        )
        return phi_traj, loss_reg_traj[-1], loss_jac_traj[-1]


# ──────────────────────────────────────────────────────────────────────────────
#  ODE right-hand side
# ──────────────────────────────────────────────────────────────────────────────

class ODEFunction(nn.Module):
    """Right-hand side of the neural ODE and regularization integrals.

    The state is ``(phi_t, loss_reg_acc, loss_jac_acc)``. The first item is
    the evolving absolute deformation map; the other two are scalar
    accumulated velocity and Jacobian penalties.

    Parameters
    ----------
    vnet : nn.Module
        Velocity network that predicts a field from time and the source,
        warped-source, and target images. The field is sampled at ``phi_t``.
    imageA : torch.Tensor
        Source image ``(B, 1, D, H, W)``, kept constant during integration.
    imageB : torch.Tensor
        Target image ``(B, 1, D, H, W)``, kept constant during integration.
    ageA : torch.Tensor
        Scalar tensor — age at the start of the integration interval.
    ageB : torch.Tensor
        Scalar tensor — age at the end of the integration interval.
    identity_grid : torch.Tensor
        Normalized identity map with shape ``(B, 3, D, H, W)``.
    loss_jac : nn.Module
        Jacobian penalty applied to the voxel-space displacement ``phi_t - id``.
    loss_v : nn.Module
        Velocity regularizer applied to the predicted velocity field.
    loss_v : nn.Module
        Velocity regularisation loss module (e.g. diffusion or bending
        energy) evaluated at each ODE step.
    """

    def __init__(
        self,
        vnet: nn.Module,
        imageA: torch.Tensor,
        imageB: torch.Tensor,
        ageA: torch.Tensor,
        ageB: torch.Tensor,
        identity_grid: torch.Tensor,
        loss_jac: nn.Module,
        loss_v: nn.Module = monai.losses.DiffusionLoss(normalize=True), # type: ignore
    ) -> None:
        """Bind the velocity model, sequence context, and accumulated loss terms."""
        super().__init__()
        self.vnet = vnet
        self.imageA = imageA
        self.imageB = imageB
        self.ageA = ageA
        self.ageB = ageB
        self.identity_grid = identity_grid
        self.loss_v = loss_v
        self.loss_jac = loss_jac

    def forward(
        self,
        t: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate the ODE right-hand side at time *t*.

        Parameters
        ----------
        t : torch.Tensor
            Current integration time (scalar tensor).
        state : tuple of torch.Tensor
            ``(phi_t, loss_reg_acc, loss_jac_acc)``. ``phi_t`` is an absolute
            normalized grid of shape ``(B, 3, D, H, W)``; both accumulated
            losses are scalar tensors.

        Returns
        -------
        dphi : torch.Tensor
            Velocity sampled at ``phi_t`` coordinates, with shape
            ``(B, 3, D, H, W)`` in normalized-grid coordinates per unit time.
        d_loss_reg : torch.Tensor
            Scalar velocity-regularisation rate integrated as the second
            state component.
        d_loss_jac : torch.Tensor
            Scalar Jacobian-penalty rate integrated as the third state
            component.
        """
        phi_t = state[0]
        image_t = registration.warp_with_phi(self.imageA, phi_t)
        v = self.vnet(t, image_t, self.imageA, self.imageB, self.ageA, self.ageB)
        dphi = registration.sample_vector_field(v, phi_t)
        loss_v: torch.Tensor = self.loss_v(v)
        displacement_voxel = registration.phi_to_displacement_voxel(
            phi_t, self.identity_grid
        )
        loss_jac: torch.Tensor = self.loss_jac(displacement_voxel)
        return dphi, loss_v, loss_jac


# ──────────────────────────────────────────────────────────────────────────────
#  Velocity network
# ──────────────────────────────────────────────────────────────────────────────

class VelocityNet(nn.Module):
    """Time-conditioned 3-D U-Net that predicts a dense velocity field.

    The network concatenates three volumes — the source image *imageA*, the
    current warped image ``warp(imageA, φ_t - grid)``, and the target image
    *imageB* — into a 3-channel input and processes it through a symmetric
    encoder–decoder with skip connections.

    Temporal information is encoded by mapping the tuple
    ``(t_normalised, tA, tB)`` through sinusoidal position embeddings and
    a 3-layer SiLU MLP, producing a time embedding vector that is injected
    into every encoder and decoder block via feature-wise modulation.

    Parameters
    ----------
    reg_head_chan : int
        Number of channels in the final registration head convolutions.
    shape : list of int
        Spatial dimensions ``[H, W, D]`` of the input volumes.
    t_dim : int
        Dimensionality of the time embedding fed to the U-Net blocks.
    t_dim_enc : int
        Dimensionality of the raw sinusoidal time encoding before the MLP.
    """

    def __init__(
        self,
        reg_head_chan: int = 16,
        shape: list[int] = [192, 224, 192],
        t_dim: int = 48,
        t_dim_enc: int = 16,
    ) -> None:
        """Build the time-conditioned U-Net and its three-channel velocity head."""
        super().__init__()
        self.shape = shape
        self.t_dim_enc = t_dim_enc
        self.t_dim = t_dim
        self.encoder = EncoderUnet(
            in_channels=3, channels=[16, 32, 64, 128, 256], t_dim=self.t_dim
        )
        self.decoder_0 = UnetUpBlock(
            in_channels=256, out_channels=128, kernel_size=3, t_dim=self.t_dim
        )
        self.decoder_1 = UnetUpBlock(
            in_channels=128, out_channels=64, kernel_size=3, t_dim=self.t_dim
        )
        self.decoder_2 = UnetUpBlock(
            in_channels=64, out_channels=32, kernel_size=3, t_dim=self.t_dim
        )
        self.decoder_3 = UnetUpBlock(
            in_channels=32, out_channels=16, kernel_size=3, t_dim=self.t_dim
        )
        self.temp_enc = SinusoidalPositionEmbeddings(
            self.t_dim_enc, max_periods=100
        )
        # Keep both absolute and interval-relative temporal context. The
        # relative coordinate identifies the position within a sequence;
        # the other terms distinguish sequences with different dates/ranges.
        self.time_mlp = nn.Sequential(
            nn.Linear(5 * self.t_dim_enc, self.t_dim, bias=True),
            nn.SiLU(),
            nn.Linear(self.t_dim, self.t_dim, bias=True),
            nn.SiLU(),
            nn.Linear(self.t_dim, self.t_dim, bias=True),
        )
        self.reg_head = nn.Sequential(
            nn.Conv3d(
                reg_head_chan, reg_head_chan, kernel_size=3, padding=1,
                padding_mode="replicate",
            ),
            nn.SiLU(),
            nn.Conv3d(
                reg_head_chan, reg_head_chan, kernel_size=3, padding=1,
                padding_mode="replicate",
            ),
            nn.SiLU(),
            nn.Conv3d(
                reg_head_chan, 3, kernel_size=3, padding=1,
                padding_mode="replicate", bias=False,
            ),
        )

    def forward(
        self,
        t: torch.Tensor,
        image_t: torch.Tensor,
        image_A: torch.Tensor,
        image_B: torch.Tensor,
        ageA: torch.Tensor,
        ageB: torch.Tensor,
    ) -> torch.Tensor:
        """Predict the velocity field at integration time *t*.

        The temporal embedding contains the absolute current time, its
        position within the interval, both interval endpoints, and interval
        duration. This lets the network distinguish sequences with different
        observation times and durations while retaining a relative phase.

        Parameters
        ----------
        t : torch.Tensor
            Current integration time, broadcastable to ``(B,)``.
        image_t : torch.Tensor
            Source image warped by the current deformation, shape
            ``(B, 1, D, H, W)``.
        image_A : torch.Tensor
            Unwarped source image ``(B, 1, D, H, W)``.
        image_B : torch.Tensor
            Target image ``(B, 1, D, H, W)``.
        ageA : torch.Tensor
            Start age of the integration interval, broadcastable to ``(B,)``.
        ageB : torch.Tensor
            End age of the integration interval, broadcastable to ``(B,)``.

        Returns
        -------
        v : torch.Tensor
            Predicted velocity field of shape ``(B, 3, D, H, W)`` in
            normalized-grid coordinates per unit integration time.
        """
        net_input = torch.cat([image_A, image_t, image_B], dim=1)
        B: int = image_t.shape[0]

        if t.dim() == 0:
            t = t.expand(B)
        if ageA.dim() == 0:
            ageA = ageA.expand(B)
        if ageB.dim() == 0:
            ageB = ageB.expand(B)

        duration = ageB - ageA
        safe_duration = torch.where(
            duration.abs() < torch.finfo(duration.dtype).eps,
            torch.ones_like(duration),
            duration,
        )
        t_relative = (t - ageA) / safe_duration
        t_all: torch.Tensor = torch.cat(
            [
                self.temp_enc(t),
                self.temp_enc(t_relative),
                self.temp_enc(ageA),
                self.temp_enc(ageB),
                self.temp_enc(duration),
            ],
            dim=1,
        )
        t_all = self.time_mlp(t_all)

        feat_maps = self.encoder(net_input, t_all)
        v = self.decoder_0(feat_maps[4], feat_maps[3], t_all)
        v = self.decoder_1(v, feat_maps[2], t_all)
        v = self.decoder_2(v, feat_maps[1], t_all)
        v = self.decoder_3(v, feat_maps[0], t_all)
        v = self.reg_head(v)
        return v
