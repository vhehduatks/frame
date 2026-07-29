"""Task 33-C: OUR temporal stage over the frozen stage-2 cache (t33p).

PER-STEP flatten transformer (the joint axis lost on both datasets — Tasks
30/31): one token per time step, temporal self-attn only. Joints live in the
WINDOW-ANCHORED floorL frame (last-step floor frame — preserves within-window
global motion; deliberately NOT the per-step floor frame the stage-2 used).

The P ladder (single `variant` knob):
  - "p0": token = [p_cam_refined, p_floorL_refined] + f_joint bridge (28a-shaped reference)
  - "p1": token = [p_floorL_refined] + f_joint bridge          (intent (2))
  - "p2": token = [p_floorL_refined] + f_inv scalars           (frame-consistent bridge)
  - "p3": token = [p_floorL_refined] only                      (bridge-value control)

Output: zero-init residual on p_floorL_refined per step, mapped back to
world (all steps) and left-cam (per-view slot) — l2-wr-temporal and
scripts/eval.py work unchanged.
"""

import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

from framevision import geometry as geo

VARIANTS = ("p0", "p1", "p2", "p3")


class TBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class OurTemporalP(nn.Module):
    wants_cache_dict = True

    def __init__(
        self,
        num_keypoints: int = 15,
        time_steps: int = 20,
        embed_dim: int = 128,
        num_layers: int = 8,
        num_heads: int = 8,
        dropout: float = 0.0,
        variant: str = "p1",
        fjoint_dim: int = 256,
        fjoint_proj: int = 8,
        transform_kwargs: dict | None = None,
    ):
        super().__init__()
        assert variant in VARIANTS, variant
        self.variant = variant
        self.num_keypoints = num_keypoints
        self.time_steps = time_steps
        self.transform_kwargs = transform_kwargs or {}

        J = num_keypoints
        in_dim = J * 3  # p_floorL_refined
        if variant == "p0":
            in_dim += J * 3  # + p_cam_refined
        if variant in ("p0", "p1"):
            self.fjoint_linear = nn.Linear(fjoint_dim, fjoint_proj)
            in_dim += J * fjoint_proj
        elif variant == "p2":
            in_dim += J * 3  # f_inv scalars

        self.in_proj = nn.Linear(in_dim, embed_dim)
        self.step_embed = nn.Parameter(torch.zeros(time_steps, embed_dim))
        self.blocks = nn.ModuleList(
            [TBlock(embed_dim, num_heads, dropout) for _ in range(num_layers)])
        self.ln_out = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, J * 3)
        nn.init.zeros_(self.head.weight)  # exact identity at init
        nn.init.zeros_(self.head.bias)

    @torch.autocast("cuda", enabled=False)
    def compute_floorL(self, left2middle: Tensor, middle2world: Tensor):
        """Window-anchor transforms. Returns T_floorL_cam (B,T,4,4), T_world_floorL (B,1,4,4)."""
        T_world_cam = middle2world @ left2middle.unsqueeze(1)  # (B, T, 4, 4)
        mid_last = middle2world[:, -1:]  # (B, 1, 4, 4)
        T_floorL_mid = geo.compute_relpose_to_floor(mid_last, **self.transform_kwargs)
        T_floorL_world = T_floorL_mid @ geo.invert_SE3(mid_last)  # (B, 1, 4, 4)
        T_floorL_cam = T_floorL_world @ T_world_cam  # (B, T, 4, 4)
        return T_floorL_cam, geo.invert_SE3(T_floorL_world)

    def forward(
        self,
        p_cam_refined: Float[Tensor, "B T J 3"],
        left2middle: Float[Tensor, "B 4 4"],
        middle2world: Float[Tensor, "B T 4 4"],
        right2middle=None,  # unused: monocular-left
        cache: dict | None = None,
        **kwargs,
    ):
        B, T, J, _ = p_cam_refined.shape
        p_cam = p_cam_refined.float()

        T_floorL_cam, T_world_floorL = self.compute_floorL(left2middle.float(), middle2world.float())
        p_floorL = geo.rototranslate(p_cam, T_floorL_cam)  # (B, T, J, 3)

        feats = [p_floorL.reshape(B, T, J * 3)]
        if self.variant == "p0":
            feats.append(p_cam.reshape(B, T, J * 3))
        if self.variant in ("p0", "p1"):
            fj = self.fjoint_linear(cache["f_joint"].float())  # (B, T, J, proj)
            feats.append(fj.reshape(B, T, -1))
        elif self.variant == "p2":
            feats.append(cache["f_inv"].float().reshape(B, T, J * 3))

        x = self.in_proj(torch.cat(feats, dim=-1)) + self.step_embed  # (B, T, d)
        for block in self.blocks:
            x = block(x)
        delta = self.head(self.ln_out(x)).reshape(B, T, J, 3).float()

        p_floorL_out = p_floorL + delta
        joints_world = geo.rototranslate(p_floorL_out, T_world_floorL)
        p_cam_out = geo.rototranslate(p_floorL_out, geo.invert_SE3(T_floorL_cam))

        return dict(
            joints_3D=joints_world[:, -1:],
            all_joints_3D=joints_world,
            joints_3D_cc=p_cam_out.unsqueeze(2),
        )
