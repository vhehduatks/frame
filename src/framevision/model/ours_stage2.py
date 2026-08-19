"""Task 33-B: OUR single-frame stage-2 on FRAME's frozen backbone cache.

Monocular (left camera) per-step refinement over the t33 cache
(p_cam_coarse = joints_3D_cc view 0, f_img = encoder features sampled at the
head's own soft-argmax). Naming follows the Task 33 brief verbatim:
`T_A_B` = B->A; `p_cam_*` per-step camera frame, `p_floor_*` the PER-STEP
floor frame (cancels global translation+yaw — deliberately NOT the
window-anchored floorL frame used by the temporal stage).

Arms (single `mode` knob, everything else identical):
  - "dual"  (S1): token_j = [p_cam_j, p_floor_j, h_cam] + f_img_j,
                  joint<->joint self-attn, residual in the CAM frame.
  - "floor" (S2): token_j = [p_floor_j, h_cam] + f_img_j, residual in the
                  per-step FLOOR frame (external replication of Task 26's
                  ego-vs-floor question).
  - "mlp"   (S0): same per-joint input projections, then a
                  parameter-matched MLP over the flattened tokens instead of
                  attention (attention-vs-capacity control).

The model is T-agnostic (pure per-step); trained at T=1, evaluable on the
T=20 window grid unchanged. Returns world-frame `all_joints_3D`/`joints_3D`
so `l2-wr` and scripts/eval.py work as-is. Sensor tokens: N/A (no
controllers in the public FRAME data, priced ~0 by Task 30 anyway).
"""

import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

from framevision import geometry as geo

MODES = ("dual", "floor", "mlp")


class AttnBlock(nn.Module):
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


class OurStage2(nn.Module):
    wants_cache_dict = True  # FrameModule passes the full cache dict

    def __init__(
        self,
        num_keypoints: int = 15,
        feat_dim: int = 1024,
        embed_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.0,
        mode: str = "dual",
        use_fimg: bool = True,
        transform_kwargs: dict | None = None,
    ):
        super().__init__()
        assert mode in MODES, mode
        self.mode = mode
        self.use_fimg = use_fimg
        self.num_keypoints = num_keypoints
        self.transform_kwargs = transform_kwargs or {}

        coord_dim = 9 if mode == "dual" else 6  # [p_cam, p_floor, h_cam] | [p_floor, h_cam]
        self.proj_coord = nn.Linear(coord_dim, embed_dim)
        self.proj_feat = nn.Linear(feat_dim, embed_dim)
        self.joint_embed = nn.Parameter(torch.zeros(num_keypoints, embed_dim))

        if mode == "mlp":
            # parameter-match the attention trunk: an AttnBlock has
            # 4*d^2 (attn) + 8*d^2 (mlp) params ~= 12*d^2 each; solve the
            # flat-MLP hidden width to land within a few percent.
            J, d = num_keypoints, embed_dim
            target = num_layers * 12 * d * d
            hidden = max(1, int(round(target / (2 * J * d))))
            self.trunk = nn.Sequential(
                nn.LayerNorm(J * d),
                nn.Linear(J * d, hidden), nn.GELU(),
                nn.Linear(hidden, J * d),
            )
        else:
            self.trunk = nn.ModuleList(
                [AttnBlock(embed_dim, num_heads, dropout) for _ in range(num_layers)])
        self.ln_out = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, 3)
        nn.init.zeros_(self.head.weight)  # exact-identity refinement at init
        nn.init.zeros_(self.head.bias)

    @torch.autocast("cuda", enabled=False)
    def compute_frames(self, left2middle: Tensor, middle2world: Tensor):
        """Per-step transforms (fp32). Returns T_world_cam, T_floor_cam (B, T, 4, 4)."""
        T_world_cam = middle2world @ left2middle.unsqueeze(1)  # (B, T, 4, 4)
        # PER-STEP floor frame from that step's own middle pose
        T_floor_mid = geo.compute_relpose_to_floor(middle2world, **self.transform_kwargs)
        T_floor_world = T_floor_mid @ geo.invert_SE3(middle2world)
        T_floor_cam = T_floor_world @ T_world_cam
        return T_world_cam, T_floor_cam

    def forward(
        self,
        joints_3D_cc: Float[Tensor, "B T V J 3"],
        left2middle: Float[Tensor, "B 4 4"],
        middle2world: Float[Tensor, "B T 4 4"],
        right2middle=None,  # unused: monocular-left by design
        cache: dict | None = None,
        **kwargs,
    ):
        assert cache is not None and "f_img" in cache, "OurStage2 needs the t33 cache (f_img)"
        B, T, V, J, _ = joints_3D_cc.shape

        p_cam = joints_3D_cc[:, :, 0].float()  # (B, T, J, 3) left view (noised in training)
        f_img = cache["f_img"].float()  # (B, T, J, C)
        if not self.use_fimg:
            # Task 34-DIAG coords-only arm: encoder features carry backbone
            # identity, which coordinates do not
            f_img = torch.zeros_like(f_img)

        T_world_cam, T_floor_cam = self.compute_frames(left2middle.float(), middle2world.float())
        p_floor = geo.rototranslate(p_cam, T_floor_cam)  # (B, T, J, 3)
        h_cam = T_floor_cam[..., :3, 3]  # (B, T, 3) camera position in the floor frame

        h = h_cam.unsqueeze(2).expand(B, T, J, 3)
        if self.mode == "dual":
            coords = torch.cat([p_cam, p_floor, h], dim=-1)
        else:
            coords = torch.cat([p_floor, h], dim=-1)

        x = self.proj_coord(coords) + self.proj_feat(f_img) + self.joint_embed  # (B, T, J, d)
        x = x.reshape(B * T, J, -1)
        if self.mode == "mlp":
            d = x.shape[-1]
            x = (x.reshape(B * T, J * d) + self.trunk(x.reshape(B * T, J * d))).reshape(B * T, J, d)
        else:
            for block in self.trunk:
                x = block(x)
        delta = self.head(self.ln_out(x)).reshape(B, T, J, 3).float()

        if self.mode == "floor":
            p_floorstep_refined = p_floor + delta
            T_world_floor = T_world_cam @ geo.invert_SE3(T_floor_cam)
            joints_world = geo.rototranslate(p_floorstep_refined, T_world_floor)
            p_cam_refined = geo.rototranslate(p_floorstep_refined, geo.invert_SE3(T_floor_cam))
        else:
            p_cam_refined = p_cam + delta
            joints_world = geo.rototranslate(p_cam_refined, T_world_cam)

        out = dict(
            joints_3D=joints_world[:, -1:],
            all_joints_3D=joints_world,
            joints_3D_cc=p_cam_refined.unsqueeze(2),  # (B, T, 1, J, 3) left view
        )
        if kwargs.get("return_features"):
            # Task 33-C bridge: per-joint stage-2 embedding (post-ln), the
            # f_joint shipped to the temporal stage
            out["f_joint"] = self.ln_out(x).reshape(B, T, J, -1)
        return out
