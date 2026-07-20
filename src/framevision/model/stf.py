from typing import Optional

import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

from framevision import geometry as geo
from framevision.model.components import SpatioTemporalTransformer


class STF(nn.Module):
    def __init__(
        self,
        num_keypoints: int,
        time_steps: int,
        num_views: int = 2,
        undersampling_factor: int = 1,
        transform_kwargs: Optional[dict] = None,
        use_floor_frame: bool = True,
        frame_mode: Optional[str] = None,
        **kwargs,
    ):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.time_steps = time_steps
        self.num_views = num_views
        self.undersampling_factor = undersampling_factor
        self.transform_kwargs = transform_kwargs if transform_kwargs is not None else {}
        # Ours (ablations, Task 8.6/8.9) — input-frame decomposition:
        #   "floor"   (default) FRAME's gravity-aligned last-step floor frame.
        #   "none"    raw ego-cam joints in/out, device pose entirely unused.
        #   "derot"   rotation-only stabilization: R(last)^T·R(t) applied per
        #             step (camera stays at the origin, range preserved).
        #   "relpose" full SE(3) stabilization in the last-step camera frame:
        #             inv(cam2world(last))·cam2world(t).
        # For derot/relpose the warp is identity at the last step, so
        # `joints_3D` is already in the last-step ego-cam frame (no world
        # back-transform at eval — same contract as "none").
        if frame_mode is None:
            frame_mode = "floor" if use_floor_frame else "none"
        assert frame_mode in ("floor", "none", "derot", "relpose"), frame_mode
        self.frame_mode = frame_mode
        # Ours (Task 17.1): sensor layout.
        #   "v1" (default) sensors[6:9] = heights, passed untransformed
        #        (world y == floor y up to the constant y_offset — harmless).
        #   "v2" sensors[6:9] = HMD world xyz; MUST be mapped into the floor
        #        frame like the controllers (x,z are not offset-invariant).
        sensor_layout = kwargs.get("sensor_layout", "v1")   # stays in kwargs -> transformer
        assert sensor_layout in ("v1", "v2"), sensor_layout
        self.sensor_layout = sensor_layout
        # kept as an attribute: downstream eval code keys off it to decide
        # whether outputs need a world -> ego-cam transform.
        self.use_floor_frame = frame_mode == "floor"
        self.transformer = SpatioTemporalTransformer(num_keypoints, num_views, time_steps, **kwargs)

    def forward(
        self,
        joints_3D_cc: Float[Tensor, "B T V J 3"],
        left2middle: Float[Tensor, "B 4 4"],
        middle2world: Float[Tensor, "B T 4 4"],
        right2middle: Optional[Float[Tensor, "B 4 4"]] = None,
        **kwargs,
    ):
        """
        Forward pass to predict 3D keypoints from a history of 3D keypoints in camera coordinates.

        Args:
            joints_3D_cc: Predictions of 3D keypoints in camera coordinates for the previous T frames.
            middle2world: VR pose tracking over the past T frames in world coordinates. This is the M frame of reference in the paper.
            left2middle: Transformation matrix from left camera to the middle/VR frame of reference. This is coming from calibration.
            right2middle: Transformation matrix from right camera to the middle/VR frame of reference. This is coming from calibration.
                Monocular adaptation: None when num_views == 1 (single camera).
        """
        B, T, V, J, _ = joints_3D_cc.shape

        if self.frame_mode == "none":
            # Ablation path: plain temporal smoothing in the ego-camera frame.
            out = self.transformer(joints_3D_cc, sensors=kwargs.get("sensors"))
            return dict(joints_3D=out[:, -1:], all_joints_3D=out,
                        joints_3D_cc=out.unsqueeze(2))

        if self.frame_mode in ("derot", "relpose"):
            # Ablation path (Task 8.9): stabilize each step's camera-frame
            # joints in the LAST-step camera frame (rotation-only or full
            # SE(3)); the warp is exactly identity at the last step. Outputs
            # are warped back to per-step camera frames for the l2-cc loss
            # (L2 is rigid-invariant, so this equals the stabilized-frame
            # loss); `joints_3D` = last step = ego-cam directly.
            rel = self.compute_relative_cam_poses(left2middle, middle2world)
            x = geo.rototranslate(joints_3D_cc, rel[:, :, None])   # (B,T,V,J,3)
            out = self.transformer(x, sensors=kwargs.get("sensors"))
            out_cc = geo.rototranslate(out, geo.invert_SE3(rel))   # (B,T,J,3)
            return dict(joints_3D=out[:, -1:], all_joints_3D=out,
                        joints_3D_cc=out_cc.unsqueeze(2))

        cams2floor, floor2world = self.compute_transformations(left2middle, right2middle, middle2world)
        joints_3D = geo.rototranslate(joints_3D_cc, cams2floor)

        # Ours (Task 8.7 lever 2, sensor tokens): sensors = (B, T, 9) world
        # [ctrlL_xyz, ctrlR_xyz, heights(hmd,l,r)]; controller positions are
        # mapped into the same floor frame as the joints, heights pass as-is.
        sensors = kwargs.get("sensors")
        if sensors is not None and getattr(self.transformer, "sensor_dim", 0):
            w2f = geo.invert_SE3(floor2world)                    # (B, 1, 4, 4)
            R, t = w2f[..., :3, :3], w2f[..., :3, 3]             # (B,1,3,3),(B,1,3)
            ctl = torch.einsum("boij,btj->bti", R, sensors[..., 0:3]) + t
            ctr = torch.einsum("boij,btj->bti", R, sensors[..., 3:6]) + t
            if getattr(self, "sensor_layout", "v1") == "v2":
                hmd = torch.einsum("boij,btj->bti", R, sensors[..., 6:9]) + t
                sensors = torch.cat([ctl, ctr, hmd], dim=-1)
            else:
                sensors = torch.cat([ctl, ctr, sensors[..., 6:9]], dim=-1)

        # Ours (Task 16, confidence tokens): conf = (B, T, 16) raw stage-1
        # heatmap peak values, appended after the (floor-frame) sensors.
        # sensor_dim on the transformer must equal the total width (9+16=25,
        # or 16 for conf-only).
        conf = kwargs.get("conf")
        if conf is not None and getattr(self.transformer, "sensor_dim", 0):
            sensors = conf if sensors is None else torch.cat(
                [sensors, conf], dim=-1)

        joints_3D_fl = self.transformer(joints_3D, sensors=sensors)
        joints_3D_wr = geo.rototranslate(joints_3D_fl, floor2world)

        last_pred_last_step = joints_3D_wr[:, -1:]  # Shape: (B, 1, J, 3)
        return dict(joints_3D=last_pred_last_step, all_joints_3D=joints_3D_wr)

    @torch.autocast("cuda", enabled=False)
    def compute_relative_cam_poses(self, left2middle, middle2world):
        """Per-step warp into the last-step camera frame (Task 8.9 ablations).

        Args:
            left2middle: (B, 4, 4) camera -> middle/VR frame (calibration).
            middle2world: (B, T, 4, 4) VR pose track.

        Returns:
            rel: (B, T, 4, 4) — "relpose": inv(cam2world(last))·cam2world(t);
                 "derot": its rotation part only (zero translation).
                 rel[:, -1] is set to the exact identity.
        """
        cam2world = middle2world @ left2middle.unsqueeze(1)      # (B, T, 4, 4)
        last = cam2world[:, -1:]                                 # (B, 1, 4, 4)
        if self.frame_mode == "derot":
            rel = torch.zeros_like(cam2world)
            rel[..., :3, :3] = last[..., :3, :3].mT @ cam2world[..., :3, :3]
            rel[..., 3, 3] = 1
        else:
            rel = geo.invert_SE3(last) @ cam2world
        rel[:, -1] = torch.eye(4, dtype=rel.dtype, device=rel.device)
        return rel

    @torch.autocast("cuda", enabled=False)
    def compute_transformations(self, left2middle, right2middle, middle2world):
        """
        Args:
            left2middle: Transformation matrix from left to middle camera frame. Shape: (B, 4, 4).
            right2middle: Transformation matrix from right to middle camera frame. Shape: (B, 4, 4).
            middle2world: Transformation matrix from middle to world frame. Shape: (B, T, 4, 4).

        Returns:
            cams2floor_last: Transformation matrix from cameras to the last floor frame. Shape: (B, T, V, 4, 4).
            floor_last2world: Transformation matrix from the last floor frame to the world frame. Shape: (B, T, 4, 4).
        """

        # Computing the transformations from the cameras to the middle frame.
        # Monocular adaptation: right2middle may be None (V=1).
        cams = [left2middle] if right2middle is None else [left2middle, right2middle]
        cams2middle = torch.stack(cams, dim=1)  # Shape: (B, V, 4, 4)

        # Compute the transformation from world coordinate to the last floor frame
        middle2world_last = middle2world[:, -1].unsqueeze(1)  # Shape: (B, 1, 4, 4)
        middle2floor_last = geo.compute_relpose_to_floor(middle2world_last, **self.transform_kwargs)  # Shape: (B, 1, 4, 4)
        world2floor_last = middle2floor_last @ geo.invert_SE3(middle2world_last)  # Shape: (B, 1, 4, 4)
        floor_last2world = geo.invert_SE3(world2floor_last)  # Shape: (B, 1, 4, 4)

        # Unsqueeze approriate dimension to make sure they match
        cams2middle = cams2middle.unsqueeze(1)  # Shape: (B, 1, 2, 4, 4)
        middle2world = middle2world.unsqueeze(2)  # Shape: (B, T, 1, 4, 4)

        # Compute the transformation from the cameras to world coordinates
        cams2world = middle2world @ cams2middle  # Shape: (B, T, 2, 4, 4)

        # Compute the transformation from the cameras to the last floor frame
        world2floor_last = world2floor_last.unsqueeze(2)  # Shape: (B, 1, 1, 4, 4)
        cams2floor_last = world2floor_last @ cams2world  # Shape: (B, T, 2, 4, 4)

        return cams2floor_last, floor_last2world
