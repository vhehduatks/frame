import functools
from typing import Type

import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

LazyHead = Type[nn.Module] | functools.partial


class Backbone(nn.Module):
    def __init__(
        self,
        num_keypoints: int,
        encoder: nn.Module,
        head_class: LazyHead,
        num_views: int = 2,
        inject: bool = False,
        inject_stats: str = "quest",
    ):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.encoder = encoder
        self.keypoint_predictor = head_class(in_channels=encoder.out_channels)
        self.num_views = num_views
        # Arm A (IEEE VR 2027): FROZEN hmd12 injection adapter on the last
        # encoder feature map, before the head. Single source of truth lives in
        # the egoallo repo (ours/frame_adapt/inject_adapter.py, via PYTHONPATH);
        # zero-init -> identical to the baseline at step 0. Off by default.
        self.inject = None
        if inject:
            from inject_adapter import InjectAdapter

            self.inject = InjectAdapter(encoder.out_channels[-1], stats=inject_stats)

    def forward(self, images: Float[Tensor, "B T V 3 H W"], K: Float[Tensor, "B V 3 3"], d: Float[Tensor, "B V 4"], **kwargs):
        """
        Forward pass to predict 3D keypoints from stereo images.

        In the followings, we will use the notation:
            - B: Batch size
            - T: Number of frames (time dimension)
            - V: Number of views
            - H: Height of the image
            - W: Width of the image
            - J: Number of keypoints

        Args:
            images: Shape: (B, T, V, C, H, W). This should have mean 0 and std 1.
            K: Camera intrinsic matrix. Shape: (B, V, 3, 3). This should be normalized for an image of size (1, 1).
            d: Camera distortion coefficients. Shape: (B, V, 4). According to opencv fisheye distortion model.
        """
        # Feature extraction
        features = self.encoder(images)  # Shape: list of (B, T, V, Ci, Hi, Wi)

        # Arm A injection: hmd12 (B, T, 12) -> spatial-constant bias on the last map.
        if self.inject is not None:
            hmd12 = kwargs.get("hmd12")
            assert hmd12 is not None, "inject=True but no hmd12 in the batch"
            f = features[-1]
            B, T, V, C, H, W = f.shape
            assert V == 1, "injection adapter is defined for the monocular (V=1) host"
            f = self.inject.inject(f.reshape(B * T, C, H, W), hmd12.reshape(B * T, -1))
            features = list(features[:-1]) + [f.reshape(B, T, V, C, H, W)]

        # Predict 3D keypoints
        prediction = self.keypoint_predictor(features, K=K, d=d)

        return prediction
