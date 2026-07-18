# Pinhole camera model mirroring the fisheye module's interface.
#
# Monocular adaptation (ours): the helmet-mounted ego camera in our dataset is
# a plain pinhole (annotations' skeleton_2d comes from an undistorted pinhole
# projection), so the fisheye equidistant model does not apply — note that
# fisheye with d=0 still bends rays through theta = atan(r), it is NOT a
# pinhole.
#
# DEPTH CONVENTION: z-depth, exactly like fisheye.unproject (X = z * x',
# Y = z * y', Z = z). The `d` argument is accepted for interface
# compatibility and must be zeros; it is ignored.
import torch
from jaxtyping import Float
from torch import Tensor


def project(K: Float[Tensor, "... 3 3"], d: Float[Tensor, "... 4"], points_3d: Float[Tensor, "... N 3"]) -> Float[Tensor, "... N 2"]:
    """
    Project 3D points to 2D image coordinates using the pinhole model.

    Args:
        K: Camera intrinsic matrix. Can be normalized (in [0,1]) or unnormalized (in pixel coordinates).
        d: Ignored (interface compatibility with the fisheye model).
        points_3d: 3D points to project. Shape (..., N, 3).

    Returns:
        Projected 2D pixel coordinates. Shape (..., N, 2). Will be in the same scale as K.
    """
    assert points_3d.shape[-1] == 3, "Last dimension of points_3d should be 3"

    normalized_coords = points_3d[..., :2] / points_3d[..., 2:3]

    fx = K[..., 0:1, 0:1]
    fy = K[..., 1:2, 1:2]
    cx = K[..., 0:1, 2:3]
    cy = K[..., 1:2, 2:3]
    skew = K[..., 0:1, 1:2]

    pixels = torch.zeros_like(normalized_coords)
    pixels[..., 0] = (fx * normalized_coords[..., 0:1] + skew * normalized_coords[..., 1:2] + cx).squeeze(-1)
    pixels[..., 1] = (fy * normalized_coords[..., 1:2] + cy).squeeze(-1)

    return pixels


def unproject(
    K: Float[Tensor, "... 3 3"],
    d: Float[Tensor, "... 4"],
    pixels: Float[Tensor, "... N 2"],
    depths: Float[Tensor, "... N 1"],
) -> Float[Tensor, "... N 3"]:
    """
    Unproject 2D pixel coordinates to 3D points using the pinhole model (z-depth).

    Args:
        K: Camera intrinsic matrix. Can be normalized (in [0,1]) or unnormalized (in pixel coordinates).
        d: Ignored (interface compatibility with the fisheye model).
        pixels: 2D pixel coordinates to unproject. Shape (..., N, 2). Should be in the same scale as K.
        depths: z-depth values for each pixel. Shape (..., N, 1).

    Returns:
        Unprojected 3D points. Shape (..., N, 3).
    """
    assert pixels.shape[-1] == 2, "Last dimension of pixels should be 2"
    assert depths.shape[-1] == 1, "Last dimension of depths should be 1"
    assert pixels.shape[:-1] == depths.shape[:-1], "Shape of pixels and depths must match except for last dimension"

    fx = K[..., 0, 0].unsqueeze(-1)
    fy = K[..., 1, 1].unsqueeze(-1)
    cx = K[..., 0, 2].unsqueeze(-1)
    cy = K[..., 1, 2].unsqueeze(-1)

    x_prime = (pixels[..., 0] - cx) / fx
    y_prime = (pixels[..., 1] - cy) / fy

    depth_values = depths.squeeze(-1)
    X = depth_values * x_prime
    Y = depth_values * y_prime
    Z = depth_values

    return torch.stack([X, Y, Z], dim=-1)
