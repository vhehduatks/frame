"""Round-trip test for the pinhole camera model (monocular adaptation).

Run:  python tests/test_pinhole.py
"""

import torch

from framevision.camera import fisheye, pinhole


def test_roundtrip_project_unproject():
    torch.manual_seed(0)
    B, N = 4, 32

    # Normalized-for-(1,1) intrinsics like the training pipeline uses.
    K = torch.eye(3).repeat(B, 1, 1)
    K[:, 0, 0] = torch.rand(B) * 0.5 + 0.5   # fx
    K[:, 1, 1] = torch.rand(B) * 0.5 + 0.5   # fy
    K[:, 0, 2] = torch.rand(B) * 0.2 + 0.4   # cx
    K[:, 1, 2] = torch.rand(B) * 0.2 + 0.4   # cy
    d = torch.zeros(B, 4)

    # Random points in front of the camera.
    pts = torch.randn(B, N, 3)
    pts[..., 2] = pts[..., 2].abs() + 0.5

    uv = pinhole.project(K, d, pts)
    depths = pts[..., 2:3]                    # z-depth convention
    back = pinhole.unproject(K, d, uv, depths)

    err = (back - pts).norm(dim=-1).max().item()
    assert err < 1e-5, f"round-trip error {err}"
    print(f"project->unproject round-trip OK (max err {err:.2e})")


def test_unproject_matches_fisheye_convention():
    """fisheye.unproject with d=0 differs from pinhole only by the atan
    warping of the softargmax uv — but for rays through the principal point
    both must agree exactly, confirming the shared z-depth convention."""
    K = torch.eye(3).unsqueeze(0)
    K[:, 0, 0] = K[:, 1, 1] = 0.7
    K[:, 0, 2] = K[:, 1, 2] = 0.5
    d = torch.zeros(1, 4)

    uv = torch.tensor([[[0.5, 0.5]]])         # principal point
    depth = torch.tensor([[[2.5]]])

    p_pin = pinhole.unproject(K, d, uv, depth)
    p_fis = fisheye.unproject(K, d, uv, depth)
    assert torch.allclose(p_pin, p_fis, atol=1e-6), (p_pin, p_fis)
    assert torch.allclose(p_pin[..., 2], depth.squeeze(-1)), "Z must equal depth"
    print("z-depth convention matches fisheye at the principal ray OK")


def test_offaxis_fisheye_d0_is_not_pinhole():
    """Documents WHY the pinhole module exists: fisheye with d=0 still bends
    off-axis rays (equidistant model)."""
    K = torch.eye(3).unsqueeze(0)
    K[:, 0, 0] = K[:, 1, 1] = 0.7
    K[:, 0, 2] = K[:, 1, 2] = 0.5
    d = torch.zeros(1, 4)

    uv = torch.tensor([[[0.9, 0.2]]])
    depth = torch.tensor([[[2.0]]])
    p_pin = pinhole.unproject(K, d, uv, depth)
    p_fis = fisheye.unproject(K, d, uv, depth)
    assert not torch.allclose(p_pin, p_fis, atol=1e-4), "expected models to differ off-axis"
    print("fisheye(d=0) != pinhole off-axis confirmed (pinhole module is required)")


if __name__ == "__main__":
    test_roundtrip_project_unproject()
    test_unproject_matches_fisheye_convention()
    test_offaxis_fisheye_d0_is_not_pinhole()
    print("all pinhole tests passed")
