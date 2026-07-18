# Ours (Task 8.7 lever 3): L2 + velocity/acceleration-matching terms, so the
# STF is penalized for producing motion smoother (or rougher) than GT —
# motivated by the k=3 STF's output jitter falling BELOW the GT noise floor.
import torch.nn as nn
from torch import Tensor


class L2TemporalLoss(nn.Module):
    def __init__(
        self,
        prediction_key: str = "all_joints_3D",
        target_key: str = "joints_3D",
        w_vel: float = 0.0,
        w_acc: float = 0.0,
        output_key: str = "l2",
    ):
        super().__init__()
        self.prediction_key = prediction_key
        self.target_key = target_key
        self.w_vel = w_vel
        self.w_acc = w_acc
        self.output_key = output_key

    def forward(self, prediction: dict, batch: dict) -> tuple[Tensor, dict]:
        pred = prediction[self.prediction_key]              # (B, T, J, 3)
        gt = batch["body_tracking"][self.target_key]        # (B, T, J, 3)

        l2 = (pred - gt).norm(dim=-1).mean(dim=tuple(range(1, pred.dim() - 1)))
        loss = l2.mean()
        details = {self.output_key: l2}

        if self.w_vel > 0 and pred.shape[1] > 1:
            dv = (pred.diff(dim=1) - gt.diff(dim=1)).norm(dim=-1).mean()
            loss = loss + self.w_vel * dv
            details["l2_vel"] = dv.detach()[None]
        if self.w_acc > 0 and pred.shape[1] > 2:
            da = (pred.diff(n=2, dim=1) - gt.diff(n=2, dim=1)).norm(dim=-1).mean()
            loss = loss + self.w_acc * da
            details["l2_acc"] = da.detach()[None]
        return loss, details
