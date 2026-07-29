"""Task 33-C prep: export the FROZEN stage-2 (33-B internal-val argmax,
t33B_s1_s42) over the whole dataset -> `cache/t33p/`, the temporal stage's
input cache. Clean forward (no train-noise); one shared stage-2 for all
temporal seeds, mirroring the home protocol (frozen cascade, temporal-only
seeds).

Per action:
  - p_cam_refined (N, J, 3) f32 npz — stage-2 refined left-cam coords
  - f_joint       (N, J, D) f16 npy (mmap) — per-joint stage-2 embedding
  - f_inv         (N, J, 3) f32 npz — frame-invariant scalars
                  [ ||p_cam_refined_j||, conf_left_j, ||delta_j|| ]
                  (depth magnitude, stage-1 heatmap peak, stage-2 correction
                  size — none depend on the temporal frame choice)
"""

from pathlib import Path

import lightning as L
import numpy as np
import torch
import typer
from tqdm import tqdm

from hydra.utils import instantiate

from framevision import autoloading as al

app = typer.Typer()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

KEYS = ("p_cam_refined", "f_joint", "f_inv")


@app.command()
def main(
    data: Path = typer.Option(..., help="Path to the dataset"),
    load: str = typer.Option("t33B_s1_s42", help="Frozen stage-2 checkpoint"),
    cache_name: str = typer.Option("t33p", help="Cache folder name to write"),
    sequences: str = typer.Option(..., help="Comma-separated sequence names this shard exports"),
    batch_size: int = typer.Option(512, help="Batch size"),
):
    L.seed_everything(42)
    seqs = [s for s in sequences.split(",") if s]

    ckpt_path = al.find_ckpt_path(load) or Path(load)
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = checkpoint["hyper_parameters"]["hydra"]
    config["dataset-path"] = str(data)
    config["dataset"]["root_dir"] = str(data)
    config["dataset"]["split"] = {"train": seqs, "val": seqs}
    config["dataset"]["batch_size"] = batch_size
    config["dataset"]["sequence_length"] = 1
    config["dataset"]["undersampling_factor"] = 1
    config.pop("ckpt-path", None)

    objects = instantiate(config)
    objects.model.load_state_dict(checkpoint["state_dict"], strict=False)
    net = objects.model.network
    net = getattr(net, "_orig_mod", net).to(device).eval()

    datamodule = objects.dataset
    datamodule.setup()
    loader = datamodule.val_dataloader()  # ordered, clean processing

    buffers: dict[tuple[str, str], dict[int, tuple]] = {}
    open_seq = None

    for batch in tqdm(loader, desc=f"cache33p [{seqs[0]}..]"):
        cache = {k: v.to(device, non_blocking=True) for k, v in batch["cache"].items()}
        j3d = cache["joints_3D_cc"]
        lTm = batch["transforms"]["egocam_left_to_egocam_middle"].to(device)
        mTw = batch["poses"]["vr"]["egocam_middle"].to(device)

        with torch.no_grad():
            out = net(j3d, left2middle=lTm, middle2world=mTw, cache=cache, return_features=True)

        p_ref = out["joints_3D_cc"][:, 0, 0].float()  # (B, J, 3)
        f_joint = out["f_joint"][:, 0].half()  # (B, J, D)
        p_coarse = j3d[:, 0, 0].float()
        f_inv = torch.stack(
            [
                p_ref.norm(dim=-1),
                cache["conf"][:, 0, 0].float(),
                (p_ref - p_coarse).norm(dim=-1),
            ],
            dim=-1,
        )  # (B, J, 3)

        rows = (p_ref.cpu(), f_joint.cpu(), f_inv.cpu())
        idxs = batch["meta"]["idx"]
        for b, (seq, act) in enumerate(zip(batch["meta"]["sequence"], batch["meta"]["action"])):
            if open_seq is not None and seq != open_seq:
                flush(buffers, data, cache_name, open_seq)
            open_seq = seq
            buffers.setdefault((seq, act), {})[int(idxs[b, 0])] = tuple(r[b] for r in rows)

    if open_seq is not None:
        flush(buffers, data, cache_name, open_seq)
    assert not buffers, f"unflushed buffers remain: {list(buffers)}"
    print("DONE cache33p:", ",".join(seqs))


def flush(buffers, data: Path, cache_name: str, seq: str):
    for key in [k for k in buffers if k[0] == seq]:
        rows = buffers.pop(key)
        idxs = sorted(rows)
        assert idxs == list(range(len(idxs))), f"non-contiguous indices for {key}"
        stacked = [torch.stack([rows[i][j] for i in idxs]) for j in range(len(KEYS))]
        folder = data / key[0] / "actions" / key[1] / "cache" / cache_name
        folder.mkdir(parents=True, exist_ok=True)
        for name, tensor in zip(KEYS, stacked):
            if name == "f_joint":
                np.save(folder / f"{name}.npy", tensor.numpy())  # mmap-friendly
            else:
                np.savez(folder / f"{name}.npz", motions=tensor.numpy())


if __name__ == "__main__":
    app()
