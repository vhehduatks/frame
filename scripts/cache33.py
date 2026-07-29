"""Task 33-A: re-export the frozen official-backbone cache WITH image features.

Per frame (left view), mirroring the t27 schema in the fork's native cache
format (`cache/t33/<key>.npz`, key "motions", loader picks every npz up
automatically):
  - joints_3D_cc   (N, V, J, 3)  raw per-view camera-coord predictions
                   (p_cam_coarse; identical content to the `motions` cache —
                   the GATE requires it reproduces B0 = 72.94 on the eval seqs)
  - joints_2D_norm (N, V, J, 2)  the head's own soft-argmax, [0,1] norm coords
  - conf           (N, V, J)     heatmap peak values
  - f_img          (N, J, C) f16 encoder features (ResNet50 layer3, C=1024)
                   grid_sampled at the LEFT-view joints_2D_norm
                   (align_corners=True matches the softargmax /(W-1) norm)

T_world_cam / T_world_mid / GT / mask are NOT cached — the dataset loader
already serves them (poses, transforms, body_tracking).

Views decision (GATE 33-0): the backbone forward is stereo BY CONSTRUCTION
(the head concatenates both views' feature maps channel-wise), so the cache
stores both views' coords, but f_img is exported for the LEFT view only —
all Task 33 arms are monocular-left, matching eval.py's left-camera metric.

Sharding: pass --sequences seqA,seqB,... and run one process per GPU. The
target sequences are placed in the config's `val` split so iteration is
ORDERED and uses the clean (identical) processing; buffers flush per
sequence to keep RAM at ~one sequence of f_img.
"""

from pathlib import Path

import lightning as L
import numpy as np
import torch
import torch.nn.functional as F
import typer
from tqdm import tqdm

from hydra.utils import instantiate

from framevision import autoloading as al

app = typer.Typer()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

KEYS = ("joints_3D_cc", "joints_2D_norm", "conf", "f_img")


@app.command()
def main(
    data: Path = typer.Option(..., help="Path to the dataset"),
    load: str = typer.Option("official_backbone", help="Backbone checkpoint (name or path)"),
    cache_name: str = typer.Option("t33", help="Cache folder name to write"),
    sequences: str = typer.Option(..., help="Comma-separated sequence names this shard exports"),
    batch_size: int = typer.Option(32, help="Batch size"),
):
    L.seed_everything(42)

    seqs = [s for s in sequences.split(",") if s]
    assert seqs, "empty --sequences"

    ckpt_path = al.find_ckpt_path(load) or Path(load)
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = checkpoint["hyper_parameters"]["hydra"]
    config["dataset-path"] = str(data)
    config["dataset"]["root_dir"] = str(data)
    # ordered + clean processing: everything goes through the val split
    config["dataset"]["split"] = {"train": seqs, "val": seqs}
    config["dataset"]["batch_size"] = batch_size
    config.pop("ckpt-path", None)

    objects = instantiate(config)
    objects.model.load_state_dict(checkpoint["state_dict"], strict=False)

    net = objects.model.network
    net = getattr(net, "_orig_mod", net)
    net = net.to(device).eval()
    encoder, head = net.encoder, net.keypoint_predictor

    datamodule = objects.dataset
    datamodule.setup()
    loader = datamodule.val_dataloader()

    buffers: dict[tuple[str, str], dict[int, tuple]] = {}
    open_seq = None

    for batch in tqdm(loader, desc=f"cache33 [{seqs[0]}..]"):
        images = batch["images"].to(device, non_blocking=True)
        K = batch["intrinsics_norm"]["K"].to(device, non_blocking=True)
        d = batch["intrinsics_norm"]["d"].to(device, non_blocking=True)

        with torch.no_grad():
            feats = encoder(images)  # list of (B, 1, V, C, H, W)
            pred = head(feats, K=K, d=d)

        j3d = pred["joints_3D_cc"][:, 0].float().cpu()  # (B, V, J, 3)
        j2d = pred["joints_2D_norm"][:, 0].float().cpu()  # (B, V, J, 2)
        conf = pred["heatmaps2D"][:, 0].amax((-1, -2)).float().cpu()  # (B, V, J)

        fmap = feats[-1][:, 0, 0].float()  # (B, C, H, W) left view
        grid = pred["joints_2D_norm"][:, 0, 0].unsqueeze(1).float() * 2 - 1  # (B, 1, J, 2)
        f_img = F.grid_sample(fmap, grid, mode="bilinear", align_corners=True)
        f_img = f_img[:, :, 0].permute(0, 2, 1).half().cpu()  # (B, J, C)

        idxs = batch["meta"]["idx"]  # (B, 1)
        assert idxs.shape[-1] == 1, "expected per-frame (T=1) batches"

        for b, (seq, act) in enumerate(zip(batch["meta"]["sequence"], batch["meta"]["action"])):
            if open_seq is not None and seq != open_seq:
                flush(buffers, data, cache_name, open_seq)
            open_seq = seq
            buffers.setdefault((seq, act), {})[int(idxs[b, 0])] = (
                j3d[b], j2d[b], conf[b], f_img[b])

    if open_seq is not None:
        flush(buffers, data, cache_name, open_seq)
    assert not buffers, f"unflushed buffers remain: {list(buffers)}"
    print("DONE cache33:", ",".join(seqs))


def flush(buffers, data: Path, cache_name: str, seq: str):
    done = [k for k in buffers if k[0] == seq]
    for key in done:
        rows = buffers.pop(key)
        idxs = sorted(rows)
        assert idxs == list(range(len(idxs))), \
            f"non-contiguous frame indices for {key}: {idxs[:5]}..{idxs[-5:]}"
        stacked = [torch.stack([rows[i][j] for i in idxs]) for j in range(len(KEYS))]
        folder = data / key[0] / "actions" / key[1] / "cache" / cache_name
        folder.mkdir(parents=True, exist_ok=True)
        for name, tensor in zip(KEYS, stacked):
            if name == "f_img":
                # raw .npy so the dataset loader can mmap it (page cache is
                # shared across workers; npz would be copied per worker)
                np.save(folder / f"{name}.npy", tensor.numpy())
            else:
                np.savez(folder / f"{name}.npz", motions=tensor.numpy())


if __name__ == "__main__":
    app()
