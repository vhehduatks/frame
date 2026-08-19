"""Task 34-DIAG: cache-swap evaluation for OurStage2 checkpoints.

Clones eval.py's checkpoint-config load path, but builds TWO cached val
dataloaders (--cache-name for coords + everything, --fimg-from for a second
cache whose f_img replaces the first's) zipped in lockstep, and optionally
dumps per-frame per-joint input/output errors to an npz for offline curves.

Internal splits only (Task 34-DIAG is 0-official-contact by design): pass
--val-split explicitly, e.g. actor06/07.
"""

from pathlib import Path

import lightning as L
import numpy as np
import torch
import typer

from framevision import geometry as geo

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = typer.Typer()


def build_objects(load: str, data: Path, cache_name: str, val_split: str, seq_len: int, undersampling: int):
    from hydra.utils import instantiate
    from framevision import autoloading as al

    ckpt_path = al.find_ckpt_path(load) or Path(load)
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = checkpoint["hyper_parameters"]["hydra"]
    config["dataset-path"] = str(data)
    config["dataset"]["root_dir"] = str(data)
    if cache_name:
        config["dataset"]["cache_name"] = cache_name
    if val_split:
        config["dataset"]["split"]["val"] = [s for s in val_split.split(",") if s]
    if seq_len:
        config["dataset"]["sequence_length"] = seq_len
    if undersampling:
        config["dataset"]["undersampling_factor"] = undersampling
    config.pop("ckpt-path", None)
    objects = instantiate(config)
    objects.model.load_state_dict(checkpoint["state_dict"], strict=False)
    return objects


@app.command()
def main(
    data: Path = typer.Option(..., help="Dataset root"),
    load: str = typer.Option(..., help="Checkpoint name or path"),
    cache_name: str = typer.Option(None, help="Cache for coords + default f_img (overrides the stored one)"),
    fimg_from: str = typer.Option(None, help="Second cache; its f_img replaces the primary's"),
    val_split: str = typer.Option("actor06_seq1,actor06_seq2,actor07_seq1,actor07_seq2"),
    seq_len: int = typer.Option(1),
    undersampling: int = typer.Option(1),
    dump: Path = typer.Option(None, help="npz path for per-frame per-joint error dumps"),
):
    L.seed_everything(42)

    objects = build_objects(load, data, cache_name, val_split, seq_len, undersampling)
    model = objects.model.network.to(device).eval()
    dm = objects.dataset
    dm.batch_size = 32
    dm.setup()
    loader = dm.val_dataloader()

    loader_b = None
    if fimg_from:
        objects_b = build_objects(load, data, fimg_from, val_split, seq_len, undersampling)
        dmb = objects_b.dataset
        dmb.batch_size = 32
        dmb.setup()
        loader_b = dmb.val_dataloader()

    preds, gts, coarse_w = [], [], []
    iter_b = iter(loader_b) if loader_b is not None else None
    for batch in loader:
        cache = {k: v.to(device, non_blocking=True) for k, v in batch["cache"].items()}
        if iter_b is not None:
            batch_b = next(iter_b)
            # lockstep alignment check: identical camera poses => same frames
            assert torch.equal(
                batch["poses"]["vr"]["egocam_middle"], batch_b["poses"]["vr"]["egocam_middle"]
            ), "dataloaders desynced"
            cache["f_img"] = batch_b["cache"]["f_img"].to(device, non_blocking=True)

        joints = cache[objects.model.cache_entry or "joints_3D_cc"]
        lTm = batch["transforms"]["egocam_left_to_egocam_middle"].to(device, non_blocking=True)
        rTm = batch["transforms"]["egocam_right_to_egocam_middle"].to(device, non_blocking=True)
        mTw = batch["poses"]["vr"]["egocam_middle"].to(device, non_blocking=True)
        gt = batch["body_tracking"]["joints_3D"].to(device, non_blocking=True)
        cam_poses = batch["cam_poses"]["vr"].to(device, non_blocking=True)

        with torch.no_grad():
            out = model(joints, left2middle=lTm, right2middle=rTm, middle2world=mTw, cache=cache)

        pred_w = out["joints_3D"][:, -1] if "joints_3D" in out else None
        # coarse (input) prediction in world, left view, last step
        coarse = geo.rototranslate(joints[:, :, 0], cam_poses[:, :, 0])[:, -1]

        preds.append(pred_w.cpu().float())
        gts.append(gt[:, -1].cpu().float())
        coarse_w.append(coarse.cpu().float())
    if iter_b is not None:
        try:
            next(iter_b)
            raise AssertionError("secondary loader longer than primary")
        except StopIteration:
            pass

    pred = torch.cat(preds)
    gt = torch.cat(gts)
    coarse = torch.cat(coarse_w)

    err_out = torch.norm(pred - gt, dim=-1)  # (N, J)
    err_in = torch.norm(coarse - gt, dim=-1)
    print(f"frames: {len(pred)}")
    print(f"INPUT  (coarse) MPJPE: {err_in.mean() * 1000:.2f}mm")
    print(f"OUTPUT (refined) MPJPE: {err_out.mean() * 1000:.2f}mm")
    print(f"delta: {(err_out.mean() - err_in.mean()) * 1000:+.2f}mm")

    # overshoot signature: binned output-vs-input error (per-frame means)
    fi, fo = err_in.mean(-1) * 1000, err_out.mean(-1) * 1000
    qs = torch.quantile(fi, torch.linspace(0, 1, 11))
    rows = []
    for i in range(10):
        m = (fi >= qs[i]) & (fi <= qs[i + 1])
        rows.append((float(fi[m].mean()), float(fo[m].mean()), int(m.sum())))
    print("input-decile -> (mean in, mean out, n):")
    for r in rows:
        print(f"  {r[0]:7.1f} -> {r[1]:7.1f}  (n={r[2]})")

    if dump:
        np.savez_compressed(
            dump, err_in=err_in.numpy(), err_out=err_out.numpy(),
            corr=torch.norm(pred - coarse, dim=-1).numpy())
        print("dumped", dump)


if __name__ == "__main__":
    app()
