import functools
from pathlib import Path
from typing import Any, Optional, Type

import torch
import torch.nn as nn
import torch.optim as optim
from lightning import LightningModule
from torchmetrics.collections import MetricCollection

Optimizer = Type[optim.Optimizer] | functools.partial
Scheduler = Type[optim.lr_scheduler._LRScheduler] | functools.partial


class FrameModule(LightningModule):
    def __init__(
        self,
        network: nn.Module,
        loss: nn.Module,
        optimizer_class: Optimizer,
        metric: Optional[MetricCollection] = None,
        scheduler_config: dict[str, Any] = None,
        cache_entry: str = "",
        compiled: bool = True,
    ):
        super().__init__()
        self.network = torch.compile(network) if compiled else network
        self.loss_fn = loss
        self.metric = metric
        self.optimizer_class = optimizer_class
        self.scheduler_config = scheduler_config
        self.use_cache = cache_entry != ""
        self.cache_entry = cache_entry

        if cache_entry:
            self._forward = self._cached_forward

    def _forward(self, batch, **kwargs):
        images, K, d = batch["images"], batch["intrinsics_norm"]["K"], batch["intrinsics_norm"]["d"]
        # Arm A (IEEE VR 2027): hmd12 passthrough for the injection adapter (ignored otherwise).
        extra = {"hmd12": batch["hmd12"].float()} if "hmd12" in batch else {}

        return self.network(images, K=K, d=d, **extra)

    def _cached_forward(self, batch, **kwargs):
        joints_3D = batch["cache"][self.cache_entry]
        lTm = batch["transforms"]["egocam_left_to_egocam_middle"]
        # Monocular adaptation: the right camera transform is absent for V=1.
        rTm = batch["transforms"].get("egocam_right_to_egocam_middle")
        mTw = batch["poses"]["vr"]["egocam_middle"]
        kwargs = {}
        if "sensors" in batch:
            kwargs["sensors"] = batch["sensors"].float()
        if "conf" in batch:
            kwargs["conf"] = batch["conf"].float()
        # Task 33: models that consume more than one cache key (e.g. f_img)
        # declare `wants_cache_dict = True` and get the whole dict.
        net = getattr(self.network, "_orig_mod", self.network)
        if getattr(net, "wants_cache_dict", False):
            kwargs["cache"] = batch["cache"]

        return self.network(joints_3D, middle2world=mTw, left2middle=lTm, right2middle=rTm, **kwargs)

    def training_step(self, batch, batch_idx):
        output = self._forward(batch)

        # Compute loss
        loss, details = self.loss_fn(output, batch)

        self.log_loss(details, prefix="train", batch_size=batch["skeleton"].size(0))
        return loss

    def validation_step(self, batch, batch_idx):
        output = self._forward(batch)

        loss, details = self.loss_fn(output, batch)

        self.log_loss(details, prefix="val/loss")

        if self.metric is not None:
            self.metric.update(output, batch)

        return loss

    def configure_optimizers(self):
        optimizer = self.optimizer_class(self.network.parameters())
        scheduler_config = self.scheduler_config

        if scheduler_config is not None:
            scheduler_class = scheduler_config["scheduler"]

            scheduler_config["scheduler"] = scheduler_class(optimizer)
            return [optimizer], [dict(scheduler_config)]  # To be sure it is not a OmegaConf object

        return optimizer

    def store_hydra_configuration(self, hparams):
        self.save_hyperparameters(dict(hydra=hparams))

    @classmethod
    def load(cls, name: Path | str, **kwargs):
        from framevision.utils.autoloading import load_model

        return load_model(name, **kwargs)

    @classmethod
    def load_from_file(cls, checkpoint_path: Path):
        from framevision.utils.autoloading import load_model_from_file

        return load_model_from_file(checkpoint_path)

    def on_validation_epoch_end(self):
        if self.metric is not None:
            self.log_dict(self.metric.compute(), on_step=False, on_epoch=True)

        if self.metric is not None:
            self.metric.reset()

        return super().on_validation_epoch_end()

    def log_loss(self, loss_details, prefix="", batch_size=None):
        for key, value in loss_details.items():
            self.log(f"{prefix}/{key}", value.mean(), batch_size)
