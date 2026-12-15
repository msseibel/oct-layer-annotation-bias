"""PyTorch-Lightning wrapper: supervised simple_sdnet on the shared boundary frame.

Loss (cfg loss.type): "huber" (default; delta 0.5 px) on the ordered boundary positions, or "ce"
(bias injection family): cross-entropy of the label row under each column's depth distribution
(model.boundary_nll). Either is masked to the (dataset, slot, column) entries the sample annotates.
Nothing else (no Dice, no std / continuity / topology terms, no reconstruction).
Boundary frame: cfg frame ("v1" default, "iowa"; simple_sdnet/frame.py).
Conditioning (cfg model.cond_dim > 0): the batch carries `cond` (simple_sdnet/data.BScanDataset),
passed to the network (style prompt or dataset one-hot, model.SimpleSDNet).

Validation: one loader per dataset. For every (dataset, slot) it accumulates, in SOURCE pixels
(crop-frame px / scale_h) and um (x axial um/px), the signed bias mean(pred - gt) and the MAD,
against the arm's own labels. Because an arm's labels differ from the stored ones by a known
constant per (dataset, line), the bias against the stored labels is bias + row shift; that and
cross-arm comparisons are done offline (simple_sdnet/evaluate.py) on the test split.
"""
import json
import os

import numpy as np
import pytorch_lightning as pl
import torch

from . import frame
from .model import SDNetLoss, SimpleSDNet


class SimpleSDNetModule(pl.LightningModule):
    def __init__(self, cfg, val_datasets):
        super().__init__()
        self.cfg = cfg
        self.val_datasets = list(val_datasets)
        self.ds_names = sorted(frame.DATASETS)
        self.slots = frame.slots(cfg.get("frame", "v1"))
        m = cfg["model"]
        self.net = SimpleSDNet(n_classes=len(self.slots) + 1, backbone=m["backbone"],
                               encoder_weights=m["encoder_weights"], feat_channels=m["feat_channels"],
                               head_channels=m["head_channels"], head_kernel_size=m["head_kernel_size"],
                               cond_dim=int(m.get("cond_dim", 0) or 0),
                               film_sites=(list(m["film_sites"]) if m.get("film_sites") not in (None, "all")
                                           else None))
        lw = cfg["loss"]
        self.crit = SDNetLoss(w_reg=1.0, w_dice=0.0, w_std=0.0, w_continuity=0.0, huber_delta=lw["huber_delta"],
                              loss_type=lw.get("type", "huber"))
        self._acc = None
        # validation readout: "ordered" = soft-argmax after enforce_order,
        # "raw" = soft-argmax of each slot's own distribution. With the CE loss the ordering is not
        # trained, so slots a dataset does not annotate can drag annotated ones (A2A ILM -57 um,
        # analysis/injection/inspect_ilm_a2a.py); the other readout is logged alongside.
        self.readout = cfg.get("readout", "ordered")
        assert self.readout in ("ordered", "raw"), self.readout

    def forward(self, img, cond=None):
        return self.net(img, cond)

    # -- training -----------------------------------------------------------------------------
    def training_step(self, batch, batch_idx):
        out = self.net(batch["img"], batch.get("cond"))
        gt = batch["gt_surface"]
        loss, parts = self.crit(out, gt)
        bs = gt.shape[0]
        self.log("train/loss", loss, prog_bar=True, batch_size=bs)
        self.log("train/mae_px", parts["mae_px"], prog_bar=True, batch_size=bs)
        if "kl_nats" in parts:
            self.log("train/kl_nats", parts["kl_nats"], batch_size=bs)
        return loss

    # -- validation ---------------------------------------------------------------------------
    def on_validation_epoch_start(self):
        G = len(self.slots)
        z = lambda: np.zeros((len(self.val_datasets), G))  # noqa: E731
        self._acc = dict(n=z(), bias_px=z(), abs_px=z(), bias_um=z(), abs_um=z(), sq_px=z(),
                         alt_bias_um=z(), alt_abs_um=z())

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        out = self.net(batch["img"], batch.get("cond"))
        gt = batch["gt_surface"]
        H = batch["img"].shape[2]
        valid = (gt > 0) & (gt < H)
        main, alt = ("raw_positions", "positions") if self.readout == "raw" else ("positions", "raw_positions")
        to_src = batch["scale_h"].to(gt.dtype)[:, None, None]
        um = batch["axial_um"].to(gt.dtype)[:, None, None]
        d = (out[main] - gt) / to_src                                                        # source px
        d_um = d * um
        d_alt_um = (out[alt] - gt) / to_src * um
        v = valid.to(gt.dtype)
        a = self._acc
        k = dataloader_idx
        a["n"][k] += v.sum(dim=(0, 2)).cpu().numpy()
        a["bias_px"][k] += (d * v).sum(dim=(0, 2)).cpu().numpy()
        a["abs_px"][k] += (d.abs() * v).sum(dim=(0, 2)).cpu().numpy()
        a["sq_px"][k] += (d ** 2 * v).sum(dim=(0, 2)).cpu().numpy()
        a["bias_um"][k] += (d_um * v).sum(dim=(0, 2)).cpu().numpy()
        a["abs_um"][k] += (d_um.abs() * v).sum(dim=(0, 2)).cpu().numpy()
        a["alt_bias_um"][k] += (d_alt_um * v).sum(dim=(0, 2)).cpu().numpy()
        a["alt_abs_um"][k] += (d_alt_um.abs() * v).sum(dim=(0, 2)).cpu().numpy()

    def on_validation_epoch_end(self):
        a = self._acc
        n = np.maximum(a["n"], 1)
        table, mads, mads_px = {}, [], []
        for k, ds in enumerate(self.val_datasets):
            table[ds] = {}
            for g, slot in enumerate(self.slots):
                if a["n"][k, g] == 0:
                    continue
                row = dict(n=int(a["n"][k, g]), bias_px=a["bias_px"][k, g] / n[k, g], mad_px=a["abs_px"][k, g] / n[k, g],
                           rmse_px=float(np.sqrt(a["sq_px"][k, g] / n[k, g])),
                           bias_um=a["bias_um"][k, g] / n[k, g], mad_um=a["abs_um"][k, g] / n[k, g],
                           readout=self.readout,
                           other_readout_bias_um=a["alt_bias_um"][k, g] / n[k, g],
                           other_readout_mad_um=a["alt_abs_um"][k, g] / n[k, g])
                table[ds][slot] = row
                mads.append(row["mad_um"])
                mads_px.append(row["mad_px"])
                self.log(f"val/{ds}/{slot}/mad_um", row["mad_um"], sync_dist=True)
                self.log(f"val/{ds}/{slot}/bias_um", row["bias_um"], sync_dist=True)
            if table[ds]:
                self.log(f"val/{ds}/mad_um", float(np.mean([r["mad_um"] for r in table[ds].values()])), sync_dist=True)
        # macro over (dataset, slot): every annotated pair counts once
        self.log("val_mad_um", float(np.mean(mads)) if mads else float("nan"), prog_bar=True, sync_dist=True)
        self.log("val_mad_px", float(np.mean(mads_px)) if mads_px else float("nan"), sync_dist=True)
        if self.trainer.is_global_zero and not self.trainer.sanity_checking:
            path = os.path.join(self.cfg["output_dir"], "val_tables")
            os.makedirs(path, exist_ok=True)
            with open(os.path.join(path, f"epoch{self.current_epoch:03d}_step{self.global_step}.json"), "w") as f:
                json.dump(dict(epoch=self.current_epoch, step=self.global_step, table=table), f, indent=1)

    # -- optimisation -------------------------------------------------------------------------
    def configure_optimizers(self):
        o = self.cfg["optim"]
        opt = torch.optim.AdamW(self.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])
        total = int(self.trainer.estimated_stepping_batches)
        warm = int(o["warmup_steps"])
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / max(1, total)))))
        return dict(optimizer=opt, lr_scheduler=dict(scheduler=sched, interval="step"))
