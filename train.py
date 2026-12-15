"""Supervised simple_sdnet training on several datasets in one shared boundary frame.

Hydra + PyTorch-Lightning (loggers, checkpoints, provenance). `arm` names the label operations applied to the
training AND validation labels (data/label_ops/<arm>.json). The paper runs use configs/inj7.yaml (frame iowa, the
injection split, cross-entropy loss, the seven main boundaries); the arm is one of data/label_ops/inj_*.json
(simple_sdnet/tools/make_injection_ops.py):

    python train.py --config-name inj7 arm=inj_S0 seed=0                  # native model
    python train.py --config-name inj7 arm=inj_S1v2_P1_d15p5              # shifted model, assignment P1

cfg `style` draws label shifts independently of the dataset (random-shift control) and sets the network's extra
input (style.prompt=dataset: one-hot dataset ID, the ID model); see configs/inj7.yaml.
"""
import json
import os
import shutil
import subprocess

import hydra
import pytorch_lightning as pl
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, WeightedRandomSampler

from simple_sdnet import data, frame
from simple_sdnet.lit import SimpleSDNetModule

REPO = os.path.dirname(os.path.abspath(__file__))


def provenance(out_dir, cfg):
    def git(*a):
        try:
            return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True, check=True).stdout
        except Exception as e:  # noqa
            return f"<git failed: {e}>"
    with open(os.path.join(out_dir, "git_commit.txt"), "w") as f:
        f.write(git("rev-parse", "HEAD"))
    with open(os.path.join(out_dir, "git_diff.patch"), "w") as f:
        f.write(git("diff", "HEAD"))
    OmegaConf.save(cfg, os.path.join(out_dir, "config_resolved.yaml"), resolve=True)
    shutil.copy(os.path.join(REPO, "data", "label_ops", f"{cfg.arm}.json"), os.path.join(out_dir, "label_ops.json"))
    st = cfg.get("style") or {}
    if st.get("mode") == "random" and st.get("anchors"):
        shutil.copy(os.path.join(REPO, st.anchors), os.path.join(out_dir, "style_anchors.json"))
    if cfg.get("splits_json"):
        sj = cfg.splits_json if os.path.isabs(cfg.splits_json) else os.path.join(REPO, cfg.splits_json)
        shutil.copy(sj, os.path.join(out_dir, "splits.json"))


def style_setup(cfg):
    """(style_sampler or None, cond_mode, cond_datasets, keep_slots) from cfg.style / cfg.loss_slots,
    with consistency checks against model.cond_dim."""
    from simple_sdnet import style as st
    s = cfg.get("style") or {}
    mode, prompt = s.get("mode"), s.get("prompt")
    assert mode in (None, "random", "discrete"), mode
    assert prompt in (None, "style", "zero", "dataset"), prompt
    sampler = None
    if mode == "random":
        anchors = st.load_anchors(s.anchors) if s.get("anchors") and float(s.get("p_anchor", 0)) > 0 else None
        sampler = st.StyleSampler(s.common_um, s.slot_um, s.lateral_um, s.get("p_anchor", 0.0), anchors)
        assert cfg.get("frame") == "iowa", "the style model is defined on frame iowa"
    elif mode == "discrete":                     # S2b: one of s.values per B-scan access, all main slots
        sampler = st.StyleSampler(values=list(s["values"]))
        assert cfg.get("frame") == "iowa", "the style model is defined on frame iowa"
        assert prompt is None, "S2b has no prompt"
    if prompt in ("style", "zero"):
        assert mode == "random", "a style prompt needs style.mode=random"
    cond_dim = {None: 0, "style": st.PROMPT_DIM, "zero": st.PROMPT_DIM, "dataset": len(cfg.train_datasets)}[prompt]
    assert int(cfg.model.get("cond_dim", 0) or 0) == cond_dim, f"model.cond_dim must be {cond_dim} for prompt {prompt}"
    ls = cfg.get("loss_slots", "all")
    keep = None if ls == "all" else (list(st.MAIN_SLOTS) if ls == "main" else list(ls))
    return sampler, prompt, list(cfg.train_datasets), keep


def check_injection(ops, records, split):
    """Every volume of an op with per-volume injected bias must be in its table (no silent 0)."""
    for ds in {r["dataset"] for r in records}:
        table = (ops.get(ds) or {}).get("volume_beta_um")
        if table is None:
            continue
        missing = sorted({r["volume"] for r in records if r["dataset"] == ds} - set(table))
        assert not missing, f"{split} {ds}: {len(missing)} volumes without an injected bias, e.g. {missing[:3]}"


@hydra.main(config_name="config", config_path="configs", version_base=None)
def main(cfg: DictConfig):
    out_dir = HydraConfig.get().runtime.output_dir
    OmegaConf.update(cfg, "output_dir", out_dir, merge=False)
    os.makedirs(out_dir, exist_ok=True)
    pl.seed_everything(cfg.seed, workers=True)
    frame_name = cfg.get("frame", "v1")
    splits_json = cfg.get("splits_json")
    style_sampler, cond_mode, cond_datasets, keep_slots = style_setup(cfg)
    if keep_slots is not None:
        unknown = sorted(set(keep_slots) - set(frame.slots(frame_name)))
        assert not unknown, f"loss_slots not in frame {frame_name}: {unknown}"
    cov = frame.check(list(cfg.train_datasets), frame_name, keep_slots,
                      single_source_ok=list(cfg.get("single_source_ok") or []))
    print(f"[frame] {frame_name}; split file {splits_json or 'data/splits.json'}; loss {cfg.loss.get('type', 'huber')}")
    print("[frame] slot coverage:", json.dumps(cov))
    provenance(out_dir, cfg)

    ops = data.load_label_ops(cfg.arm)
    print(f"[style] sampler {'on' if style_sampler else 'off'}; prompt {cond_mode}; loss slots "
          f"{keep_slots or 'all'}", flush=True)
    size = (cfg.image_height, cfg.image_width)
    cache = os.path.join(REPO, "cache")
    train_recs = data.build_index("train", cfg.train_datasets, cfg.data_root, splits_json=splits_json,
                                  min_valid_frac=cfg.min_valid_frac, cache_dir=cache)
    check_injection(ops, train_recs, "train")
    weights, p_ds = data.sampling_weights(train_recs, cfg.sampling_alpha)
    print(f"[data] {len(train_recs)} training B-scans; draw probability per dataset: "
          + ", ".join(f"{d} {p:.3f}" for d, p in p_ds.items()))
    tsp = cfg.get("target_spacing_um")
    sv = cfg.get("svdna") or {}
    svdna_k = (sv.get("k_min", 20), sv.get("k_max", 50))
    extra = {}
    for folder in (sv.get("extra_donor_folders") or []):     # image-only donor pools, e.g. RETOUCH_sitk/Cirrus
        recs = data.unlabelled_records(cfg.data_root, folder)
        extra[folder] = (recs, data.build_unlabelled_donor_pipeline(size, tsp))
        print(f"[data] extra SVDNA donor pool {folder}: {len(recs)} B-scans with a retina box", flush=True)
    train_ds = data.BScanDataset(train_recs, data.build_pipeline(True, ops, size, target_spacing_um=tsp, svdna_k=svdna_k,
                                                                 frame_name=frame_name, keep_slots=keep_slots),
                                 train=True, seed=cfg.seed, svdna_mode=sv.get("mode"),
                                 donor_pipeline=data.build_pipeline(False, data.load_label_ops("native"), size,
                                                                    target_spacing_um=tsp, frame_name=frame_name),
                                 donor_bank_per_dataset=sv.get("bank_per_dataset", 256), bank_workers=cfg.num_workers,
                                 extra_donor_pools=extra or None, style_sampler=style_sampler, cond_mode=cond_mode,
                                 cond_datasets=cond_datasets)
    print(f"[data] svdna mode={sv.get('mode')} k={svdna_k}", flush=True)
    sampler = WeightedRandomSampler(weights, num_samples=cfg.steps_per_epoch * cfg.batch_size, replacement=True,
                                    generator=torch.Generator().manual_seed(cfg.seed))
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=sampler, num_workers=cfg.num_workers,
                              pin_memory=True, drop_last=True, persistent_workers=cfg.num_workers > 0,
                              worker_init_fn=data.worker_single_thread if sv.get("mode") else None)

    val_loaders = []
    for ds in cfg.val_datasets:
        recs = data.subsample_evenly(
            data.build_index("valid", [ds], cfg.data_root, splits_json=splits_json, min_valid_frac=cfg.min_valid_frac,
                             cache_dir=cache),
            cfg.val_max_bscans_per_dataset)
        check_injection(ops, recs, "valid")
        print(f"[data] valid {ds}: {len(recs)} B-scans")
        vds = data.BScanDataset(recs, data.build_pipeline(False, ops, size, target_spacing_um=cfg.get("target_spacing_um"),
                                                          frame_name=frame_name, keep_slots=keep_slots),
                                train=False, seed=cfg.seed, style_sampler=style_sampler, cond_mode=cond_mode,
                                cond_datasets=cond_datasets)
        val_loaders.append(DataLoader(vds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers,
                                      pin_memory=True, persistent_workers=cfg.num_workers > 0))

    model = SimpleSDNetModule(OmegaConf.to_container(cfg, resolve=True), cfg.val_datasets)
    loggers = [pl.loggers.CSVLogger(save_dir=out_dir, name="lightning_logs")]
    if "wandb" in cfg.logger:
        loggers.append(pl.loggers.WandbLogger(save_dir=out_dir, project="annotation-convention",
                                              name=f"{cfg.arm}_{os.path.basename(out_dir)}",
                                              config=OmegaConf.to_container(cfg, resolve=True)))
    # NOTE: with pytorch-lightning 2.6.5, save_last=True on a monitored top-1 checkpoint rewrites
    # last.ckpt ONLY when a new best is saved, so last.ckpt = the best-validation checkpoint, not the final one.
    # checkpoint_final: true keeps the best checkpoint and saves the true final weights every epoch as last.ckpt.
    ckdir = os.path.join(out_dir, "checkpoints")
    if cfg.get("checkpoint_final", False):
        callbacks = [
            pl.callbacks.ModelCheckpoint(dirpath=ckdir, monitor="val_mad_um", mode="min", save_top_k=1, save_last=False,
                                         filename="best-{epoch:03d}-{val_mad_um:.3f}"),
            pl.callbacks.ModelCheckpoint(dirpath=ckdir, monitor=None, save_top_k=1, save_last=True, every_n_epochs=1,
                                         save_on_train_epoch_end=True, filename="final-{epoch:03d}"),
        ]
    else:
        callbacks = [pl.callbacks.ModelCheckpoint(dirpath=ckdir, monitor="val_mad_um", mode="min", save_top_k=1,
                                                  save_last=True, filename="best-{epoch:03d}-{val_mad_um:.3f}")]
    callbacks.append(pl.callbacks.LearningRateMonitor(logging_interval="step"))
    trainer = pl.Trainer(accelerator=cfg.accelerator, devices=cfg.devices, max_epochs=cfg.max_epochs,
                         precision=cfg.precision, logger=loggers, callbacks=callbacks, log_every_n_steps=25,
                         num_sanity_val_steps=1, limit_val_batches=cfg.get("limit_val_batches", 1.0),
                         limit_train_batches=cfg.get("limit_train_batches", 1.0),
                         check_val_every_n_epoch=int(cfg.get("check_val_every_n_epoch", 1)),
                         gradient_clip_val=cfg.get("gradient_clip_val", None), deterministic=False)
    print("[run] output dir:", out_dir)
    trainer.fit(model, train_loader, val_loaders, ckpt_path=cfg.get("resume_from", None))


if __name__ == "__main__":
    main()
