# Separating Model Error from Annotation Bias in OCT Layer Segmentation

Code for the paper. It covers three parts:

1. **Annotation bias in public OCT datasets**: where each dataset places each retinal boundary relative to the
   image edge (`analysis/annotation_bias/`).
2. **siMAD**: the shift-invariant mean absolute distance, which removes a constant offset per dataset and boundary
   before scoring (`ranking_metrics.py`, `min_mad_shift`).
3. **U-Net experiments**: injected biases, the dataset-ID model and the validation of siMAD
   (`simple_sdnet/`, `train.py`, `evaluate*.py`, `analysis/injection/`, `analysis/simad_validation/`).

## Layout

```
simple_sdnet/            U-Net (softmax over depth per A-scan and boundary), data pipeline, boundary frame
  frame.py               shared boundary frame "iowa": the seven boundaries and how each dataset maps onto them
  tools/                 split files, label operations (native labels, injected shifts), target spacing
  vendor/                readers and augmentations (see vendor/PROVENANCE.md)
configs/                 Hydra configs: config.yaml (base) <- injection.yaml <- inj7.yaml (paper runs)
data/                    splits, evaluation sets, label operations, OCTA500 diagnosis labels
train.py                 training (Hydra)
evaluate_injection.py    prediction caches for every run on identical B-scans, injected-bias analysis
ranking_metrics.py       MAD, siMAD, failure rate F_20 and the offset c from those caches
probe_injection.py       linear probe: which training set a held-out volume resembles (uses probe_dataset_id.py)
evaluate_s3b_s1v2.py     dataset-ID model (FiLM): predictions under every ID, ID-vs-image regression
analysis/annotation_bias/  bias measurement, bootstrap, label morphology, bias figure and table
analysis/injection/        figures of the injected-bias and dataset-ID experiments
analysis/simad_validation/ siMAD validation with injected biases and the siMAD table
```

## Setup

```
pip install -r requirements.txt
export OCT_DATA_ROOT=/path/to/converted/datasets
```

The code reads each dataset as converted volumes, `$OCT_DATA_ROOT/<DATASET>_sitk/<volume>/data.nii.gz` with the
boundaries in `boundaries.npy` (surfaces x B-scans x A-scans, rows). The datasets are not redistributed here;
download them from their original sources (OCTA500, DOCTR, DukeAMD (A2A), HCMS, OCT5k, HEG (Tian), AROI,
DukeDME, Isfahan, OCTAVE) and convert them to this layout. The split files in `data/` name the volume folders.

## Reproducing the paper

**Annotation bias (Sec. 2, appendix).** CPU only.

```
cd analysis/annotation_bias
python conventions_all.py --index_correction                    # landmarks of every set and boundary
python conventions_all.py --index_correction --subset healthy
python bootstrap_conventions.py                                  # bias per set and boundary, bootstrap CIs
python bootstrap_conventions.py --subset healthy
python octa500_fov_check.py                                      # OCTA500 3mm vs 6mm
python paper_fig_audit.py                                        # bias figure + table -> figures/
python line_morphometry.py                                       # label morphology (appendix)
python line_morphometry_figs.py --part paper_data                # B-scan crops of the figure (needs the data)
python line_morphometry_figs.py --part paper                     # Fig. label morphology -> figures/
```

The measured landmarks, bootstrap results and morphology measures used in the paper are included as JSON, so
`paper_fig_audit.py` runs without the data.

**Training.** One GPU; the paper runs use `configs/inj7.yaml` (seven boundaries, cross-entropy).

```
python train.py --config-name inj7 arm=inj_S0 seed=0                     # native model (seeds 0, 1)
python train.py --config-name inj7 arm=inj_S1v2_P1_d15p5 seed=0          # shifted model, assignments P1-P3
python train.py --config-name inj7 arm=inj_S2b_d15p5 style.mode=discrete 'style.values=[-15.5,0.0,15.5]'   # random-shift control
python train.py --config-name inj7 arm=inj_S0 style.prompt=dataset model.cond_dim=6 run_label=inj7/inj_S3b_seed0   # ID model
python train.py --config-name inj7 arm=inj_S1v2_P1_d15p5 style.prompt=dataset model.cond_dim=6 run_label=inj7/inj_S3b_S1v2_P1_seed0
```

Runs go to `outputs/<run_label>/<timestamp>/`; `checkpoints/last.ckpt` is the best-validation checkpoint.

Run names in configs, file names and code:

| code | paper |
|---|---|
| `S0` (`inj_S0`) | native model |
| `S1v2` (`inj_S1v2_P{1,2,3}_d15p5`) | shifted model, assignments P1-P3 |
| `S2b` (`inj_S2b_d15p5`) | random-shift control |
| `S3b` (`style.prompt=dataset`) | ID model |

**Injected bias.** Prediction caches on identical B-scans, then the analysis (`--skip_predict` reuses the caches):

```
python evaluate_injection.py --ref <native seed 0> --runs <native seed 1> <shifted P1..P3> <control> --out outputs/inj_eval
python probe_injection.py --ref <native seed 0> --runs <shifted P1..P3> --out outputs/probe
python analysis/injection/fig_s1_patterns.py --design v2 --s1_eval outputs/inj_eval --control inj_S2b_d15p5_seed0 \
    --probe outputs/probe --out figures/injection_bias
```

**MAD and siMAD.** From the prediction caches:

```
python ranking_metrics.py --runs <run> ... --names <name> ... --sets test ood ood2 --out outputs/metrics
python analysis/simad_validation/validate_simad.py --out outputs/simad_validation
python analysis/simad_validation/simad_table.py outputs/metrics/metrics.csv
```

**Dataset ID as input.**

```
python evaluate_s3b_s1v2.py --predict <ID model runs> --kind s3b                 # predictions under every ID
python evaluate_s3b_s1v2.py --analyse --s3b_native <run> --s3b_p <P1> <P2> <P3> --s0 <native seed 0> --s0b <native seed 1> --probe outputs/probe --out outputs/id_model
python analysis/injection/id_prompt_shifts.py <cache dir> ... --out outputs/id_prompt
python analysis/injection/id_prompt_crops.py --run <ID model run> --pick heg:<vol>:<slice> --out outputs/id_prompt/crops.npz
python analysis/injection/fig_id_prompt.py --shifts outputs/id_prompt/shifts.csv --crops outputs/id_prompt/crops.npz --cache <prediction cache>
```

`analysis/simad_validation/validate_simad.py` lists the paper's run folders (with timestamps) in `RUNS_A` /
`RUNS_B`: replace them with yours. The siMAD table and its validation also compare TCCT, nnU-Net and SD-LayerNet;
those networks are not part of this repository, and the scripts leave out a network whose runs are missing.

Each script's docstring describes its inputs and outputs in detail.

## License

MIT, see `LICENSE`.
