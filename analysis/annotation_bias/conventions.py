"""Shared helpers of the annotation-bias measurement: data root, volume loader, per-B-scan z-score.

The data root holds the converted datasets (<root>/<DATASET>_sitk/..., each volume a folder with
data.nii.gz and boundaries.npy); set it with the environment variable OCT_DATA_ROOT.
"""
import os

import numpy as np

TMP = os.path.expanduser(os.environ.get("OCT_DATA_ROOT", "~/data/oct"))


def zscore(img):
    return (img - img.mean()) / (img.std() + 1e-6)


def load_volume(d, bfile="boundaries.npy", axial_um=None):
    import SimpleITK as sitk
    im = sitk.ReadImage(os.path.join(d, "data.nii.gz"))
    vol = sitk.GetArrayFromImage(im).astype(np.float32)         # (nb, H, W)
    sp = im.GetSpacing()[1]
    sp_um = axial_um if axial_um is not None else (sp * 1000 if sp < 0.1 else sp)
    B = np.load(os.path.join(d, bfile)).astype(np.float32)
    if B.shape[1:] != (vol.shape[0], vol.shape[2]):
        raise ValueError(f"{d}: boundaries {B.shape} vs volume {vol.shape}")
    return vol, B, sp_um
