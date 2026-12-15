"""Shared boundary frame for multi-dataset supervised training (SD-RetinaNet style).

Every boundary that at least two training datasets annotate gets one slot in GLOBAL (top -> bottom).
A dataset fills the slots it annotates; the others are masked out of the loss (sentinel < 0).
A line that only one dataset annotates (DOCTR IS_OS, HCMS ELM) says nothing about annotation-bias
differences and is dropped (None in `lines`).

Slot identity was decided from the measured landmarks, not from the dataset's own naming
(all_surfaces_conventions_indexcorrected_healthy.json, healthy volumes):
  * OS_RPE (OS tips / interdigitation, in the dark gap above the RPE; RPE peak 2.6-4 px below):
      DOCTR IB_OPR 35 um, HCMS OS/RPE 41 um, HEG OS/RPE 39 um above BM.
  * IB_RPE (on the rise into the RPE): OCT5k IB_RPE 30 um, A2A inner RPEDC 29 um,
      OCTA500 IB_RPE 22 um above BM (OCTA500 assigned by name; its landmark pattern is ambiguous).
  * OCT5k's "OPL" line is INL/OPL: relative depth 0.49 and 165 um above BM, vs INL/OPL 0.46-0.48 /
      170-176 um and OPL/ONL 0.55-0.58 / 137-148 um in DOCTR, HCMS, HEG.
"""

GLOBAL = ["ILM", "RNFL_GCL", "IPL_INL", "INL_OPL", "OPL_ONL", "EZ", "OS_RPE", "IB_RPE", "BM"]

# dataset key -> folder (under the data root), boundaries file, device, axial um/px override
# (None = read from the image header), and the global slot of every stored line (None = dropped).
DATASETS = {
    "octa500_6mm": dict(folder="OCTA500_sitk/6mm", bfile="boundaries.npy", device="RTVueXR", axial_um=None,
                        lines=["ILM", "IPL_INL", "OPL_ONL", "EZ", "IB_RPE", "BM"]),
    "octa500_3mm": dict(folder="OCTA500_sitk/3mm", bfile="boundaries.npy", device="RTVueXR", axial_um=None,
                        lines=["ILM", "IPL_INL", "OPL_ONL", "EZ", "IB_RPE", "BM"]),
    # DOCTR-RELEASEv4, Spectralis part: <subject>/<eye>/SD-OCT (masks and lines agree exactly; report 1e)
    "doctr_spectralis": dict(folder="DOCTR-RELEASEv4", bfile="boundaries.npy",
                             device="Spectralis", axial_um=None,
                             lines=["ILM", "RNFL_GCL", "IPL_INL", "INL_OPL", "OPL_ONL", "EZ", None, "OS_RPE", "BM"]),
    "a2a": dict(folder="A2AFarsiu_sitk", bfile="boundaries.npy", device="Bioptigen", axial_um=None,
                lines=["ILM", "IB_RPE", "BM"]),
    "hcms": dict(folder="HCMSraw_sitk", bfile="boundaries.npy", device="Spectralis", axial_um=None,
                 lines=["ILM", "RNFL_GCL", "IPL_INL", "INL_OPL", "OPL_ONL", None, "EZ", "OS_RPE", "BM"]),
    # HEG lateral spacing: the paper gives "10 to 12 um" (varies per volume, not stored); the converter
    # hard-coded 10. The midpoint 11 um is used; the header stays untouched.
    "heg": dict(folder="HEGTian_sitk", bfile="boundaries.npy", device="Spectralis", axial_um=None, lateral_um=11.0,
                lines=["ILM", "RNFL_GCL", "IPL_INL", "INL_OPL", "OPL_ONL", "EZ", "OS_RPE", "BM"]),
    # OCT5k grader 1 is the label set; the header spacing of the rebuilt images is not trusted (measured: 3.87)
    "oct5k": dict(folder="OCT5k_sitk", bfile="boundaries_r1.npy", device="Spectralis", axial_um=3.87,
                  lines=["ILM", "INL_OPL", "EZ", "IB_RPE", "BM"]),
    # EVALUATION ONLY (never in train_datasets): AROI original GIMP line drawings ("slojevi kompletno",
    # convert_aroi_complete_to_sitk.py), Zeiss Cirrus, nAMD. Slots as in the bias measurement (conventions_all
    # AROI_L: ILM, IPL/INL, inner RPE line, BM). The converter extends a curve that stops before the
    # image border with a constant value (np.interp clamping): trim_flat_ends marks those runs unannotated.
    "aroi_lines": dict(folder="aroi_complete_sitk", bfile="boundaries.npy", device="Cirrus", axial_um=None,
                       lines=["ILM", "IPL_INL", "IB_RPE", "BM"], eval_only=True, trim_flat_ends=True),
    # EVALUATION ONLY: Chiu 2015 (Duke DME; Chiu et al., BOE 6(4) 1172), Spectralis, DME with fluid
    # (fluids_<r>.nii.gz: columns with fluid are reported separately). 10 subjects, 11 graded B-scans
    # each, two graders (boundaries_1 / _2; never averaged). Layers named in the paper: NFL, GCL-IPL,
    # INL, OPL, ONL-ISM, ISE, OS-RPE, so the 8 lines are ILM, NFL/GCL, IPL/INL, INL/OPL, OPL/ONL,
    # ISM/ISE, ISE/OS, BM (ignore value -200).
    "chiu2015": dict(folder="Chiu2015_sitk", bfile="boundaries_1.npy", device="Spectralis", axial_um=None,
                     lines=["ILM", "RNFL_GCL", "IPL_INL", "INL_OPL", "OPL_ONL", "EZ", "OS_RPE", "BM"], eval_only=True,
                     fluid_file="fluids_1.nii.gz"),
    "chiu2015_r2": dict(folder="Chiu2015_sitk", bfile="boundaries_2.npy", device="Spectralis", axial_um=None,
                        lines=["ILM", "RNFL_GCL", "IPL_INL", "INL_OPL", "OPL_ONL", "EZ", "OS_RPE", "BM"], eval_only=True,
                        fluid_file="fluids_2.nii.gz"),
    # ---- EVALUATION ONLY, set "ood2" (data/eval_ood_v2.json) ----
    # DOCTR SELFF-OCT (home OCT; not used in the paper), preproc_v2 = the release's annotation basis (README), same eyes and protocol as
    # doctr_spectralis; only the eyes of the injection test split (the others were trained on via Spectralis).
    "doctr_selff": dict(folder="DOCTR-RELEASEv4", bfile="boundaries.npy", device="SELFF-OCT", axial_um=None,
                        lines=["ILM", "RNFL_GCL", "IPL_INL", "INL_OPL", "OPL_ONL", "EZ", None, "OS_RPE", "BM"],
                        eval_only=True),
    # HEG test images with two annotation sets on identical B-scans: HEG's own lines (round(mean of the two
    # observers), = "heg") and OCTAVE's region labels for the same images (OCTAVE_Tian_sitk/<s>/boundaries.npy,
    # mirrored back to HEG orientation; copied beside HEG's images as boundaries_octave.npy, voxels checked equal).
    "heg_obs": dict(folder="HEGTian_sitk", bfile="boundaries.npy", device="Spectralis", axial_um=None, lateral_um=11.0,
                    lines=["ILM", "RNFL_GCL", "IPL_INL", "INL_OPL", "OPL_ONL", "EZ", "OS_RPE", "BM"], eval_only=True),
    "heg_octave": dict(folder="HEGTian_sitk", bfile="boundaries_octave.npy", device="Spectralis", axial_um=None,
                       lateral_um=11.0, lines=["ILM", None, "BM"], eval_only=True),       # RPE top: definition differs
    # OCT5k graders 1-3 on identical B-scans of the injection test volumes (grader 1 = the training label set)
    "oct5k_g1": dict(folder="OCT5k_sitk", bfile="boundaries_r1.npy", device="Spectralis", axial_um=3.87,
                     lines=["ILM", "INL_OPL", "EZ", "IB_RPE", "BM"], eval_only=True),
    "oct5k_g2": dict(folder="OCT5k_sitk", bfile="boundaries_r2.npy", device="Spectralis", axial_um=3.87,
                     lines=["ILM", "INL_OPL", "EZ", "IB_RPE", "BM"], eval_only=True),
    "oct5k_g3": dict(folder="OCT5k_sitk", bfile="boundaries_r3.npy", device="Spectralis", axial_um=3.87,
                     lines=["ILM", "INL_OPL", "EZ", "IB_RPE", "BM"], eval_only=True),
    # OCTAVE (Kermany et al., IOVS 2025), Spectralis, 3D Slicer region labels: ILM, RPE top, BM (RPE top left out)
    "octave": dict(folder="OCTAVE_sitk", bfile="boundaries.npy", device="Spectralis", axial_um=None,
                   lines=["ILM", None, "BM"], eval_only=True),
    # Isfahan DME (Montazerin et al., Sci Rep 2021), Spectralis, manual (freehand) and semi-automatic (live-wire)
    # on identical B-scans; MATLAB coordinates, index base unknown. Lines: ILM, NFL-GCL, GCL-IPL, IPL-INL,
    # INL-OPL, OPL-ONL, ONL-ISOS, ISOS-RPE, MB-Choroid. GCL-IPL has no slot; ONL-ISOS (manual: in the gap
    # between ELM and EZ, semi-auto: on the EZ rise) and ISOS-RPE are left out pending slot review.
    "isfahan_manual": dict(folder="IsfahanDME_sitk", bfile="boundaries_manual.npy", device="Spectralis", axial_um=None,
                           lines=["ILM", "RNFL_GCL", None, "IPL_INL", "INL_OPL", "OPL_ONL", None, None, "BM"],
                           eval_only=True),
    "isfahan_semiauto": dict(folder="IsfahanDME_sitk", bfile="boundaries_semiauto.npy", device="Spectralis",
                             axial_um=None,
                             lines=["ILM", "RNFL_GCL", None, "IPL_INL", "INL_OPL", "OPL_ONL", None, None, "BM"],
                             eval_only=True),
    # ---- EVALUATION ONLY, set "goals" (data/eval_goals_v1.json; not used in the paper) ----
    # GOALS (MICCAI 2022 challenge), circumpapillary B-scans, 1100 x 800 PNGs, glaucoma; device and pixel spacing
    # unknown (headers are dummies). No estimated spacing, inference on the NATIVE pixel grid: the
    # overrides equal the training grid (configs target_spacing_um), so ResampleToSpacing is a no-op. All um values
    # of this set are px x 3.87 and not physical: report GOALS in px. Lines: ILM, RNFL/GCL, bottom of the GCIPL mask
    # (not IPL-INL by definition: left out), top of the choroid mask (= BM), choroid/sclera (no slot).
    # Labels as released (lateral shift of ~1 column vs the image, measured; not corrected here).
    "goals": dict(folder="GOALS_sitk", bfile="boundaries.npy", device="unknown (circumpapillary)", axial_um=3.87,
                  lateral_um=11.0, lines=["ILM", "RNFL_GCL", None, "BM", None], eval_only=True),
}
EVAL_ONLY = [d for d, v in DATASETS.items() if v.get("eval_only")]
DROPPED_REASON = {("doctr_spectralis", 6): "IS_OS: only DOCTR annotates it",
                  ("hcms", 5): "ELM: only HCMS annotates it"}


# ---------------------------------------------------------------------------------------------
# Frame "iowa": the frame of the paper. Frame "v1" above (GLOBAL / DATASETS["lines"]) is an earlier frame,
# kept because the stored-line order of each boundaries file is defined there.
#
# Slots are named after the Iowa Reference Algorithms (OCTExplorer) surfaces. Identifiers use "_"
# because slot names end up in log keys; IOWA_DISPLAY gives the Iowa spelling. Iowa surfaces no
# dataset here annotates (GCL-IPL) have no slot. A stored line that cannot be assigned to an Iowa
# surface is left out of training (None), with the reason in IOWA_DROPPED.
#
# Assignment from a review of the slot identities (landmark positions on healthy volumes, parafoveal columns,
# index-corrected):
#   * BMEIS: every dataset's "EZ" line sits on the rise into the EZ band, where DOCTR (Iowa-based)
#     puts BMEIS (58-66 um above BM). HCMS, HEG and OCT5k NAME it IS/OS, but DOCTR's IS/OSJ sits
#     11.6 um deeper, at the EZ peak. Assigned by position, not by the dataset's name.
#   * IS_OSJ: DOCTR only -> training-only slot (no cross-dataset information).
#   Second review on native-pixel close-ups, checked
#   with the distance of each line below the same dataset's BMEIS line (slot_identity.json; a shift
#   of all lines of a dataset, e.g. the OCTA500 6mm bias, cancels):
#   * IB_OPR: DOCTR IB_OPR (23.2 um below BMEIS), HCMS OS/RPE (23.1), HEG OS/RPE (27.1). By name,
#     HCMS / HEG OS/RPE are IS/OSJ or IB_OPR; the distance decides for IB_OPR (DOCTR's IS/OSJ is
#     11.6 um below BMEIS).
#   * OB_OPR_IB_RPE: the OB_OPR / IB_RPE lumping of the Iowa Reference Algorithms 3.8.
#     OCTA500 6mm / 3mm IB_RPE (40.6 um below BMEIS; OB_OPR or IB_RPE) and OCT5k IB_RPE
#     (33.7 um; defined in Arikan et al. 2025 as "Inner boundary of RPE ... segmented along the top
#     band of the Outer Boundary of RPE layer"; kept, by that definition; noisy,
#     and in the data 6.9 um above OCTA500's line).
#   * OB_RPE: the outermost line of every dataset (stored as BM / outer RPEDC).
IOWA_GLOBAL = ["ILM", "RNFL_GCL", "IPL_INL", "INL_OPL", "OPL_HFL", "BMEIS", "IS_OSJ", "IB_OPR", "OB_OPR_IB_RPE",
               "OB_RPE"]
IOWA_DISPLAY = {"ILM": "ILM", "RNFL_GCL": "RNFL-GCL", "IPL_INL": "IPL-INL", "INL_OPL": "INL-OPL",
                "OPL_HFL": "OPL-HFL", "BMEIS": "BMEIS", "IS_OSJ": "IS/OSJ", "IB_OPR": "IB_OPR",
                "OB_OPR_IB_RPE": "OB_OPR/IB_RPE (Iowa 3.8)", "OB_RPE": "OB_RPE"}
IOWA_LINES = {   # per STORED line (same order as frame v1 / boundaries file)
    "octa500_6mm": ["ILM", "IPL_INL", "OPL_HFL", "BMEIS", "OB_OPR_IB_RPE", "OB_RPE"],
    "octa500_3mm": ["ILM", "IPL_INL", "OPL_HFL", "BMEIS", "OB_OPR_IB_RPE", "OB_RPE"],
    "doctr_spectralis": ["ILM", "RNFL_GCL", "IPL_INL", "INL_OPL", "OPL_HFL", "BMEIS", "IS_OSJ", "IB_OPR", "OB_RPE"],
    "a2a": ["ILM", None, "OB_RPE"],
    "hcms": ["ILM", "RNFL_GCL", "IPL_INL", "INL_OPL", "OPL_HFL", None, "BMEIS", "IB_OPR", "OB_RPE"],
    "heg": ["ILM", "RNFL_GCL", "IPL_INL", "INL_OPL", "OPL_HFL", "BMEIS", "IB_OPR", "OB_RPE"],
    "oct5k": ["ILM", "INL_OPL", "BMEIS", "OB_OPR_IB_RPE", "OB_RPE"],
    "aroi_lines": ["ILM", "IPL_INL", None, "OB_RPE"],
    # Chiu: positions agree with DOCTR down to BMEIS (consecutive distances 37 / 66 / 31 / 31 / 83 um vs
    # DOCTR 35 / 66 / 31 / 27 / 77); ISM/ISE = Iowa BMEIS by definition and position. ISE/OS (IS/OSJ by
    # name) sits 31 um below BMEIS and 27 um above BM, on the top of the lower bright band; on close-ups it looks
    # like IB_OPR, so it is assigned to IB_OPR.
    "chiu2015": ["ILM", "RNFL_GCL", "IPL_INL", "INL_OPL", "OPL_HFL", "BMEIS", "IB_OPR", "OB_RPE"],
    "chiu2015_r2": ["ILM", "RNFL_GCL", "IPL_INL", "INL_OPL", "OPL_HFL", "BMEIS", "IB_OPR", "OB_RPE"],
    # set "ood2"; assignments follow the datasets they mirror
    "doctr_selff": ["ILM", "RNFL_GCL", "IPL_INL", "INL_OPL", "OPL_HFL", "BMEIS", "IS_OSJ", "IB_OPR", "OB_RPE"],
    "heg_obs": ["ILM", "RNFL_GCL", "IPL_INL", "INL_OPL", "OPL_HFL", "BMEIS", "IB_OPR", "OB_RPE"],
    "heg_octave": ["ILM", None, "OB_RPE"],
    "oct5k_g1": ["ILM", "INL_OPL", "BMEIS", "OB_OPR_IB_RPE", "OB_RPE"],
    "oct5k_g2": ["ILM", "INL_OPL", "BMEIS", "OB_OPR_IB_RPE", "OB_RPE"],
    "oct5k_g3": ["ILM", "INL_OPL", "BMEIS", "OB_OPR_IB_RPE", "OB_RPE"],
    "octave": ["ILM", None, "OB_RPE"],
    "isfahan_manual": ["ILM", "RNFL_GCL", None, "IPL_INL", "INL_OPL", "OPL_HFL", None, None, "OB_RPE"],
    "isfahan_semiauto": ["ILM", "RNFL_GCL", None, "IPL_INL", "INL_OPL", "OPL_HFL", None, None, "OB_RPE"],
    "goals": ["ILM", "RNFL_GCL", None, "OB_RPE", None],
}
IOWA_DROPPED = {
    ("a2a", 1): "inner RPEDC: left out (no Iowa surface; landmarks match DOCTR IB_OPR / HEG OS/RPE)",
    ("hcms", 5): "ELM: no Iowa surface, and no other dataset annotates it (checked on all screened sets)",
    ("aroi_lines", 2): "inner RPE line: identity not reviewed, left out",
}
IOWA_TRAINING_ONLY = ["IS_OSJ"]               # trained, never in a cross-dataset analysis, not in check()
IOWA_NO_CROSS_EVAL = ["IS_OSJ"]               # excluded from every cross-dataset analysis
# Evaluated across datasets, but reported separately from the main slots: RPE-complex slots whose members were
# assigned by review (their identity across datasets is less certain).
IOWA_SECONDARY = ["IB_OPR", "OB_OPR_IB_RPE"]
IOWA_MAIN = [g for g in IOWA_GLOBAL if g not in IOWA_NO_CROSS_EVAL + IOWA_SECONDARY]

FRAMES = {
    "v1": dict(slots=GLOBAL, lines={d: v["lines"] for d, v in DATASETS.items()}, training_only=[],
               no_cross_eval=[], secondary=[]),
    "iowa": dict(slots=IOWA_GLOBAL, lines=IOWA_LINES, training_only=IOWA_TRAINING_ONLY,
                 no_cross_eval=IOWA_NO_CROSS_EVAL, secondary=IOWA_SECONDARY),
}


def slots(frame_name="v1"):
    """Global slot names (top -> bottom) of a frame."""
    return FRAMES[frame_name]["slots"]


def slot_index(dataset, frame_name="v1"):
    """List over stored lines: global slot index or None."""
    f = FRAMES[frame_name]
    return [None if n is None else f["slots"].index(n) for n in f["lines"][dataset]]


def coverage(datasets, frame_name="v1"):
    """Global slot -> datasets (of `datasets`) that annotate it."""
    f = FRAMES[frame_name]
    return {g: [d for d in datasets if g in f["lines"][d]] for g in f["slots"]}


def check(datasets, frame_name="v1", slots_kept=None, single_source_ok=()):
    """Every slot must be annotated by >= 2 of the training datasets (else it informs nothing).
    Training-only slots of the frame are exempt, and so are slots outside `slots_kept` (the loss_slots
    of a run: masked out of the loss, so they are not trained at all). `single_source_ok`: slots allowed to have ONE source; the >= 2 rule then becomes an
    evaluation rule (such a slot is not reported as pooled transfer). Zero sources still fail."""
    cov = coverage(datasets, frame_name)
    for g in single_source_ok:
        if g in cov and len(cov[g]) == 1:
            print(f"[frame] {g}: single training source {cov[g]} (allowed; evaluation reports it separately)")
    bad = {g: v for g, v in cov.items() if len(v) < (1 if g in single_source_ok else 2)
           and g not in FRAMES[frame_name]["training_only"] and (slots_kept is None or g in slots_kept)}
    if bad:
        raise ValueError(f"slots annotated by fewer than 2 training datasets: {bad}")
    return cov
