"""Annotation style as a prompt: label shifts drawn independently of the image, optionally given to the network.

A style is a shift of the edge-reference labels, in physical units:
    axial_um[k]  one value per main slot k (frame "iowa", IOWA_MAIN: the 7 edge-harmonised
                 interfaces), bias sign b = edge - line: > 0 moves the line UP (shallower);
    lateral_um   one value for the B-scan; new(x) = line(x - s), s = lateral_um / lateral spacing
                 (> 0 moves the line to the right in the stored image).
The edge reference itself is the zero style. LabelFrame applies a style in the source pixels of each
volume (its own header spacing), before resampling, on top of the arm's label operations.

Sampling (training and validation): a new style for every B-scan draw, independently of the image's
dataset. With probability p_anchor one of the anchor styles (edge reference and the
measured styles of the training datasets, data/style_anchors.json); otherwise
    axial_um[k] = c + d_k,  c ~ U(-common_um, common_um),  d_k ~ U(-slot_um, slot_um) independently,
    lateral_um ~ U(-lateral_um, lateral_um).

Prompt vector given to the network (cond_mode "style"): (axial_um[0..6], lateral_um) / scale_um. A
horizontal flip of the sample reverses the lateral shift, so its sign is flipped with the image.
"""
import json
import os

import numpy as np

from . import frame

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MAIN_SLOTS = list(frame.IOWA_MAIN)          # ILM, RNFL_GCL, IPL_INL, INL_OPL, OPL_HFL, BMEIS, OB_RPE
PROMPT_DIM = len(MAIN_SLOTS) + 1


def load_anchors(path="data/style_anchors.json"):
    p = path if os.path.isabs(path) else os.path.join(REPO, path)
    with open(p) as f:
        return json.load(f)


class StyleSampler:
    """Draws one style per call with a `random.Random`-like rng (python `random` module or instance)."""

    def __init__(self, common_um=15.0, slot_um=5.0, lateral_um=11.0, p_anchor=0.25, anchors=None,
                 anchor_names=None, values=None):
        """values (random-shift control): a list of shifts in um. If given, every call draws ONE value uniformly
        from it and applies it to all main slots, no per-slot offset, no lateral shift, no anchors: the
        injected dataset shifts, but drawn per B-scan access instead of tied to the dataset."""
        self.values = None if values is None else [float(v) for v in values]
        self.common_um, self.slot_um, self.lateral_um = float(common_um), float(slot_um), float(lateral_um)
        self.p_anchor = float(p_anchor)
        self.anchors = []
        if anchors is not None:
            names = anchor_names or list(anchors["training_anchors"])
            for n in names:
                a = anchors["styles"][n]
                self.anchors.append((n, np.asarray([a["axial_um"][s] for s in MAIN_SLOTS], np.float32),
                                     float(a["lateral_um"])))

    def __call__(self, rng):
        if self.values is not None:
            c = self.values[rng.randrange(len(self.values))]
            return dict(axial_um=np.full(len(MAIN_SLOTS), c, np.float32), lateral_um=0.0, anchor="")
        if self.anchors and rng.random() < self.p_anchor:
            name, ax, lat = self.anchors[rng.randrange(len(self.anchors))]
            return dict(axial_um=ax.copy(), lateral_um=lat, anchor=name)
        c = rng.uniform(-self.common_um, self.common_um)
        ax = np.asarray([c + rng.uniform(-self.slot_um, self.slot_um) for _ in MAIN_SLOTS], np.float32)
        return dict(axial_um=ax, lateral_um=float(rng.uniform(-self.lateral_um, self.lateral_um)), anchor="")


def zero_style():
    return dict(axial_um=np.zeros(len(MAIN_SLOTS), np.float32), lateral_um=0.0, anchor="edge")


def style_to_slots(style, frame_name="iowa"):
    """(G,) axial um per global slot of the frame (0 for slots outside the style), lateral um."""
    slots = frame.slots(frame_name)
    ax = np.zeros(len(slots), np.float32)
    for k, s in enumerate(MAIN_SLOTS):
        ax[slots.index(s)] = style["axial_um"][k]
    return ax, float(style["lateral_um"])


def prompt_vector(style, flipped=False, scale_um=15.0):
    v = np.zeros(PROMPT_DIM, np.float32)
    v[:-1] = np.asarray(style["axial_um"], np.float32) / scale_um
    v[-1] = (-1.0 if flipped else 1.0) * float(style["lateral_um"]) / scale_um
    return v
