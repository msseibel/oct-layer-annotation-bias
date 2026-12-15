# Vendored modules

Copied from the authors' earlier SDNet code base (`src/transforms/`, md5 below).

| file | md5 at copy time | changes here |
|---|---|---|
| readers.py | e3743ba61d300931341d398f6c4f3d99 | `from src.transforms import h5_mirror` -> `from . import h5_mirror` |
| augmentations.py | d9ee7abfb0e4dd8392ac49971ad2c542 | `ResizeWithCoordinatesd` records `scale_h`, `scale_w` (and the x offset of its 1024->512 crop), multiplied onto an existing factor from `data.ResampleToSpacing`; `RandFlattenRetinad` fits only on the slots a sample annotates and leaves unannotated entries untouched (the original required every row valid, so in the shared frame it never fired, and it averaged -100 rows into the fit) |
| h5_mirror.py | 065ce413f07f3391c5a104b639cf271b | none |

Every change is marked `AnnotationConvention patch` in the code (AnnotationConvention = this project's working name).
