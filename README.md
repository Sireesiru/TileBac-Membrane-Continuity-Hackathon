# TileBac Membrane Continuity Hackathon

## Objective

This project extends TileBac segmentation analysis toward automated quantification of bacterial cell-envelope integrity in ultralow-dose cryo-EM images.

The immediate goal is to determine whether predicted inner membrane (IM) and outer membrane (OM) structures are recovered continuously and to investigate whether observed prediction discontinuities represent:

1. candidate biological membrane breaks,
2. model prediction failures,
3. uncertain or low-contrast regions, or
4. tiling/truncation artifacts.

## Preliminary continuity analysis

The current analysis uses the **test set only**.

For each ground-truth IM or OM instance:

1. Same-class predictions with confidence >= 0.5 are considered.
2. The prediction with the highest boundary IoU is selected.
3. The matched prediction is separated into 8-connected components.
4. Components associated with the GT membrane are retained.
5. Detached prediction islands unrelated to the GT membrane are ignored.

### Definition

A membrane prediction is:

- **Continuous:** exactly one GT-associated prediction component.
- **Discontinuous:** more than one GT-associated prediction component.
- **Missing/unmatched:** no corresponding membrane prediction; counted as discontinuous.

A continuous but spatially displaced prediction remains continuous. Localization accuracy is evaluated separately.

### Prediction Continuity Rate

Prediction Continuity Rate (%) =

    Number of GT membranes recovered as one connected component
    ----------------------------------------------------------- x 100
                    Total number of GT membranes

Each model/resolution evaluation contains:

- 57 GT inner membranes
- 57 GT outer membranes

## Preliminary results

| Model | Resolution | IM continuous | OM continuous |
|---|---:|---:|---:|
| YOLOv11 | 640 | 96.49% | 64.91% |
| YOLOv11 | 1024 | 91.23% | 70.18% |
| YOLO26 | 640 | 92.98% | 50.88% |
| YOLO26 | 1024 | 96.49% | 80.70% |
| U-Net | 640 | 96.49% | 96.49% |
| U-Net | 1024 | 96.49% | 96.49% |
| Detectron2 | 640 | 92.98% | 94.74% |
| Detectron2 | 1024 | 87.72% | 85.96% |
| SAM3 | 640 | 92.98% | 92.98% |
| SAM3 | 1024 | 96.49% | 98.25% |

## Preliminary interpretation

Inner-membrane predictions are generally highly continuous across architectures.

A stronger architecture-dependent effect is observed for the outer membrane. YOLO models produce substantially more fragmented OM predictions, particularly at 640-pixel resolution. For example, YOLO26 OM continuity increases from 50.88% at 640 pixels to 80.70% at 1024 pixels.

U-Net produces 96.49% continuity for both membrane classes at both resolutions, while SAM3 reaches 98.25% OM continuity at 1024 pixels.

These results demonstrate that membrane topology and continuity reveal prediction behavior that conventional region-overlap metrics alone may not capture.

## Important limitation

**Prediction discontinuity is NOT equivalent to a confirmed biological membrane break.**

A discontinuity may result from:

- genuine biological membrane disruption,
- model failure to predict visible membrane pixels,
- low image contrast or noise,
- image truncation,
- tiling artifacts.

The current analysis therefore measures **prediction continuity**, not biological membrane-break frequency.

## Gap-length analysis

`11_boundary_continuity.py` contains an initial minimum-spanning-tree (MST) procedure for estimating distances between disconnected prediction components.

**The MST-derived gap counts and gap lengths are experimental and should NOT be treated as validated biological results.**

Visual inspection showed that an MST does not preserve the ordered/cyclic topology of a membrane and can omit biologically relevant missing arcs.

Truncated cells introduce an additional complication because closed GT masks may contain artificial boundaries along tile edges.

## Hackathon challenge

The next goal is to develop a robust method that classifies each detected prediction discontinuity as:

- candidate biological break,
- model miss,
- uncertain/low-contrast region,
- tile-edge or truncation artifact.

The analysis can use:

- original cryo-EM image information,
- GT membrane annotation,
- model prediction,
- local membrane contrast/image quality,
- position relative to tile boundaries.

After validation, the pipeline can quantify:

- break count,
- missing membrane length,
- break position,
- polar versus lateral distribution,
- IM/OM break co-localization,
- localized envelope abnormalities.

## Repository contents

### `code/`

- `11_boundary_continuity.py` — preliminary continuity analysis
- `12_continuity_figure.py` — continuity visualization
- `13_continuity_gallery.py` — visual audit/gallery generation

### `results/`

- `11_boundary_continuity.csv` — model-level continuity results
- `11_boundary_continuity_per_instance.csv` — per-instance audit results
- `12_YOLOv11_continuity_example.png` — representative continuity visualization

## Related TileBac repository

The main TileBac dataset and unified segmentation evaluation are maintained separately:

https://github.com/Sireesiru/TileBac-ultralow-dose-montage-tiles
