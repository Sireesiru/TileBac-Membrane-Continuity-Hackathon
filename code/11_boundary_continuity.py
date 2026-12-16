"""
11_boundary_continuity.py

TileBac membrane-continuity analysis.

Scientific question
-------------------
For every GT IM/OM instance in the COCO test set, did the model recover
that membrane as a continuous prediction?

A "gap" means an actual interruption between disconnected prediction
components that correspond to the GT membrane.

Important:
    - GT-to-prediction distance does NOT define a gap.
    - No 5/10/20/30-nm tolerance is used to define continuity.
    - A continuous but displaced prediction remains continuous.
    - Detached prediction islands that do not correspond to the GT
      membrane are ignored for continuity.
    - A GT membrane with no matched prediction is treated as one
      completely missing membrane segment.

Evaluation alignment
--------------------
Uses:
    - COCO test-set GT only
    - raw *_test.json predictions only
    - excludes validation predictions
    - excludes *_FILLED predictions
    - prediction score >= 0.5
    - same-class matching
    - highest boundary-IoU match
    - same 5-pixel boundary-band representation used in the earlier
      boundary analysis

The 5-pixel band is used ONLY to decide whether a disconnected
prediction component corresponds to the GT membrane. It does NOT define
gap length or continuity tolerance.

Outputs
-------
outputs/11_boundary_continuity.csv
    Main model/resolution/class comparison.

outputs/11_boundary_continuity_per_instance.csv
    Per-GT-instance audit table.
"""

# ============================================================
# IMPORTS
# ============================================================

import sys
from pathlib import Path

# Allow diagnostic scripts to import unified_evaluation/config.py
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

from config import (
    WORK_DIR,
    OUTPUT_DIR,
    PREDICTION_DIR,
)

import json
import cv2
import numpy as np
import pandas as pd

from pycocotools.coco import COCO
from pycocotools import mask as mask_utils


# ============================================================
# CONFIGURATION
# ============================================================

MODELS = [
    "YOLOv11",
    "YOLO26",
    "U-Net",
    "Detectron2",
    "SAM3",
]

RESOLUTIONS = [
    "640",
    "1024",
]

CLASSES = {
    1: "IM",
    2: "OM",
}

SCORE_THRESHOLD = 0.5

# Same boundary-band width used in the earlier bIoU analysis.
#
# IMPORTANT:
# This is used only to determine whether a disconnected prediction
# component corresponds to the GT membrane.
#
# It is NOT a gap tolerance.
BOUNDARY_BAND_WIDTH = 5

# Same physical calibration used in previous TileBac analyses.
NM_PER_PX = {
    "640": 2.128 * 2048 / 640,
    "1024": 2.128 * 2048 / 1024,
}


# ============================================================
# BASIC MASK / BOUNDARY FUNCTIONS
# ============================================================

def kernel(radius):
    """Create elliptical morphology kernel."""

    return cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * radius + 1, 2 * radius + 1),
    )


def boundary_band(mask, width=BOUNDARY_BAND_WIDTH):
    """
    Create the same boundary-band representation used for bIoU.
    """

    radius = max(
        1,
        width // 2,
    )

    u = mask.astype(
        np.uint8
    )

    k = kernel(
        radius
    )

    dilated = cv2.dilate(
        u,
        k,
    ).astype(bool)

    eroded = cv2.erode(
        u,
        k,
    ).astype(bool)

    return (
        dilated
        & (~eroded)
    )


def boundary_iou(a, b):
    """IoU between two boundary bands."""

    union = (
        a | b
    ).sum()

    if union == 0:
        return 0.0

    return float(
        (a & b).sum()
        / union
    )


def decode_prediction_mask(
    segmentation,
    height,
    width,
):
    """
    Decode COCO-format prediction segmentation into a binary mask.
    """

    if isinstance(
        segmentation,
        list,
    ):

        rles = mask_utils.frPyObjects(
            segmentation,
            height,
            width,
        )

        rle = mask_utils.merge(
            rles
        )

    else:

        rle = segmentation

    mask = mask_utils.decode(
        rle
    )

    if mask.ndim == 3:

        mask = np.any(
            mask,
            axis=2,
        )

    return mask.astype(
        bool
    )


# ============================================================
# GT PERIMETER
# ============================================================

def longest_contour(mask):
    """
    Return longest external contour of a binary mask.
    """

    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )

    if not contours:
        return None

    return max(
        contours,
        key=lambda c:
            cv2.arcLength(
                c,
                True,
            ),
    )


def gt_perimeter_nm(
    mask,
    nm_per_px,
):
    """
    Physical GT perimeter in nm.
    """

    contour = longest_contour(
        mask
    )

    if contour is None:
        return np.nan

    perimeter_px = cv2.arcLength(
        contour,
        True,
    )

    return float(
        perimeter_px
        * nm_per_px
    )


# ============================================================
# PREDICTION COMPONENTS
# ============================================================

def prediction_components(pred_mask):
    """
    Return 8-connected foreground components of the matched prediction.

    Components are sorted largest -> smallest.

    These are raw prediction components. Some may be unrelated
    false-positive islands and therefore may not represent membrane
    breaks.
    """

    n_labels, labels = cv2.connectedComponents(
        pred_mask.astype(np.uint8),
        connectivity=8,
    )

    components = []

    for label in range(
        1,
        n_labels,
    ):

        component = (
            labels == label
        )

        if component.any():

            components.append(
                component
            )

    components.sort(
        key=lambda x:
            x.sum(),
        reverse=True,
    )

    return components


# ============================================================
# DETERMINE WHICH COMPONENTS BELONG TO GT MEMBRANE
# ============================================================

def component_corresponds_to_gt(
    component,
    gt_mask,
):
    """
    Determine whether a disconnected prediction component corresponds
    to the matched GT membrane.

    We use the same 5-pixel boundary-band representation already used
    for boundary-IoU matching.

    If the prediction-component boundary band overlaps the GT boundary
    band at all, the component is considered part of the target
    membrane prediction.

    This step prevents detached false-positive islands from being
    interpreted as membrane breaks.

    IMPORTANT:
    The 5-pixel band here establishes component membership only.
    It does NOT define a gap.
    """

    gt_band = boundary_band(
        gt_mask
    )

    component_band = boundary_band(
        component
    )

    overlap_pixels = (
        component_band
        & gt_band
    ).sum()

    return (
        overlap_pixels > 0
    )


def separate_membrane_components(
    pred_mask,
    gt_mask,
):
    """
    Split prediction components into:

        relevant:
            components corresponding to the GT membrane

        ignored:
            detached components not corresponding to GT membrane
    """

    components = prediction_components(
        pred_mask
    )

    relevant = []
    ignored = []

    for component in components:

        if component_corresponds_to_gt(
            component,
            gt_mask,
        ):

            relevant.append(
                component
            )

        else:

            ignored.append(
                component
            )

    return (
        components,
        relevant,
        ignored,
    )


# ============================================================
# PHYSICAL DISTANCE BETWEEN ACTUAL PREDICTION COMPONENTS
# ============================================================

def nearest_component_gap_nm(
    component_a,
    component_b,
    nm_per_px,
):
    """
    Minimum physical empty distance between two disconnected
    prediction components.

    This measures prediction-to-prediction separation.

    GT-to-prediction distance is NOT involved.
    """

    inv_a = np.ones(
        component_a.shape,
        dtype=np.uint8,
    )

    # Component A becomes zero.
    inv_a[
        component_a
    ] = 0

    distance_map = cv2.distanceTransform(
        inv_a,
        cv2.DIST_L2,
        5,
    )

    distances = distance_map[
        component_b
    ]

    if len(distances) == 0:
        return np.nan

    gap_px = float(
        distances.min()
    )

    return float(
        gap_px
        * nm_per_px
    )


# ============================================================
# MINIMUM SET OF BREAKS BETWEEN MEMBRANE COMPONENTS
# ============================================================

def minimum_spanning_gaps(
    components,
    nm_per_px,
):
    """
    Determine the minimum physical set of breaks required to reconnect
    all disconnected GT-corresponding prediction components.

    For N disconnected membrane components, N-1 connections are
    required.

    A minimum spanning tree is used so unrelated long pairwise
    distances are not counted multiple times.
    """

    n = len(
        components
    )

    if n <= 1:
        return []

    distances = np.full(
        (n, n),
        np.inf,
        dtype=float,
    )

    # Pairwise physical distances.
    for i in range(n):

        distances[
            i,
            i,
        ] = 0.0

        for j in range(
            i + 1,
            n,
        ):

            d = nearest_component_gap_nm(
                components[i],
                components[j],
                nm_per_px,
            )

            distances[
                i,
                j,
            ] = d

            distances[
                j,
                i,
            ] = d

    # Prim-style minimum spanning tree.
    visited = {
        0
    }

    gap_lengths = []

    while len(visited) < n:

        best_distance = np.inf
        best_component = None

        for i in visited:

            for j in range(n):

                if j in visited:
                    continue

                d = distances[
                    i,
                    j,
                ]

                if d < best_distance:

                    best_distance = d
                    best_component = j

        if best_component is None:
            break

        visited.add(
            best_component
        )

        gap_lengths.append(
            float(
                best_distance
            )
        )

    return gap_lengths


# ============================================================
# CONTINUITY ANALYSIS
# ============================================================

def analyse_prediction_continuity(
    pred_mask,
    gt_mask,
    nm_per_px,
):
    """
    Determine whether the matched membrane prediction is continuous.

    Definition
    ----------

    CASE 1
    One GT-corresponding prediction component:

        continuous = True
        gaps = 0

    This remains true even if the component is displaced relative to
    the GT boundary.

    CASE 2
    Multiple GT-corresponding disconnected prediction components:

        continuous = False
        gaps = physical interruptions between those components

    CASE 3
    Extra disconnected components that do NOT correspond to GT:

        ignored for continuity

    CASE 4
    No component corresponds to the GT membrane:

        membrane prediction is effectively missing

    The caller converts CASE 4 into one complete missing GT membrane.
    """

    (
        all_components,
        membrane_components,
        ignored_components,
    ) = separate_membrane_components(
        pred_mask,
        gt_mask,
    )

    n_all = len(
        all_components
    )

    n_membrane = len(
        membrane_components
    )

    n_ignored = len(
        ignored_components
    )

    # --------------------------------------------------------
    # No prediction component corresponds to the GT membrane.
    # --------------------------------------------------------

    if n_membrane == 0:

        return {
            "has_membrane_prediction":
                False,

            "continuous":
                False,

            "n_prediction_components":
                n_all,

            "n_membrane_components":
                0,

            "n_ignored_components":
                n_ignored,

            "number_of_gaps":
                np.nan,

            "total_gap_length_nm":
                np.nan,

            "longest_gap_nm":
                np.nan,

            "mean_gap_length_nm":
                np.nan,
        }

    # --------------------------------------------------------
    # Exactly one GT-corresponding prediction component.
    #
    # This is a continuous membrane prediction.
    # --------------------------------------------------------

    if n_membrane == 1:

        return {
            "has_membrane_prediction":
                True,

            "continuous":
                True,

            "n_prediction_components":
                n_all,

            "n_membrane_components":
                1,

            "n_ignored_components":
                n_ignored,

            "number_of_gaps":
                0,

            "total_gap_length_nm":
                0.0,

            "longest_gap_nm":
                0.0,

            "mean_gap_length_nm":
                0.0,
        }

    # --------------------------------------------------------
    # Multiple disconnected GT-corresponding prediction pieces.
    #
    # These are interpreted as actual membrane interruptions.
    # --------------------------------------------------------

    gap_lengths = minimum_spanning_gaps(
        membrane_components,
        nm_per_px,
    )

    if len(gap_lengths) == 0:

        return {
            "has_membrane_prediction":
                True,

            "continuous":
                True,

            "n_prediction_components":
                n_all,

            "n_membrane_components":
                n_membrane,

            "n_ignored_components":
                n_ignored,

            "number_of_gaps":
                0,

            "total_gap_length_nm":
                0.0,

            "longest_gap_nm":
                0.0,

            "mean_gap_length_nm":
                0.0,
        }

    return {
        "has_membrane_prediction":
            True,

        "continuous":
            False,

        "n_prediction_components":
            n_all,

        "n_membrane_components":
            n_membrane,

        "n_ignored_components":
            n_ignored,

        "number_of_gaps":
            len(gap_lengths),

        "total_gap_length_nm":
            float(
                np.sum(
                    gap_lengths
                )
            ),

        "longest_gap_nm":
            float(
                np.max(
                    gap_lengths
                )
            ),

        "mean_gap_length_nm":
            float(
                np.mean(
                    gap_lengths
                )
            ),
    }


# ============================================================
# FILE HELPERS
# ============================================================

def find_ground_truth(
    resolution,
):
    """
    Locate prepared COCO TEST GT.
    """

    path = (
        WORK_DIR
        / f"gt_{resolution}.json"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"GT file not found: "
            f"{path}"
        )

    return path


def find_prediction_file(
    model,
    resolution,
):
    """
    Locate ORIGINAL raw TEST prediction JSON.

    Explicitly excludes:
        *_valid.json
        *_FILLED.json
    """

    model_variants = {
        model.lower(),

        model.lower().replace(
            "-",
            "",
        ),

        model.lower().replace(
            "-",
            "_",
        ),
    }

    candidates = []

    for path in PREDICTION_DIR.rglob(
        "*.json"
    ):

        name = (
            path.name.lower()
        )

        model_match = any(
            variant in name
            for variant
            in model_variants
        )

        resolution_match = (
            resolution in name
        )

        test_match = (
            "_test" in name
        )

        filled_match = (
            "filled" in name
        )

        valid_match = (
            "_valid" in name
        )

        if (
            model_match
            and resolution_match
            and test_match
            and not filled_match
            and not valid_match
        ):

            candidates.append(
                path
            )

    if len(candidates) == 1:

        return candidates[
            0
        ]

    if len(candidates) == 0:

        raise FileNotFoundError(
            f"No raw TEST prediction "
            f"found for "
            f"{model} {resolution}"
        )

    raise RuntimeError(
        f"Multiple raw TEST prediction "
        f"files found for "
        f"{model} {resolution}:\n"
        + "\n".join(
            str(p)
            for p in candidates
        )
    )


# ============================================================
# PREPARE PREDICTIONS
# ============================================================

def prepare_predictions(
    predictions,
    coco,
):
    """
    Decode score >= 0.5 predictions and organize by image_id.
    """

    prepared = {}

    for pred in predictions:

        score = pred.get(
            "score",
            1.0,
        )

        if score < SCORE_THRESHOLD:
            continue

        image_id = pred[
            "image_id"
        ]

        info = coco.imgs[
            image_id
        ]

        mask = decode_prediction_mask(
            pred["segmentation"],
            info["height"],
            info["width"],
        )

        item = {
            "category_id":
                pred["category_id"],

            "score":
                score,

            "mask":
                mask,

            "band":
                boundary_band(
                    mask
                ),
        }

        prepared.setdefault(
            image_id,
            [],
        ).append(
            item
        )

    return prepared


# ============================================================
# GT-PREDICTION MATCHING
# ============================================================

def best_same_class_prediction(
    gt_mask,
    category_id,
    predictions,
):
    """
    Same matching principle as the earlier boundary analysis.

    Among score >= 0.5 same-class predictions, select the prediction
    with the highest boundary IoU.
    """

    gt_band = boundary_band(
        gt_mask
    )

    candidates = []

    for pred in predictions:

        if (
            pred["category_id"]
            != category_id
        ):
            continue

        biou = boundary_iou(
            pred["band"],
            gt_band,
        )

        candidates.append(
            (
                biou,
                pred,
            )
        )

    if not candidates:
        return None

    biou, best = max(
        candidates,
        key=lambda x:
            x[0],
    )

    result = best.copy()

    result[
        "match_boundary_iou"
    ] = biou

    return result


# ============================================================
# EVALUATE ONE MODEL / RESOLUTION
# ============================================================

def evaluate_model(
    model,
    resolution,
    coco,
    predictions,
):
    """
    Evaluate continuity for every GT IM/OM instance.
    """

    nm_per_px = NM_PER_PX[
        resolution
    ]

    prepared = prepare_predictions(
        predictions,
        coco,
    )

    rows = []

    annotations = coco.loadAnns(
        coco.getAnnIds()
    )

    for ann in annotations:

        category_id = ann[
            "category_id"
        ]

        if category_id not in CLASSES:
            continue

        image_id = ann[
            "image_id"
        ]

        gt_mask = coco.annToMask(
            ann
        ).astype(
            bool
        )

        perimeter_nm = gt_perimeter_nm(
            gt_mask,
            nm_per_px,
        )

        image_predictions = prepared.get(
            image_id,
            [],
        )

        match = best_same_class_prediction(
            gt_mask,
            category_id,
            image_predictions,
        )

        # ====================================================
        # NO MATCHED PREDICTION
        #
        # GT membrane exists but the model did not recover it.
        # Treat entire GT membrane as one missing segment.
        # ====================================================

        if match is None:

            matched = False

            match_biou = np.nan

            result = {
                "has_membrane_prediction":
                    False,

                "continuous":
                    False,

                "n_prediction_components":
                    0,

                "n_membrane_components":
                    0,

                "n_ignored_components":
                    0,

                "number_of_gaps":
                    1,

                "total_gap_length_nm":
                    perimeter_nm,

                "longest_gap_nm":
                    perimeter_nm,

                "mean_gap_length_nm":
                    perimeter_nm,
            }

        # ====================================================
        # MATCHED PREDICTION
        # ====================================================

        else:

            matched = True

            match_biou = match[
                "match_boundary_iou"
            ]

            result = analyse_prediction_continuity(
                match["mask"],
                gt_mask,
                nm_per_px,
            )

            # -----------------------------------------------
            # A prediction was matched at the instance level,
            # but none of its components actually corresponds
            # to the GT membrane boundary.
            #
            # For this GT-centered analysis, the membrane is
            # therefore completely missing.
            # -----------------------------------------------

            if not result[
                "has_membrane_prediction"
            ]:

                result[
                    "continuous"
                ] = False

                result[
                    "number_of_gaps"
                ] = 1

                result[
                    "total_gap_length_nm"
                ] = perimeter_nm

                result[
                    "longest_gap_nm"
                ] = perimeter_nm

                result[
                    "mean_gap_length_nm"
                ] = perimeter_nm

        rows.append(
            {
                "model":
                    model,

                "resolution":
                    resolution,

                "class":
                    CLASSES[
                        category_id
                    ],

                "image_id":
                    image_id,

                "annotation_id":
                    ann["id"],

                "matched":
                    matched,

                "match_boundary_iou":
                    match_biou,

                "gt_perimeter_nm":
                    perimeter_nm,

                **result,
            }
        )

    return rows


# ============================================================
# SUMMARY TABLE
# ============================================================

def summarize(df):
    """
    Create final model/resolution/class summary.

    All continuity percentages use ALL GT membranes as denominator.
    Therefore completely missed GT membranes count as discontinuous.
    """

    summary = (
        df.groupby(
            [
                "model",
                "resolution",
                "class",
            ],
            as_index=False,
        )
        .agg(
            n_gt=(
                "annotation_id",
                "count",
            ),

            matched_fraction=(
                "matched",
                "mean",
            ),

            mean_gt_perimeter_nm=(
                "gt_perimeter_nm",
                "mean",
            ),

            continuous_predictions_pct=(
                "continuous",
                lambda x:
                    100.0
                    * x.mean(),
            ),

            mean_prediction_components=(
                "n_prediction_components",
                "mean",
            ),

            mean_membrane_components=(
                "n_membrane_components",
                "mean",
            ),

            mean_ignored_components=(
                "n_ignored_components",
                "mean",
            ),

            mean_number_of_gaps=(
                "number_of_gaps",
                "mean",
            ),

            mean_total_gap_length_nm=(
                "total_gap_length_nm",
                "mean",
            ),

            mean_longest_gap_nm=(
                "longest_gap_nm",
                "mean",
            ),

            mean_gap_length_nm=(
                "mean_gap_length_nm",
                "mean",
            ),
        )
    )

    numeric_columns = [
        "matched_fraction",
        "mean_gt_perimeter_nm",
        "continuous_predictions_pct",
        "mean_prediction_components",
        "mean_membrane_components",
        "mean_ignored_components",
        "mean_number_of_gaps",
        "mean_total_gap_length_nm",
        "mean_longest_gap_nm",
        "mean_gap_length_nm",
    ]

    summary[
        numeric_columns
    ] = (
        summary[
            numeric_columns
        ]
        .round(2)
    )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    all_rows = []

    for resolution in RESOLUTIONS:

        gt_file = find_ground_truth(
            resolution
        )

        print(
            f"\nGT {resolution}: "
            f"{gt_file}"
        )

        coco = COCO(
            str(gt_file)
        )

        for model in MODELS:

            prediction_file = (
                find_prediction_file(
                    model,
                    resolution,
                )
            )

            print(
                f"Evaluating "
                f"{model} "
                f"{resolution}"
            )

            print(
                f"  predictions: "
                f"{prediction_file}"
            )

            with open(
                prediction_file,
                "r",
            ) as f:

                predictions = json.load(
                    f
                )

            rows = evaluate_model(
                model,
                resolution,
                coco,
                predictions,
            )

            all_rows.extend(
                rows
            )

    # ========================================================
    # PER-INSTANCE AUDIT
    # ========================================================

    per_instance = pd.DataFrame(
        all_rows
    )

    per_instance_file = (
        OUTPUT_DIR
        / "11_boundary_continuity_per_instance.csv"
    )

    per_instance.to_csv(
        per_instance_file,
        index=False,
    )

    # ========================================================
    # MAIN SUMMARY
    # ========================================================

    summary = summarize(
        per_instance
    )

    # Sort for easy comparison.
    model_order = {
        name: i
        for i, name
        in enumerate(MODELS)
    }

    class_order = {
        "IM": 0,
        "OM": 1,
    }

    resolution_order = {
        "640": 0,
        "1024": 1,
    }

    summary[
        "_model_order"
    ] = summary[
        "model"
    ].map(
        model_order
    )

    summary[
        "_resolution_order"
    ] = summary[
        "resolution"
    ].astype(
        str
    ).map(
        resolution_order
    )

    summary[
        "_class_order"
    ] = summary[
        "class"
    ].map(
        class_order
    )

    summary = (
        summary
        .sort_values(
            [
                "_model_order",
                "_resolution_order",
                "_class_order",
            ]
        )
        .drop(
            columns=[
                "_model_order",
                "_resolution_order",
                "_class_order",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    output_file = (
        OUTPUT_DIR
        / "11_boundary_continuity.csv"
    )

    summary.to_csv(
        output_file,
        index=False,
    )

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print(
        "\n"
        "====================================================\n"
        "MEMBRANE CONTINUITY — COCO TEST SET\n"
        "====================================================\n"
    )

    print(
        summary.to_string(
            index=False
        )
    )

    print(
        "\nDefinitions:"
    )

    print(
        "  continuous = one GT-corresponding prediction component"
    )

    print(
        "  gap        = interruption between disconnected "
        "GT-corresponding prediction components"
    )

    print(
        "  ignored    = detached prediction component that does "
        "not correspond to the GT membrane"
    )

    print(
        "  no match   = entire GT membrane treated as one "
        "missing segment"
    )

    print(
        "\nNo GT-prediction distance tolerance is used "
        "to define a gap."
    )

    print(
        f"\nMain results:\n"
        f"{output_file}"
    )

    print(
        f"\nPer-instance audit:\n"
        f"{per_instance_file}"
    )


if __name__ == "__main__":
    main()