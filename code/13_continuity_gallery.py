# -*- coding: utf-8 -*-

"""
13_continuity_gallery.py

Generate a continuity-audit gallery for ALL outer-membrane (OM)
instances in the TileBac test set using raw YOLOv11 predictions.

For every GT OM instance:

1. Match the same-class YOLOv11 prediction with highest boundary IoU
   among predictions with score >= 0.5.

2. Decompose the prediction into 8-connected components.

3. Retain components corresponding to the GT membrane using overlap
   between the same 5-pixel boundary bands used in the boundary analysis.

4. Ignore detached components that do not correspond to the GT membrane.

5. Define continuity from the prediction itself:

       1 membrane component  -> continuous, 0 gaps
       2 membrane components -> 1 gap
       3 membrane components -> 2 gaps
       N membrane components -> N - 1 gaps

6. For multiple components, use a minimum spanning tree (MST) over
   pairwise shortest component-to-component Euclidean distances.

7. Save one diagnostic figure per GT OM instance.

8. Save a CSV containing:
       image
       annotation
       matched prediction
       edge status
       boundary IoU
       component counts
       continuity status
       number of gaps
       individual gap distances
       total gap distance
       longest gap distance
       mean gap distance

IMPORTANT
---------
Gap distance is NOT GT-to-prediction distance.

The 5-pixel boundary band is used only for prediction matching and
component-to-GT correspondence.

Outputs
-------
outputs/continuity_gallery_YOLOv11_640/
    discontinuous/
    continuous/
    unmatched/
    continuity_gallery_summary.csv
"""

# ============================================================
# IMPORTS
# ============================================================

import sys
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pycocotools.coco import COCO
from pycocotools import mask as mask_utils


# ============================================================
# IMPORT UNIFIED CONFIG
# ============================================================

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

from config import (
    WORK_DIR,
    OUTPUT_DIR,
    PREDICTION_DIR,
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL = "YOLOv11"
RESOLUTION = "640"

TARGET_CLASS_ID = 2
TARGET_CLASS_NAME = "OM"

SCORE_THRESHOLD = 0.5

BOUNDARY_BAND_WIDTH = 5


# Physical pixel size
NM_PER_PX = {
    "640": 2.128 * 2048 / 640,
    "1024": 2.128 * 2048 / 1024,
}

NM_PER_PIXEL = NM_PER_PX[RESOLUTION]


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

GALLERY_DIR = (
    OUTPUT_DIR
    / f"continuity_gallery_{MODEL}_{RESOLUTION}"
)

CONTINUOUS_DIR = (
    GALLERY_DIR
    / "continuous"
)

DISCONTINUOUS_DIR = (
    GALLERY_DIR
    / "discontinuous"
)

UNMATCHED_DIR = (
    GALLERY_DIR
    / "unmatched"
)


for directory in [
    GALLERY_DIR,
    CONTINUOUS_DIR,
    DISCONTINUOUS_DIR,
    UNMATCHED_DIR,
]:

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# MORPHOLOGY
# ============================================================

def kernel(radius):

    return cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (
            2 * radius + 1,
            2 * radius + 1,
        ),
    )


def boundary_band(
    mask,
    width=BOUNDARY_BAND_WIDTH,
):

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
        &
        (~eroded)
    )


def boundary_iou(
    a,
    b,
):

    union = (
        a | b
    ).sum()

    if union == 0:

        return 0.0

    return float(
        (a & b).sum()
        / union
    )


# ============================================================
# COCO MASK DECODING
# ============================================================

def decode_prediction_mask(
    segmentation,
    height,
    width,
):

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
# CONNECTED COMPONENTS
# ============================================================

def prediction_components(
    mask,
):

    n_labels, labels = cv2.connectedComponents(
        mask.astype(
            np.uint8
        ),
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

    # Largest first
    components.sort(
        key=lambda x:
            x.sum(),
        reverse=True,
    )

    return components


# ============================================================
# COMPONENT CORRESPONDENCE
# ============================================================

def component_corresponds_to_gt(
    component,
    gt_mask,
):

    gt_band = boundary_band(
        gt_mask
    )

    component_band = boundary_band(
        component
    )

    overlap = (
        gt_band
        &
        component_band
    ).sum()

    return (
        overlap > 0
    )


def separate_components(
    pred_mask,
    gt_mask,
):

    all_components = prediction_components(
        pred_mask
    )

    membrane_components = []
    ignored_components = []

    for component in all_components:

        if component_corresponds_to_gt(
            component,
            gt_mask,
        ):

            membrane_components.append(
                component
            )

        else:

            ignored_components.append(
                component
            )

    return (
        all_components,
        membrane_components,
        ignored_components,
    )


# ============================================================
# CLOSEST POINTS BETWEEN COMPONENTS
# ============================================================

def closest_points_between_components(
    component_a,
    component_b,
):

    ys_a, xs_a = np.where(
        component_a
    )

    ys_b, xs_b = np.where(
        component_b
    )

    if (
        len(xs_a) == 0
        or
        len(xs_b) == 0
    ):

        return (
            None,
            None,
            np.nan,
        )

    # --------------------------------------------------------
    # Distance transform relative to component A
    # --------------------------------------------------------

    inverse_a = np.ones(
        component_a.shape,
        dtype=np.uint8,
    )

    inverse_a[
        component_a
    ] = 0

    distance_map = cv2.distanceTransform(
        inverse_a,
        cv2.DIST_L2,
        5,
    )

    distances_b = distance_map[
        ys_b,
        xs_b,
    ]

    idx_b = int(
        np.argmin(
            distances_b
        )
    )

    x_b = int(
        xs_b[idx_b]
    )

    y_b = int(
        ys_b[idx_b]
    )

    # --------------------------------------------------------
    # Exact nearest A pixel
    # --------------------------------------------------------

    distance_sq = (
        (xs_a - x_b) ** 2
        +
        (ys_a - y_b) ** 2
    )

    idx_a = int(
        np.argmin(
            distance_sq
        )
    )

    x_a = int(
        xs_a[idx_a]
    )

    y_a = int(
        ys_a[idx_a]
    )

    distance_px = float(
        np.sqrt(
            distance_sq[idx_a]
        )
    )

    return (
        (x_a, y_a),
        (x_b, y_b),
        distance_px,
    )


# ============================================================
# MINIMUM-SPANNING-TREE GAPS
# ============================================================

def calculate_mst_gaps(
    components,
):
    """
    For N disconnected membrane components, return the N-1 shortest
    connections required to reconnect the complete prediction.

    This follows the same conceptual continuity calculation used in
    the dataset-level analysis.
    """

    n = len(
        components
    )

    if n <= 1:

        return []

    pairwise = {}

    # --------------------------------------------------------
    # Calculate all pairwise distances
    # --------------------------------------------------------

    for i in range(n):

        for j in range(
            i + 1,
            n,
        ):

            (
                point_a,
                point_b,
                distance_px,
            ) = closest_points_between_components(
                components[i],
                components[j],
            )

            pairwise[
                (i, j)
            ] = {
                "component_a":
                    i,

                "component_b":
                    j,

                "point_a":
                    point_a,

                "point_b":
                    point_b,

                "distance_px":
                    distance_px,

                "distance_nm":
                    distance_px
                    * NM_PER_PIXEL,
            }

    # --------------------------------------------------------
    # Prim MST
    # --------------------------------------------------------

    visited = {
        0
    }

    gaps = []

    while len(
        visited
    ) < n:

        best = None

        for (
            i,
            j,
        ), info in pairwise.items():

            crosses_tree = (
                (
                    i in visited
                    and
                    j not in visited
                )
                or
                (
                    j in visited
                    and
                    i not in visited
                )
            )

            if not crosses_tree:

                continue

            if (
                best is None
                or
                info[
                    "distance_px"
                ]
                <
                best[
                    "distance_px"
                ]
            ):

                best = info

        if best is None:

            break

        gaps.append(
            best
        )

        visited.add(
            best[
                "component_a"
            ]
        )

        visited.add(
            best[
                "component_b"
            ]
        )

    return gaps


# ============================================================
# FILE LOCATORS
# ============================================================

def find_gt():

    path = (
        WORK_DIR
        / f"gt_{RESOLUTION}.json"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"GT not found: {path}"
        )

    return path


def find_predictions():

    expected = (
        PREDICTION_DIR
        / f"{MODEL}_{RESOLUTION}_test.json"
    )

    if expected.exists():

        return expected

    candidates = []

    for path in PREDICTION_DIR.rglob(
        "*.json"
    ):

        name = path.name.lower()

        if (
            "yolov11" in name
            and RESOLUTION in name
            and "_test" in name
            and "_valid" not in name
            and "filled" not in name
        ):

            candidates.append(
                path
            )

    if len(candidates) == 1:

        return candidates[0]

    if len(candidates) == 0:

        raise FileNotFoundError(
            "No raw YOLOv11 640 TEST prediction JSON found."
        )

    raise RuntimeError(
        "Multiple YOLOv11 test prediction files found:\n"
        +
        "\n".join(
            str(path)
            for path in candidates
        )
    )


# ============================================================
# PREPARE PREDICTIONS
# ============================================================

def prepare_predictions(
    predictions,
    coco,
):

    prepared = {}

    for pred in predictions:

        score = pred.get(
            "score",
            1.0,
        )

        if score < SCORE_THRESHOLD:

            continue

        if (
            pred["category_id"]
            != TARGET_CLASS_ID
        ):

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

        prepared.setdefault(
            image_id,
            [],
        ).append(
            {
                "mask":
                    mask,

                "score":
                    score,

                "band":
                    boundary_band(
                        mask
                    ),
            }
        )

    return prepared


# ============================================================
# MATCH PREDICTION
# ============================================================

def best_prediction(
    gt_mask,
    predictions,
):

    if not predictions:

        return None

    gt_band = boundary_band(
        gt_mask
    )

    candidates = []

    for pred in predictions:

        biou = boundary_iou(
            gt_band,
            pred[
                "band"
            ],
        )

        candidates.append(
            (
                biou,
                pred,
            )
        )

    biou, pred = max(
        candidates,
        key=lambda x:
            x[0],
    )

    result = pred.copy()

    result[
        "biou"
    ] = biou

    return result


# ============================================================
# FIND ORIGINAL MICROGRAPH
# ============================================================

def locate_test_image(
    coco,
    image_id,
):

    info = coco.imgs[
        image_id
    ]

    file_name = info.get(
        "file_name",
        ""
    )

    repo_root = (
        Path(__file__)
        .resolve()
        .parents[2]
    )

    possible_paths = [
        repo_root
        / file_name,

        repo_root
        / "data"
        / file_name,

        WORK_DIR
        / file_name,
    ]

    for path in possible_paths:

        if not path.exists():

            continue

        image = cv2.imread(
            str(path),
            cv2.IMREAD_UNCHANGED,
        )

        if image is not None:

            return (
                image,
                path,
            )

    # --------------------------------------------------------
    # Fallback search by basename
    # --------------------------------------------------------

    basename = Path(
        file_name
    ).name

    data_root = (
        repo_root
        / "data"
    )

    if data_root.exists():

        matches = list(
            data_root.rglob(
                basename
            )
        )

        for path in matches:

            image = cv2.imread(
                str(path),
                cv2.IMREAD_UNCHANGED,
            )

            if image is not None:

                return (
                    image,
                    path,
                )

    return (
        None,
        None,
    )


# ============================================================
# IMAGE NORMALIZATION
# ============================================================

def normalize_image(
    image,
):

    if image is None:

        return None

    if image.ndim == 3:

        if image.shape[2] >= 3:

            return cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB,
            )

        return image

    arr = image.astype(
        np.float32
    )

    low = float(
        np.percentile(
            arr,
            1,
        )
    )

    high = float(
        np.percentile(
            arr,
            99,
        )
    )

    if high > low:

        arr = (
            arr - low
        ) / (
            high - low
        )

    return np.clip(
        arr,
        0,
        1,
    )


# ============================================================
# DRAW CONTOURS
# ============================================================

def draw_mask_contour(
    ax,
    mask,
    color,
    linewidth=2.0,
    label=None,
    linestyle="-",
):

    contours, _ = cv2.findContours(
        mask.astype(
            np.uint8
        ),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )

    first = True

    for contour in contours:

        points = contour[
            :,
            0,
            :
        ]

        ax.plot(
            points[:, 0],
            points[:, 1],
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
            label=(
                label
                if first
                else None
            ),
        )

        first = False


# ============================================================
# CROP
# ============================================================

def crop_bounds(
    gt_mask,
    margin=45,
):

    ys, xs = np.where(
        gt_mask
    )

    x0 = max(
        0,
        int(
            xs.min()
            - margin
        ),
    )

    x1 = min(
        gt_mask.shape[1],
        int(
            xs.max()
            + margin
        ),
    )

    y0 = max(
        0,
        int(
            ys.min()
            - margin
        ),
    )

    y1 = min(
        gt_mask.shape[0],
        int(
            ys.max()
            + margin
        ),
    )

    return (
        x0,
        x1,
        y0,
        y1,
    )


# ============================================================
# EDGE STATUS
# ============================================================

def touches_image_edge(
    mask,
):

    return bool(
        mask[
            0,
            :
        ].any()
        or
        mask[
            -1,
            :
        ].any()
        or
        mask[
            :,
            0
        ].any()
        or
        mask[
            :,
            -1
        ].any()
    )


# ============================================================
# CREATE ONE GALLERY FIGURE
# ============================================================

def create_instance_figure(
    coco,
    image_id,
    annotation_id,
    gt_mask,
    match,
    membrane_components,
    ignored_components,
    gaps,
    output_path,
):

    image, image_path = locate_test_image(
        coco,
        image_id,
    )

    image = normalize_image(
        image
    )

    if image is None:

        image = np.zeros(
            gt_mask.shape,
            dtype=float,
        )

    (
        x0,
        x1,
        y0,
        y1,
    ) = crop_bounds(
        gt_mask
    )

    # ========================================================
    # FIGURE
    # ========================================================

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(
            13.5,
            4.5,
        ),
    )

    # --------------------------------------------------------
    # A. GT
    # --------------------------------------------------------

    ax = axes[0]

    ax.imshow(
        image,
        cmap="gray",
    )

    draw_mask_contour(
        ax,
        gt_mask,
        color="lime",
        linewidth=2.2,
        label="GT OM",
    )

    ax.set_title(
        "(a) Ground truth",
        fontweight="bold",
    )

    ax.legend(
        loc="lower right",
        fontsize=7,
    )

    # --------------------------------------------------------
    # B. Prediction
    # --------------------------------------------------------

    ax = axes[1]

    ax.imshow(
        image,
        cmap="gray",
    )

    draw_mask_contour(
        ax,
        match[
            "mask"
        ],
        color="red",
        linewidth=2.2,
        label="YOLOv11 OM",
    )

    ax.set_title(
        "(b) YOLOv11 prediction",
        fontweight="bold",
    )

    ax.legend(
        loc="lower right",
        fontsize=7,
    )

    # --------------------------------------------------------
    # C. Continuity
    # --------------------------------------------------------

    ax = axes[2]

    ax.imshow(
        image,
        cmap="gray",
    )

    draw_mask_contour(
        ax,
        gt_mask,
        color="lime",
        linewidth=1.2,
        label="GT OM",
    )

    component_colors = [
        "red",
        "orange",
        "cyan",
        "magenta",
        "yellow",
        "deepskyblue",
        "violet",
        "gold",
    ]

    for i, component in enumerate(
        membrane_components
    ):

        color = component_colors[
            i
            %
            len(
                component_colors
            )
        ]

        draw_mask_contour(
            ax,
            component,
            color=color,
            linewidth=2.4,
            label=(
                f"C{i + 1}"
            ),
        )

    # Ignored islands
    for i, component in enumerate(
        ignored_components
    ):

        draw_mask_contour(
            ax,
            component,
            color="gray",
            linewidth=1.0,
            linestyle="--",
            label=(
                "ignored"
                if i == 0
                else None
            ),
        )

    # --------------------------------------------------------
    # Draw all MST gaps
    # --------------------------------------------------------

    for gap_number, gap in enumerate(
        gaps,
        start=1,
    ):

        point_a = gap[
            "point_a"
        ]

        point_b = gap[
            "point_b"
        ]

        distance_nm = gap[
            "distance_nm"
        ]

        ax.plot(
            [
                point_a[0],
                point_b[0],
            ],
            [
                point_a[1],
                point_b[1],
            ],
            color="white",
            linewidth=2.5,
            linestyle="--",
            zorder=10,
        )

        ax.scatter(
            [
                point_a[0],
                point_b[0],
            ],
            [
                point_a[1],
                point_b[1],
            ],
            s=30,
            color="white",
            edgecolor="black",
            linewidth=0.6,
            zorder=11,
        )

        midpoint_x = (
            point_a[0]
            +
            point_b[0]
        ) / 2

        midpoint_y = (
            point_a[1]
            +
            point_b[1]
        ) / 2

        ax.annotate(
            (
                f"G{gap_number}\n"
                f"{distance_nm:.1f} nm"
            ),
            (
                midpoint_x,
                midpoint_y,
            ),
            xytext=(
                5,
                -15,
            ),
            textcoords="offset points",
            fontsize=7,
            color="white",
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.2",
                facecolor="black",
                edgecolor="white",
                alpha=0.7,
            ),
        )

    ax.set_title(
        (
            f"(c) {len(membrane_components)} components, "
            f"{len(gaps)} gaps"
        ),
        fontweight="bold",
    )

    # --------------------------------------------------------
    # Same crop
    # --------------------------------------------------------

    for ax in axes:

        ax.set_xlim(
            x0,
            x1,
        )

        ax.set_ylim(
            y1,
            y0,
        )

        ax.set_aspect(
            "equal"
        )

        ax.set_xticks(
            []
        )

        ax.set_yticks(
            []
        )

    # --------------------------------------------------------
    # Summary title
    # --------------------------------------------------------

    if gaps:

        longest_gap = max(
            gap[
                "distance_nm"
            ]
            for gap in gaps
        )

        total_gap = sum(
            gap[
                "distance_nm"
            ]
            for gap in gaps
        )

        summary = (
            f"Image {image_id} | Ann {annotation_id} | "
            f"{len(gaps)} gap(s) | "
            f"longest {longest_gap:.1f} nm | "
            f"total {total_gap:.1f} nm"
        )

    else:

        summary = (
            f"Image {image_id} | Ann {annotation_id} | "
            f"continuous (0 gaps)"
        )

    fig.suptitle(
        summary,
        fontsize=11,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=[
            0,
            0,
            1,
            0.92,
        ]
    )

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )

    return image_path


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\n========================================"
    )

    print(
        "YOLOv11 TEST-SET CONTINUITY GALLERY"
    )

    print(
        "========================================"
    )

    gt_file = find_gt()
    prediction_file = find_predictions()

    print(
        f"\nGT:\n{gt_file}"
    )

    print(
        f"\nPredictions:\n{prediction_file}"
    )

    print(
        f"\nPhysical scale: "
        f"{NM_PER_PIXEL:.4f} nm/pixel"
    )

    coco = COCO(
        str(
            gt_file
        )
    )

    with open(
        prediction_file,
        "r",
    ) as f:

        predictions = json.load(
            f
        )

    prepared = prepare_predictions(
        predictions,
        coco,
    )

    # ========================================================
    # GET ALL OM GT INSTANCES
    # ========================================================

    ann_ids = coco.getAnnIds(
        catIds=[
            TARGET_CLASS_ID
        ]
    )

    annotations = coco.loadAnns(
        ann_ids
    )

    print(
        f"\nTotal GT OM instances: "
        f"{len(annotations)}"
    )

    rows = []

    # ========================================================
    # LOOP OVER ALL GT OM INSTANCES
    # ========================================================

    for index, ann in enumerate(
        annotations,
        start=1,
    ):

        image_id = ann[
            "image_id"
        ]

        annotation_id = ann[
            "id"
        ]

        image_info = coco.imgs[
            image_id
        ]

        file_name = image_info.get(
            "file_name",
            ""
        )

        image_stem = Path(
            file_name
        ).stem

        gt_mask = coco.annToMask(
            ann
        ).astype(
            bool
        )

        edge = touches_image_edge(
            gt_mask
        )

        print(
            "\n----------------------------------------"
        )

        print(
            f"[{index}/{len(annotations)}]"
        )

        print(
            f"Image: {file_name}"
        )

        print(
            f"Image ID: {image_id}"
        )

        print(
            f"Annotation ID: {annotation_id}"
        )

        print(
            f"Touches edge: {edge}"
        )

        # ====================================================
        # MATCH YOLO PREDICTION
        # ====================================================

        match = best_prediction(
            gt_mask,
            prepared.get(
                image_id,
                [],
            ),
        )

        # ====================================================
        # NO MATCH
        # ====================================================

        if match is None:

            print(
                "NO MATCHED YOLOv11 OM PREDICTION"
            )

            output_name = (
                f"img_{image_id}_ann_{annotation_id}_UNMATCHED.png"
            )

            output_path = (
                UNMATCHED_DIR
                / output_name
            )

            # Simple unmatched visualization
            image, image_path = locate_test_image(
                coco,
                image_id,
            )

            image = normalize_image(
                image
            )

            if image is None:

                image = np.zeros(
                    gt_mask.shape,
                    dtype=float,
                )

            (
                x0,
                x1,
                y0,
                y1,
            ) = crop_bounds(
                gt_mask
            )

            fig, ax = plt.subplots(
                figsize=(
                    5,
                    5,
                )
            )

            ax.imshow(
                image,
                cmap="gray",
            )

            draw_mask_contour(
                ax,
                gt_mask,
                color="lime",
                linewidth=2.5,
                label="GT OM",
            )

            ax.set_xlim(
                x0,
                x1,
            )

            ax.set_ylim(
                y1,
                y0,
            )

            ax.set_xticks(
                []
            )

            ax.set_yticks(
                []
            )

            ax.set_title(
                "No matched YOLOv11 OM prediction",
                fontweight="bold",
            )

            ax.legend()

            fig.tight_layout()

            fig.savefig(
                output_path,
                dpi=180,
                bbox_inches="tight",
            )

            plt.close(
                fig
            )

            rows.append(
                {
                    "image_id":
                        image_id,

                    "annotation_id":
                        annotation_id,

                    "file_name":
                        file_name,

                    "touches_edge":
                        edge,

                    "matched":
                        False,

                    "prediction_score":
                        np.nan,

                    "boundary_iou":
                        np.nan,

                    "raw_prediction_components":
                        0,

                    "membrane_components":
                        0,

                    "ignored_components":
                        0,

                    "continuous":
                        False,

                    "number_of_gaps":
                        1,

                    "total_gap_distance_nm":
                        np.nan,

                    "longest_gap_distance_nm":
                        np.nan,

                    "mean_gap_distance_nm":
                        np.nan,

                    "gap_distances_nm":
                        "",

                    "gallery_file":
                        str(
                            output_path
                        ),
                }
            )

            continue

        # ====================================================
        # COMPONENT ANALYSIS
        # ====================================================

        (
            all_components,
            membrane_components,
            ignored_components,
        ) = separate_components(
            match[
                "mask"
            ],
            gt_mask,
        )

        n_membrane_components = len(
            membrane_components
        )

        # ====================================================
        # NO GT-CORRESPONDING COMPONENT
        # ====================================================

        if n_membrane_components == 0:

            continuous = False

            gaps = []

            n_gaps = 1

            total_gap_distance_nm = np.nan
            longest_gap_distance_nm = np.nan
            mean_gap_distance_nm = np.nan

        # ====================================================
        # CONTINUOUS
        # ====================================================

        elif n_membrane_components == 1:

            continuous = True

            gaps = []

            n_gaps = 0

            total_gap_distance_nm = 0.0
            longest_gap_distance_nm = 0.0
            mean_gap_distance_nm = 0.0

        # ====================================================
        # DISCONTINUOUS
        # ====================================================

        else:

            continuous = False

            gaps = calculate_mst_gaps(
                membrane_components
            )

            n_gaps = len(
                gaps
            )

            gap_distances = [
                gap[
                    "distance_nm"
                ]
                for gap in gaps
            ]

            total_gap_distance_nm = float(
                np.sum(
                    gap_distances
                )
            )

            longest_gap_distance_nm = float(
                np.max(
                    gap_distances
                )
            )

            mean_gap_distance_nm = float(
                np.mean(
                    gap_distances
                )
            )

        # ====================================================
        # PRINT RESULT
        # ====================================================

        print(
            f"Score: "
            f"{match['score']:.3f}"
        )

        print(
            f"bIoU: "
            f"{match['biou']:.3f}"
        )

        print(
            f"Raw components: "
            f"{len(all_components)}"
        )

        print(
            f"Membrane components: "
            f"{n_membrane_components}"
        )

        print(
            f"Ignored components: "
            f"{len(ignored_components)}"
        )

        print(
            f"Continuous: "
            f"{continuous}"
        )

        print(
            f"Number of gaps: "
            f"{n_gaps}"
        )

        if gaps:

            print(
                "Gap distances:"
            )

            for gap_index, gap in enumerate(
                gaps,
                start=1,
            ):

                print(
                    f"  Gap {gap_index}: "
                    f"{gap['distance_nm']:.2f} nm"
                )

        # ====================================================
        # OUTPUT DIRECTORY
        # ====================================================

        if continuous:

            destination = (
                CONTINUOUS_DIR
            )

            status = (
                "CONTINUOUS"
            )

        else:

            destination = (
                DISCONTINUOUS_DIR
            )

            status = (
                f"{n_gaps}_GAPS"
            )

        # Include number of gaps in filename for easy browsing.
        output_name = (
            f"img_{image_id}"
            f"_ann_{annotation_id}"
            f"_{status}.png"
        )

        output_path = (
            destination
            / output_name
        )

        # ====================================================
        # FIGURE
        # ====================================================

        image_path = create_instance_figure(
            coco=coco,
            image_id=image_id,
            annotation_id=annotation_id,
            gt_mask=gt_mask,
            match=match,
            membrane_components=membrane_components,
            ignored_components=ignored_components,
            gaps=gaps,
            output_path=output_path,
        )

        # ====================================================
        # CSV ROW
        # ====================================================

        gap_string = "; ".join(
            f"{gap['distance_nm']:.2f}"
            for gap in gaps
        )

        row = {
            "image_id":
                image_id,

            "annotation_id":
                annotation_id,

            "file_name":
                file_name,

            "touches_edge":
                edge,

            "matched":
                True,

            "prediction_score":
                match[
                    "score"
                ],

            "boundary_iou":
                match[
                    "biou"
                ],

            "raw_prediction_components":
                len(
                    all_components
                ),

            "membrane_components":
                n_membrane_components,

            "ignored_components":
                len(
                    ignored_components
                ),

            "continuous":
                continuous,

            "number_of_gaps":
                n_gaps,

            "total_gap_distance_nm":
                total_gap_distance_nm,

            "longest_gap_distance_nm":
                longest_gap_distance_nm,

            "mean_gap_distance_nm":
                mean_gap_distance_nm,

            "gap_distances_nm":
                gap_string,

            "gallery_file":
                str(
                    output_path
                ),

            "source_image_path":
                (
                    str(
                        image_path
                    )
                    if image_path
                    is not None
                    else ""
                ),
        }

        # Individual gap columns
        for gap_index, gap in enumerate(
            gaps,
            start=1,
        ):

            row[
                f"gap_{gap_index}_distance_nm"
            ] = gap[
                "distance_nm"
            ]

        rows.append(
            row
        )

    # ========================================================
    # SAVE CSV
    # ========================================================

    df = pd.DataFrame(
        rows
    )

    # Sort discontinuous examples toward the top for browsing.
    df = df.sort_values(
        by=[
            "continuous",
            "number_of_gaps",
            "longest_gap_distance_nm",
        ],
        ascending=[
            True,
            False,
            False,
        ],
        na_position="last",
    )

    csv_file = (
        GALLERY_DIR
        / "continuity_gallery_summary.csv"
    )

    df.to_csv(
        csv_file,
        index=False,
    )

    # ========================================================
    # PRINT DATASET SUMMARY
    # ========================================================

    print(
        "\n========================================"
    )

    print(
        "GALLERY COMPLETE"
    )

    print(
        "========================================"
    )

    print(
        f"\nTotal GT OM instances: "
        f"{len(df)}"
    )

    matched_count = int(
        df[
            "matched"
        ].sum()
    )

    continuous_count = int(
        df[
            "continuous"
        ].sum()
    )

    discontinuous_count = int(
        (
            ~df[
                "continuous"
            ]
        ).sum()
    )

    print(
        f"Matched predictions: "
        f"{matched_count}"
    )

    print(
        f"Continuous: "
        f"{continuous_count}"
    )

    print(
        f"Discontinuous / unmatched: "
        f"{discontinuous_count}"
    )

    print(
        "\nGap-count distribution:"
    )

    print(
        df[
            "number_of_gaps"
        ]
        .value_counts()
        .sort_index()
    )

    print(
        "\nGallery folder:"
    )

    print(
        GALLERY_DIR
    )

    print(
        "\nDiscontinuous examples:"
    )

    print(
        DISCONTINUOUS_DIR
    )

    print(
        "\nContinuous examples:"
    )

    print(
        CONTINUOUS_DIR
    )

    print(
        "\nUnmatched examples:"
    )

    print(
        UNMATCHED_DIR
    )

    print(
        "\nSummary CSV:"
    )

    print(
        csv_file
    )


if __name__ == "__main__":
    main()
