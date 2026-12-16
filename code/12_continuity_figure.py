# -*- coding: utf-8 -*-

"""
12_continuity_figure.py

Continuity visualization for one selected REAL TileBac test image.

The script:
1. Loads the selected test image.
2. Loads raw YOLOv11 640 OM predictions.
3. Matches each GT OM to the same-class prediction with highest bIoU.
4. Separates the prediction into connected components.
5. Keeps components corresponding to the GT membrane.
6. Determines the number of gaps from the actual prediction:
       N membrane components -> N - 1 gaps
7. Uses a minimum spanning tree (MST) to identify the minimum set
   of gap connections between disconnected membrane components.
8. Measures each gap as the shortest Euclidean distance between
   the corresponding prediction components.
9. Plots all actual gaps.

No GT-to-prediction distance threshold is used to define a gap.
"""

# ============================================================
# IMPORTS
# ============================================================

import sys
from pathlib import Path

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
import matplotlib.pyplot as plt

from pycocotools.coco import COCO
from pycocotools import mask as mask_utils


# ============================================================
# CONFIGURATION
# ============================================================

MODEL = "YOLOv11"
RESOLUTION = "640"

TARGET_CLASS_ID = 2
TARGET_CLASS_NAME = "OM"

SCORE_THRESHOLD = 0.5
BOUNDARY_BAND_WIDTH = 5

TARGET_IMAGE_STEM = (
    "Tile_29474979_35_dyn_s_R2A_10-png_patch_1_0_s_R2A_10_png."
    "rf.4619edd22059029d249331b1c98f8185"
)

NM_PER_PX = {
    "640": 2.128 * 2048 / 640,
    "1024": 2.128 * 2048 / 1024,
}

NM_PER_PIXEL = NM_PER_PX[RESOLUTION]


# ============================================================
# BASIC MASK FUNCTIONS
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

    u = mask.astype(np.uint8)
    k = kernel(radius)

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


def boundary_iou(a, b):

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

    return mask.astype(bool)


# ============================================================
# CONNECTED COMPONENTS
# ============================================================

def prediction_components(mask):

    n_labels, labels = cv2.connectedComponents(
        mask.astype(np.uint8),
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
# GT CORRESPONDENCE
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

    overlap_pixels = (
        gt_band
        &
        component_band
    ).sum()

    return (
        overlap_pixels > 0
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
# DISTANCE BETWEEN TWO COMPONENTS
# ============================================================

def closest_points_between_components(
    component_a,
    component_b,
):
    """
    Find the closest foreground pixels between two disconnected
    prediction components.

    Returns:
        point_a = (x, y)
        point_b = (x, y)
        distance_px
    """

    ys_a, xs_a = np.where(
        component_a
    )

    ys_b, xs_b = np.where(
        component_b
    )

    if (
        len(xs_a) == 0
        or len(xs_b) == 0
    ):

        return (
            None,
            None,
            np.nan,
        )

    # --------------------------------------------------------
    # Distance transform from component A.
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
        xs_b[
            idx_b
        ]
    )

    y_b = int(
        ys_b[
            idx_b
        ]
    )

    # --------------------------------------------------------
    # Exact nearest pixel in component A.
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
        xs_a[
            idx_a
        ]
    )

    y_a = int(
        ys_a[
            idx_a
        ]
    )

    distance_px = float(
        np.sqrt(
            distance_sq[
                idx_a
            ]
        )
    )

    return (
        (x_a, y_a),
        (x_b, y_b),
        distance_px,
    )


# ============================================================
# FIND ALL GAPS USING MST
# ============================================================

def calculate_mst_gaps(
    components,
):
    """
    Determine the minimum set of connections required to reconnect
    all disconnected membrane components.

    For N components:
        number of gaps = N - 1

    Returns a list of dictionaries containing:
        component_a
        component_b
        point_a
        point_b
        distance_px
        distance_nm
    """

    n = len(
        components
    )

    if n <= 1:
        return []

    # --------------------------------------------------------
    # Calculate every pairwise component distance.
    # --------------------------------------------------------

    pairwise = {}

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
    # Prim-style minimum spanning tree.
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
# MATCH PREDICTION TO GT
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
# FIND SELECTED IMAGE
# ============================================================

def find_target_image_id(
    coco,
):

    print(
        "\nSearching for selected test image:"
    )

    print(
        TARGET_IMAGE_STEM
    )

    matches = []

    for (
        image_id,
        image_info,
    ) in coco.imgs.items():

        file_name = image_info.get(
            "file_name",
            ""
        )

        file_stem = Path(
            file_name
        ).stem

        if (
            file_stem
            == TARGET_IMAGE_STEM
        ):

            matches.append(
                image_id
            )

            print(
                "\nFound:"
            )

            print(
                f"  image_id = "
                f"{image_id}"
            )

            print(
                f"  file_name = "
                f"{file_name}"
            )

    if len(matches) == 0:

        raise RuntimeError(
            "Selected image was not found in the TEST COCO file."
        )

    if len(matches) > 1:

        raise RuntimeError(
            "More than one image matched the selected filename."
        )

    return matches[
        0
    ]


# ============================================================
# ANALYZE ALL OM INSTANCES IN SELECTED IMAGE
# ============================================================

def analyze_selected_image(
    coco,
    prepared,
):

    image_id = find_target_image_id(
        coco
    )

    ann_ids = coco.getAnnIds(
        imgIds=[
            image_id
        ],
        catIds=[
            TARGET_CLASS_ID
        ],
    )

    annotations = coco.loadAnns(
        ann_ids
    )

    print(
        f"\nNumber of OM annotations in image: "
        f"{len(annotations)}"
    )

    results = []

    for ann in annotations:

        gt_mask = coco.annToMask(
            ann
        ).astype(bool)

        touches_edge = bool(
            gt_mask[
                0,
                :
            ].any()
            or
            gt_mask[
                -1,
                :
            ].any()
            or
            gt_mask[
                :,
                0
            ].any()
            or
            gt_mask[
                :,
                -1
            ].any()
        )

        match = best_prediction(
            gt_mask,
            prepared.get(
                image_id,
                [],
            ),
        )

        print(
            "\n----------------------------------------"
        )

        print(
            f"Annotation ID: "
            f"{ann['id']}"
        )

        print(
            f"Touches image edge: "
            f"{touches_edge}"
        )

        if match is None:

            print(
                "No matched YOLOv11 OM prediction."
            )

            continue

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

        gaps = calculate_mst_gaps(
            membrane_components
        )

        n_components = len(
            membrane_components
        )

        n_gaps = len(
            gaps
        )

        print(
            f"Prediction score: "
            f"{match['score']:.3f}"
        )

        print(
            f"Boundary IoU: "
            f"{match['biou']:.3f}"
        )

        print(
            f"Raw prediction components: "
            f"{len(all_components)}"
        )

        print(
            f"GT-corresponding membrane components: "
            f"{n_components}"
        )

        print(
            f"Ignored components: "
            f"{len(ignored_components)}"
        )

        print(
            f"Number of gaps: "
            f"{n_gaps}"
        )

        if n_components == 1:

            print(
                "Continuity status: CONTINUOUS"
            )

        elif n_components > 1:

            print(
                "Continuity status: DISCONTINUOUS"
            )

        else:

            print(
                "Continuity status: NO GT-CORRESPONDING COMPONENT"
            )

        if gaps:

            print(
                "\nGap distances:"
            )

            for i, gap in enumerate(
                gaps,
                start=1,
            ):

                print(
                    f"  Gap {i}: "
                    f"{gap['distance_nm']:.2f} nm"
                )

            total_gap = sum(
                gap[
                    "distance_nm"
                ]
                for gap in gaps
            )

            longest_gap = max(
                gap[
                    "distance_nm"
                ]
                for gap in gaps
            )

            mean_gap = float(
                np.mean(
                    [
                        gap[
                            "distance_nm"
                        ]
                        for gap in gaps
                    ]
                )
            )

            print(
                f"\nTotal gap distance: "
                f"{total_gap:.2f} nm"
            )

            print(
                f"Longest gap distance: "
                f"{longest_gap:.2f} nm"
            )

            print(
                f"Mean gap distance: "
                f"{mean_gap:.2f} nm"
            )

        else:

            total_gap = 0.0
            longest_gap = 0.0
            mean_gap = 0.0

        results.append(
            {
                "annotation":
                    ann,

                "image_id":
                    image_id,

                "gt_mask":
                    gt_mask,

                "prediction":
                    match,

                "all_components":
                    all_components,

                "membrane_components":
                    membrane_components,

                "ignored_components":
                    ignored_components,

                "gaps":
                    gaps,

                "touches_edge":
                    touches_edge,

                "number_of_gaps":
                    n_gaps,

                "total_gap_distance_nm":
                    total_gap,

                "longest_gap_distance_nm":
                    longest_gap,

                "mean_gap_distance_nm":
                    mean_gap,
            }
        )

    if not results:

        raise RuntimeError(
            "No matched OM predictions were found in this image."
        )

    return results


# ============================================================
# SELECT CELL FOR FIGURE
# ============================================================

def select_example(
    results,
):
    """
    Select an actual discontinuous prediction from this image.

    Preference:
        1. does not touch image edge
        2. has at least one measured gap
        3. higher boundary IoU

    We do NOT require a specific number of gaps.
    """

    discontinuous = [
        result
        for result in results
        if result[
            "number_of_gaps"
        ] > 0
    ]

    if not discontinuous:

        print(
            "\nNo discontinuous OM prediction exists in this image."
        )

        print(
            "The best available continuous OM will be plotted instead."
        )

        results.sort(
            key=lambda x:
            (
                x[
                    "touches_edge"
                ],
                -x[
                    "prediction"
                ][
                    "biou"
                ],
            )
        )

        return results[
            0
        ]

    discontinuous.sort(
        key=lambda x:
        (
            x[
                "touches_edge"
            ],
            -x[
                "prediction"
            ][
                "biou"
            ],
        )
    )

    return discontinuous[
        0
    ]


# ============================================================
# LOCATE ORIGINAL TEST IMAGE
# ============================================================

def locate_test_image(
    coco,
    image_id,
):

    image_info = coco.imgs[
        image_id
    ]

    file_name = image_info.get(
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
# NORMALIZE IMAGE
# ============================================================

def normalize_image(
    image,
):

    if image is None:
        return None

    if image.ndim == 3:

        if image.shape[
            2
        ] >= 3:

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
# DRAW MASK CONTOUR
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
        mask.astype(np.uint8),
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
            points[
                :,
                0
            ],
            points[
                :,
                1
            ],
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
    margin=50,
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
        gt_mask.shape[
            1
        ],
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
        gt_mask.shape[
            0
        ],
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
# FIGURE
# ============================================================

def make_figure(
    example,
    coco,
):

    image_id = example[
        "image_id"
    ]

    gt_mask = example[
        "gt_mask"
    ]

    pred_mask = example[
        "prediction"
    ][
        "mask"
    ]

    components = example[
        "membrane_components"
    ]

    ignored = example[
        "ignored_components"
    ]

    gaps = example[
        "gaps"
    ]

    # --------------------------------------------------------
    # Load real microscopy image.
    # --------------------------------------------------------

    image, image_path = locate_test_image(
        coco,
        image_id,
    )

    image = normalize_image(
        image
    )

    if image is None:

        print(
            "\nWARNING: microscopy image could not be located."
        )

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
    # CREATE FIGURE
    # ========================================================

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(
            18,
            4.8,
        ),
    )

    # --------------------------------------------------------
    # PANEL A: GT
    # --------------------------------------------------------

    ax = axes[
        0
    ]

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

    ax.set_title(
        "(a) Ground-truth OM",
        fontweight="bold",
    )

    ax.legend(
        loc="lower right",
        fontsize=8,
    )

    # --------------------------------------------------------
    # PANEL B: RAW YOLO
    # --------------------------------------------------------

    ax = axes[
        1
    ]

    ax.imshow(
        image,
        cmap="gray",
    )

    draw_mask_contour(
        ax,
        pred_mask,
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
        fontsize=8,
    )

    # --------------------------------------------------------
    # PANEL C: COMPONENTS
    # --------------------------------------------------------

    ax = axes[
        2
    ]

    ax.imshow(
        image,
        cmap="gray",
    )

    draw_mask_contour(
        ax,
        gt_mask,
        color="lime",
        linewidth=1.5,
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
        components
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
            linewidth=2.5,
            label=(
                f"Component {i + 1}"
            ),
        )

    for i, component in enumerate(
        ignored
    ):

        draw_mask_contour(
            ax,
            component,
            color="gray",
            linewidth=1.2,
            linestyle="--",
            label=(
                "Ignored island"
                if i == 0
                else None
            ),
        )

    ax.set_title(
        (
            f"(c) {len(components)} membrane "
            f"component(s)"
        ),
        fontweight="bold",
    )

    ax.legend(
        loc="lower right",
        fontsize=6,
    )

    # --------------------------------------------------------
    # PANEL D: ALL ACTUAL GAPS
    # --------------------------------------------------------

    ax = axes[
        3
    ]

    ax.imshow(
        image,
        cmap="gray",
    )

    draw_mask_contour(
        ax,
        gt_mask,
        color="lime",
        linewidth=1.5,
        label="GT OM",
    )

    for i, component in enumerate(
        components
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
            linewidth=2.5,
        )

    # --------------------------------------------------------
    # Draw every MST gap.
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

        gap_nm = gap[
            "distance_nm"
        ]

        # End points.
        ax.scatter(
            [
                point_a[
                    0
                ],
                point_b[
                    0
                ],
            ],
            [
                point_a[
                    1
                ],
                point_b[
                    1
                ],
            ],
            s=40,
            color="white",
            edgecolor="black",
            linewidth=0.8,
            zorder=10,
        )

        # Gap line.
        ax.plot(
            [
                point_a[
                    0
                ],
                point_b[
                    0
                ],
            ],
            [
                point_a[
                    1
                ],
                point_b[
                    1
                ],
            ],
            color="white",
            linewidth=2.5,
            linestyle="--",
            zorder=9,
        )

        midpoint_x = (
            point_a[
                0
            ]
            +
            point_b[
                0
            ]
        ) / 2.0

        midpoint_y = (
            point_a[
                1
            ]
            +
            point_b[
                1
            ]
        ) / 2.0

        ax.annotate(
            (
                f"G{gap_number}: "
                f"{gap_nm:.1f} nm"
            ),
            xy=(
                midpoint_x,
                midpoint_y,
            ),
            xytext=(
                5,
                -18
                -
                (
                    gap_number
                    % 2
                )
                * 12,
            ),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
            color="white",
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="black",
                edgecolor="white",
                alpha=0.75,
            ),
        )

    ax.set_title(
        (
            f"(d) Continuity: "
            f"{len(gaps)} gap(s)"
        ),
        fontweight="bold",
    )

    # --------------------------------------------------------
    # Same view for all panels.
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
    # Summary title.
    # --------------------------------------------------------

    if gaps:

        longest = max(
            gap[
                "distance_nm"
            ]
            for gap in gaps
        )

        title = (
            f"YOLOv11 OM continuity: "
            f"{len(components)} components, "
            f"{len(gaps)} gaps, "
            f"longest gap = {longest:.1f} nm"
        )

    else:

        title = (
            "YOLOv11 OM continuity: "
            "continuous prediction (0 gaps)"
        )

    fig.suptitle(
        title,
        fontsize=13,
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

    png_file = (
        OUTPUT_DIR
        / "12_YOLOv11_selected_continuity_all_gaps.png"
    )

    pdf_file = (
        OUTPUT_DIR
        / "12_YOLOv11_selected_continuity_all_gaps.pdf"
    )

    fig.savefig(
        png_file,
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        pdf_file,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )

    return (
        png_file,
        pdf_file,
        image_path,
    )


# ============================================================
# SAVE NUMERICAL RESULTS
# ============================================================

def save_results(
    results,
):

    rows = []

    for result in results:

        gaps = result[
            "gaps"
        ]

        row = {
            "model":
                MODEL,

            "resolution":
                RESOLUTION,

            "class":
                TARGET_CLASS_NAME,

            "image_id":
                result[
                    "image_id"
                ],

            "annotation_id":
                result[
                    "annotation"
                ][
                    "id"
                ],

            "touches_edge":
                result[
                    "touches_edge"
                ],

            "prediction_score":
                result[
                    "prediction"
                ][
                    "score"
                ],

            "boundary_iou":
                result[
                    "prediction"
                ][
                    "biou"
                ],

            "raw_prediction_components":
                len(
                    result[
                        "all_components"
                    ]
                ),

            "membrane_components":
                len(
                    result[
                        "membrane_components"
                    ]
                ),

            "ignored_components":
                len(
                    result[
                        "ignored_components"
                    ]
                ),

            "number_of_gaps":
                len(
                    gaps
                ),

            "total_gap_distance_nm":
                result[
                    "total_gap_distance_nm"
                ],

            "longest_gap_distance_nm":
                result[
                    "longest_gap_distance_nm"
                ],

            "mean_gap_distance_nm":
                result[
                    "mean_gap_distance_nm"
                ],
        }

        # Individual gap distances.
        for i, gap in enumerate(
            gaps,
            start=1,
        ):

            row[
                f"gap_{i}_distance_nm"
            ] = gap[
                "distance_nm"
            ]

        rows.append(
            row
        )

    csv_file = (
        OUTPUT_DIR
        / "12_YOLOv11_selected_continuity_all_gaps.csv"
    )

    pd.DataFrame(
        rows
    ).to_csv(
        csv_file,
        index=False,
    )

    return csv_file


# ============================================================
# MAIN
# ============================================================

def main():

    gt_file = find_gt()
    prediction_file = find_predictions()

    print(
        "\n========================================"
    )

    print(
        "SELECTED IMAGE CONTINUITY ANALYSIS"
    )

    print(
        "========================================"
    )

    print(
        "\nGT:"
    )

    print(
        gt_file
    )

    print(
        "\nPredictions:"
    )

    print(
        prediction_file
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

    # --------------------------------------------------------
    # Analyze every OM in the selected image.
    # --------------------------------------------------------

    results = analyze_selected_image(
        coco,
        prepared,
    )

    # --------------------------------------------------------
    # Save numerical results for ALL OM instances.
    # --------------------------------------------------------

    csv_file = save_results(
        results
    )

    # --------------------------------------------------------
    # Choose an actual discontinuous cell for visualization.
    # No fixed number of gaps is required.
    # --------------------------------------------------------

    example = select_example(
        results
    )

    print(
        "\n========================================"
    )

    print(
        "CELL SELECTED FOR FIGURE"
    )

    print(
        "========================================"
    )

    print(
        f"\nAnnotation ID: "
        f"{example['annotation']['id']}"
    )

    print(
        f"Touches edge: "
        f"{example['touches_edge']}"
    )

    print(
        f"Membrane components: "
        f"{len(example['membrane_components'])}"
    )

    print(
        f"Number of gaps: "
        f"{len(example['gaps'])}"
    )

    if example[
        "gaps"
    ]:

        print(
            "\nActual gap distances:"
        )

        for i, gap in enumerate(
            example[
                "gaps"
            ],
            start=1,
        ):

            print(
                f"  Gap {i}: "
                f"{gap['distance_nm']:.2f} nm"
            )

    (
        png_file,
        pdf_file,
        image_path,
    ) = make_figure(
        example,
        coco,
    )

    print(
        "\n========================================"
    )

    print(
        "SAVED"
    )

    print(
        "========================================"
    )

    if image_path is not None:

        print(
            "\nOriginal image:"
        )

        print(
            image_path
        )

    print(
        "\nFigure PNG:"
    )

    print(
        png_file
    )

    print(
        "\nFigure PDF:"
    )

    print(
        pdf_file
    )

    print(
        "\nNumerical results:"
    )

    print(
        csv_file
    )


if __name__ == "__main__":
    main()