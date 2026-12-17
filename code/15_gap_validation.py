"""TileBac 15. Test published tables and geometry. Optionally audit a full replay."""

import argparse
import csv
import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from pycocotools.mask import decode
from shapely.geometry import LineString, Point, box
from shapely.ops import substring

spec = importlib.util.spec_from_file_location(
    "gap_analysis", Path(__file__).with_name("14_gap_length.py")
)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
Ring = core.Ring
intervals = core.intervals
match = core.match
stable = core.stable
write = core.write
overlaps = core.overlaps
zone = core.zone
visible = core.visible
length = core.length
evaluate = core.evaluate
covered = core.covered
locate = core.locate
frame_position = core.frame_position
dense_check = core.dense_check

ROOT = Path(__file__).resolve().parents[1]
TABLES = {
    "measurements": "14_gap_measurements",
    "review": "14_gap_review_all20",
    "long_intervals": "14_long_intervals",
    "perimeter": "14_perimeter",
    "severity_summary": "14_severity_summary",
    "continuity": "14_continuity_by_medium",
    "phantoms": "15_gap_validation_phantoms",
}


def released(name):
    return ROOT / "results" / (TABLES[Path(name).stem] + ".csv")


# Circular controls and independent GEOS checks


def phantom():
    trials = []
    for radius in (40, 80, 120):
        for length in (6, 12, 24, 40):
            for angle in (0, 17, 49, 91, 147, 301):
                a = math.radians(angle)
                t = np.arange(1440) * np.pi / 720
                p = 150.5 + radius * np.column_stack((np.cos(t), np.sin(t)))
                r = Ring(p)
                yy, xx = np.mgrid[:301, :301] - 150
                selected = abs(np.hypot(xx, yy) - radius) <= 1.5
                u = (np.arctan2(yy, xx) - a + np.pi) % (2 * np.pi) - np.pi
                selected &= (abs(u) > length / (2 * radius)) & (abs(u) < np.pi - 0.45)
                n, labels = cv2.connectedComponents(
                    selected.astype("uint8"), connectivity=8
                )
                out = intervals(r, labels)
                near = [
                    g
                    for g in out
                    if g["screening"] == "pass"
                    and np.linalg.norm(
                        r.xy(g["s1"] + g["arc_px"] / 2) - r.xy(a * r.L / (2 * np.pi))
                    )
                    < 3
                ]
                chord = 2 * radius * math.sin(length / (2 * radius))
                g = near[0] if len(near) == 1 else {}
                trials.append(
                    dict(
                        radius=radius,
                        angle=angle,
                        true_arc=length,
                        true_chord=chord,
                        found=bool(g),
                        chord_error=g.get("chord_px", math.nan) - chord,
                        arc_error=g.get("arc_px", math.nan) - length,
                    )
                )
    return trials


def check(src, dest):
    data = json.loads((Path(src) / "gt_1024.json").read_bytes())
    lines = {
        a["id"]: LineString(
            np.array(a["segmentation"][0] + a["segmentation"][0][:2]).reshape(-1, 2)
        )
        for a in data["annotations"]
    }
    errors = []
    for row in csv.DictReader((dest / "intervals.csv").open()):
        if row["screening"] != "pass":
            continue
        l = lines[int(row["annotation_id"])]
        a, b = [Point(float(row["x" + k]), float(row["y" + k])) for k in "12"]
        s, t = l.project(a), l.project(b)
        arc = (
            substring(l, s, t).length
            if s < t
            else substring(l, s, l.length).length + substring(l, 0, t).length
        )
        errors.append(
            [
                abs(a.distance(b) - float(row["chord_px"])),
                abs(arc - float(row["arc_px"])),
                abs(
                    l.interpolate(s).distance(l.interpolate(t))
                    - float(row["ref_chord_px"])
                ),
            ]
        )
        assert float(row["arc_px"]) + 1e-7 >= float(row["ref_chord_px"])
    print("GEOS checks", len(errors), "max differences", np.max(errors, axis=0))
    assert np.max(errors) < 1e-6
    trials = phantom()
    write(dest / "phantoms.csv", trials)
    print("Circle trials located", sum(t["found"] for t in trials), len(trials))
    for metric in ["chord_error", "arc_error"]:
        err = np.array([t[metric] for t in trials if t["found"]])
        print(
            metric,
            "bias",
            err.mean(),
            "mean absolute",
            abs(err).mean(),
            "median absolute",
            np.median(abs(err)),
            "max absolute",
            abs(err).max(),
        )


# Original mask membership and non-overlap


def verify_masks(source, output):
    rows = list(csv.DictReader((output / "measurements.csv").open()))
    assert len(rows) == 13 and len({r["annotation_id"] for r in rows}) == 9
    assert Counter(r["model"] for r in rows) == {"YOLO26": 5, "YOLOv11": 8}
    gt = json.loads((source / "gt_1024.json").read_bytes())
    seq = {a["id"]: a["segmentation"][0] for a in gt["annotations"]}
    pred = {
        m: json.loads((source / (m + "_1024_test.json")).read_bytes())
        for m in ("YOLO26", "YOLOv11")
    }
    seen = []
    for r in rows:
        item = pred[r["model"]][int(r["prediction_index"])]
        assert (
            item["image_id"] == int(r["image_id"])
            and item["category_id"] == 2
            and item["score"] >= 0.5
        )
        lab = cv2.connectedComponents(decode(item["segmentation"]), connectivity=8)[1]
        pts = [(float(r["x" + k]), float(r["y" + k])) for k in "12"]
        ids = {lab[int(y), int(x)] for x, y in pts}
        assert len(ids) == 2 and 0 not in ids
        assert r["stable8"] == r["stable16"] == "True"
        assert (
            min(float(r["chord_px"]), float(r["arc_px"])) >= 5
            and float(r["edge_px"]) > 12
        )
        aid = int(r["annotation_id"])
        coords = seq[aid]
        line = LineString(np.array(coords + coords[:2]).reshape(-1, 2))
        s, t = [line.project(Point(p)) for p in pts]
        assert math.isclose((t - s) % line.length, float(r["arc_px"]), abs_tol=1e-7)
        for other, start, stop in seen:
            if aid == other:
                assert not (
                    (s - start) % line.length < (stop - start) % line.length
                    or (start - s) % line.length < (t - s) % line.length
                )
        seen.append((aid, s, t))
    print(
        "PASS all 13 observed tip pairs lie on distinct connected components of their source predictions. No within-annotation interval overlap."
    )


# Independent perimeter clipping and axis intersections


def verify_locations(src, dest):
    def rows(name):
        with (dest / name).open() as f:
            return list(csv.DictReader(f))

    lines = {}
    for a in json.loads((src / "gt_1024.json").read_bytes())["annotations"]:
        if a["category_id"] == 2:
            p = a["segmentation"][0]
            lines[a["id"]] = LineString(np.array(p + p[:2]).reshape(-1, 2))
    frame = box(5, 5, 1019, 1019)

    def measure(l):
        return l.intersection(frame).difference(frame.boundary).length

    obs = {k: measure(l) for k, l in lines.items()}
    diffs = [
        abs(obs[int(r["annotation_id"])] - float(r["observable_perimeter_px"]))
        for r in rows("perimeter.csv")
    ]
    print("Max absolute perimeter difference in px", max(diffs))
    assert len(diffs) == 285 and max(diffs) < 1e-6
    pole_errors = []
    frame_errors = []
    for r in rows("measurements.csv"):
        k = int(r["annotation_id"])
        line = lines[k]
        cut = line.intersection(frame)
        pieces = list(getattr(cut, "geoms", [cut]))
        pt = min(
            (q for piece in pieces for q in piece.coords),
            key=lambda v: (round(v[1], 8), round(v[0], 8)),
        )
        origin = line.project(Point(pt))
        s = line.project(Point(float(r["mid_x_px"]), float(r["mid_y_px"])))
        # In screen coordinates a positive Cartesian signed area is clockwise.
        from shapely.geometry import LinearRing

        forward = 1 if LinearRing(line.coords).is_ccw else -1
        pos = (
            forward
            * (measure(substring(line, 0, s)) - measure(substring(line, 0, origin)))
            / obs[k]
        ) % 1
        err = abs(pos - float(r["observable_arc_pos"]))
        frame_errors.append(min(err, 1 - err))
        if not r["pole_arc_fraction"]:
            continue
        # Independent dense outline sampling and GEOS intersections.
        from shapely import get_coordinates, line_interpolate_point

        p = get_coordinates(
            line_interpolate_point(line, np.arange(16384) / 16384, normalized=True)
        )
        center = p.mean(axis=0)
        axis = np.linalg.svd(p - center, full_matrices=False)[2][0]
        cuts = line.intersection(
            LineString([center - 2000 * axis, center + 2000 * axis])
        )
        assert len(cuts.geoms) == 2
        a, b = sorted(line.project(q) for q in cuts.geoms)
        side = (b - a) if a <= s <= b else line.length - (b - a)
        dist = min(min(abs(s - x), line.length - abs(s - x)) for x in (a, b))
        pole_errors.append(abs(dist / side - float(r["pole_arc_fraction"])))
    print(
        "Max frame and pole coordinate deviations", max(frame_errors), max(pole_errors)
    )
    assert (
        len(frame_errors) == 13
        and len(pole_errors) == 7
        and max(frame_errors) < 1e-6
        and max(pole_errors) < 1e-5
    )


# Regression tests runnable without test images


def straight():
    r = Ring([[50.5, 20.5], [90.5, 20.5], [90.5, 70.5], [10.5, 70.5], [10.5, 20.5]])
    m = np.zeros((100, 100), int)
    m[20, 20:45] = 1
    m[20, 57:80] = 2
    return r, m


def test_wrap_and_exact_straight():
    r, m = straight()
    (g,) = [g for g in intervals(r, m) if g["screening"] == "pass"]
    assert g["s1"] > g["s2"]
    assert g["chord_px"] == g["ref_chord_px"] == g["arc_px"] == 13


def test_corner():
    r = Ring([[20.5, 20.5], [80.5, 20.5], [80.5, 80.5], [20.5, 80.5]])
    m = np.zeros((100, 100), int)
    m[20, 32:75] = 1
    m[28:52, 80] = 2
    (g,) = [g for g in intervals(r, m) if g["screening"] == "pass"]
    assert g["chord_px"] == 10 and g["arc_px"] == 14


def test_closed_ring_no_extra_bridges():
    r, m = straight()
    m[70, 25:70] = 3
    out = intervals(r, m)
    assert len(out) == 3 and sum(g["arc_px"] for g in out) < r.L


def test_single_or_missing():
    r, m = straight()
    assert not intervals(r, m * 0)
    assert not intervals(r, (m > 0).astype(int))


def test_off_reference_chord():
    r, m = straight()
    m[25] = m[20] * (m[20] == 1)
    m[20, :45] = 0
    (g,) = [g for g in intervals(r, m) if g["screening"] == "pass"]
    assert abs(g["chord_px"] - math.hypot(13, 5)) < 1e-7
    assert g["arc_px"] == 13


def test_border():
    r, m = straight()
    assert (
        "edge"
        in intervals(Ring(r.p - [0, 16]), np.roll(m, -16, axis=0))[0]["screening"]
    )


def test_short_flank():
    r, m = straight()
    m[20, 20:44] = 0
    assert all("weak_flank" in g["screening"] for g in intervals(r, m))


def test_nearby_islands_and_8_connectivity():
    gt = np.zeros((120, 120), np.uint8)
    gt[20:91, 20:91] = 1
    p = np.zeros_like(gt)
    p[20, 20:40] = 1
    p[21, 40:51] = 1
    p[20, 60:75] = 1
    p[50, 50] = 1
    lab, _, n, _ = match(gt, [p])
    assert lab.max() == 2 and n == 3 and lab[50, 50] == 0
    assert match(gt, [])[0].max() == 0


def test_reverse_order():
    r, m = straight()
    vals = lambda r: sorted(g["arc_px"] for g in intervals(r, m))
    assert np.allclose(vals(r), vals(Ring(r.p[::-1])))


def test_sensitivity():
    r, m = straight()
    (g,) = [o for o in intervals(r, m) if o["screening"] == "pass"]
    assert not stable(r, g, [dict(g, screening="long")])
    assert stable(r, g, [g]) and not stable(r, g, [])
    assert not stable(r, g, [dict(g, s1=g["s1"] + 3)])


def test_analytic_circle():
    theta = np.arange(4096) * 2 * np.pi / 4096
    r = Ring(80 * np.column_stack([np.cos(theta), np.sin(theta)]) + 130)
    assert abs(r.L - 2 * 80 * np.pi) < 0.001
    assert abs(math.dist(r.xy(0.0), r.xy(r.L / 4)) - 80 * 2**0.5) < 1e-6


def test_raster_gap_recovery():
    rows = phantom()
    assert len(rows) == 72
    assert sum(x["found"] for x in rows) >= 65
    assert np.median([abs(x["arc_error"]) for x in rows if x["found"]]) < 2


def test_wraparound_overlap():
    assert overlaps(97, 4, 1, 5, 100)
    assert overlaps(94, 99, 97, 4, 100)
    assert overlaps(99, 6, 95, 1, 100)
    assert overlaps(10, 50, 20, 23, 100)
    assert not overlaps(95, 4, 4, 12, 100)
    assert not overlaps(95, 4, 5, 80, 100)
    assert not overlaps(3, 3, 2, 6, 100)


def test_projected_zones():
    r = Ring([[20, 20], [120, 20], [120, 60], [20, 60]])
    assert zone(r, 5, 10)[0] == "end"
    assert zone(r, 40, 20)[0] == "middle"
    assert zone(r, r.L - 4, 8)[0] == "end"
    assert zone(Ring(r.p - [15, 0]), 40, 20)[0] == "clipped_unknown"
    assert zone(Ring(r.p[:, ::-1]), 40, 20)[0] == "middle"


def test_release_summaries():
    def table(name):
        with released(name).open() as f:
            return list(csv.DictReader(f))

    rows = table("measurements.csv")
    assert len(rows) == 13 and len(table("review.csv")) == 20
    assert [sum(int(x["SAM3_path_" + str(k)]) for x in rows) for k in [8, 12, 16]] == [
        12,
        12,
        13,
    ]
    assert [
        sum(x["zone_v21"] == z for x in rows)
        for z in ["end", "middle", "clipped_unknown"]
    ] == [4, 4, 5]
    assert all(
        abs(float(r[k + "_nm"]) - 4.256 * float(r[k + "_px"])) <= 0.00501
        for r in rows
        for k in ["arc", "ref_chord", "chord"]
    )
    assert all(0.5 <= float(x["yolo_score"]) <= 1 for x in rows)
    (exception,) = [x for x in rows if x["SAM3_path_12"] == "0"]
    assert (
        exception["key"] == "YOLOv11-75-1"
        and exception["other_yolo_mask_pixels"] == "14"
    )
    assert exception["U-Net_path_12"] == exception["Detectron2_path_12"] == "1"
    long = table("long_intervals.csv")
    assert len(long) == 18 and all(
        float(x["arc_px"]) > 50 and x["screening"] == "long" for x in long
    )
    assert sum(int(x["total"]) for x in table("continuity.csv")) == 285


def ellipse(a=100, b=50, n=4096):
    t = np.arange(n) * 2 * np.pi / n
    return Ring(np.c_[a * np.cos(t), b * np.sin(t)] + 300)


def test_circle_known_third_covered():
    r = ellipse(b=100)
    # Radius-R disk centered on a radius-R circle subtends 120 degrees.
    _, pct = evaluate(r, visible(r), np.array([[400.0, 300.0]]), (100.0,))
    assert abs(pct[0] - 200 / 3) < 0.0001
    assert locate(r, visible(r), 0)["location_status"] == "round_ambiguous"


def test_ellipse_half_covered():
    r = ellipse()
    # Disk centered at the major tip through both minor tips contains exactly one side.
    miss, pct = evaluate(
        r, visible(r), np.array([[400.0, 300.0]]), (math.hypot(100, 50),)
    )
    assert abs(pct[0] - 50) < 1e-7
    assert abs(miss[0] - r.L / 2) < 1e-6


def test_clipped_straight_and_border():
    r = Ring([[0, 10], [105, 10], [105, 110], [0, 110]])
    v = visible(r)
    assert abs(length(v) - 300) < 1e-9
    # Three disks centered at the center of each visible edge span 60 of 300 px.
    pts = np.array([[55.0, 10], [105.0, 60], [55.0, 110]])
    assert abs(evaluate(r, v, pts, (10,))[1][0] - 80) < 1e-8
    assert locate(r, v, 55)["location_status"] == "clipped_unknown"
    assert abs(frame_position(r, v, 55) - 1 / 6) < 1e-9
    assert frame_position(r, v, 2) == ""
    edge = Ring([[5, 5], [105, 5], [105, 105], [5, 105]])
    assert abs(length(visible(edge)) - 200) < 1e-8


def test_no_denominator_or_unmatched():
    r = Ring([[0, 0], [4, 0], [4, 4], [0, 4]])
    assert evaluate(r, visible(r), np.empty((0, 2))) is None
    r = ellipse()
    assert np.allclose(evaluate(r, visible(r), np.empty((0, 2)))[1], 100)


def test_interval_union():
    r = Ring([[20, 20], [120, 20], [120, 120], [20, 120]])
    pts = np.array([[60.0, 20], [70.0, 20], [60.0, 20]])
    assert abs(covered(r, visible(r), pts, (10,))[0] - 30) < 1e-9
    assert np.allclose(evaluate(r, visible(r), pts)[1], dense_check(r, visible(r), pts))


def test_pole_and_equator():
    r = ellipse()
    for t, truth in [
        (0, 0),
        (0.125, 0.25),
        (0.25, 0.5),
        (0.375, 0.25),
        (0.5, 0),
        (0.75, 0.5),
        (0.9375, 0.125),
    ]:
        a = locate(r, visible(r), t * r.L)
        assert abs(a["pole_arc_fraction"] - truth) < 1e-7
        assert abs(a["pole_over_perimeter"] - truth / 2) < 1e-7
        assert abs(a["observable_arc_pos"] - ((t + 0.25) % 1)) < 1e-7


def test_frame_coordinate_reversal_and_roll():
    p = np.array([[0, 15], [80, 15], [80, 55], [0, 55]])
    for q in [p, np.roll(p, 2, axis=0), p[::-1]]:
        r = Ring(q)
        s, _ = r.project(np.array([[80.0, 35.0]]))
        assert abs(frame_position(r, visible(r), s[0]) - 0.5) < 1e-9


def test_rotated_ellipse():
    r = ellipse(n=720)
    point = r.xy(0.19 * r.L)
    for angle in [0.5, 1.57, 2.3]:
        co, si = math.cos(angle), math.sin(angle)
        rot = np.array([[co, si], [-si, co]])
        q = Ring((np.roll(r.p[::-1], 122, axis=0) - 300) @ rot + 300)
        s, _ = q.project(((point - 300) @ rot + 300)[None, :])
        assert abs(locate(q, visible(q), s[0])["pole_arc_fraction"] - 0.38) < 1e-7


def test_near_round():
    r = ellipse(109, 100)
    a = locate(r, visible(r), 0.15 * r.L)
    assert a["location_status"] == "round_ambiguous" and a["pole_arc_fraction"] == ""


def test_285_references_and_dense_agreement():
    records = list(csv.DictReader(released("perimeter.csv").open()))
    assert (
        len({(r["model"], r["annotation_id"]) for r in records}) == len(records) == 285
    )
    for r in records:
        a, b, c = [float(r["missing_pct_" + k]) for k in ["8", "12", "16"]]
        assert 0 <= c <= b + 1e-8 and b <= a + 1e-8 and a <= 100 + 1e-8
        if r["components"] == "0":
            assert math.isclose(b, 100)
        for k in ["8", "12", "16"]:
            assert abs(float(r["check_pct_" + k]) - float(r["missing_pct_" + k])) < 0.2


def test_gap_locations():
    rows = list(csv.DictReader(released("measurements.csv").open()))
    assert len(rows) == 13
    for a in rows:
        assert 0 <= float(a["observable_arc_pos"]) < 1
        if a["location_status"] == "eligible":
            assert 0 <= float(a["pole_arc_fraction"]) <= 0.50000001
        else:
            assert a["pole_arc_fraction"] == ""
        if a["annotation_id"] == "106":
            assert a["location_status"] == "round_ambiguous"


# Portable CSV comparison


def csv_matches(original_path, replay_path):
    """Allow rounding drift in measured values, preserving schema and discrete data."""

    def load(path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.reader(stream, strict=True))

    try:
        expected, actual = load(original_path), load(replay_path)
    except csv.Error:
        return False
    if (
        not expected
        or not expected[0]
        or len(expected) != len(actual)
        or expected[0] != actual[0]
    ):
        return False
    header = expected[0]
    for left, right in zip(expected[1:], actual[1:]):
        if len(left) != len(header) or len(right) != len(header):
            return False
        for field, a, b in zip(header, left, right):
            if a == b:
                continue
            # IDs, class names, flags, counts and other categorical fields are exact.
            if (
                field
                in {
                    "key",
                    "model",
                    "file",
                    "medium",
                    "status",
                    "zone",
                    "zone_v21",
                    "projected_zone",
                    "location_status",
                    "review",
                    "screening",
                    "offset_flag",
                    "stable8",
                    "stable16",
                    "frame_touch",
                    "found",
                    "image_id",
                    "annotation_id",
                    "prediction_index",
                    "left",
                    "right",
                    "components",
                    "other_yolo_mask_pixels",
                    "no_match",
                    "no_associated",
                    "total",
                    "eligible",
                    "clipped",
                    "continuous",
                }
                or "_path_" in field
            ):
                return False
            try:
                x, y = float(a), float(b)
            except ValueError:
                return False
            if not (
                math.isfinite(x)
                and math.isfinite(y)
                and math.isclose(x, y, rel_tol=1e-11, abs_tol=1e-10)
            ):
                return False
    return True


def test_csv_rounding(tmp_path):
    a, b = tmp_path / "original.csv", tmp_path / "replay.csv"
    a.write_text("arc_px,fraction\n49.84,0\n")
    b.write_text(f"arc_px,fraction\n{math.nextafter(49.84, math.inf)},1e-12\n")
    assert csv_matches(a, b)
    b.write_text("arc_px,fraction\n49.841,0\n")
    assert not csv_matches(a, b)


def test_csv_schema_and_discrete_fields(tmp_path):
    a, b = tmp_path / "original.csv", tmp_path / "replay.csv"
    original = "annotation_id,zone,arc_px\n75,end,49.84\n"
    a.write_text(original)
    for changed in (
        "",
        original.replace("75,", "075,"),
        original.replace("end", "middle"),
        original.replace("arc_px", "arc_nm"),
        original + "76,end,12\n",
        original.replace(",49.84", ""),
        original.replace("49.84", "nan"),
        original.replace("49.84", ""),
    ):
        b.write_text(changed)
        assert not csv_matches(a, b)


def main():
    import pytest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run",
        type=Path,
        nargs="?",
        help="If provided, verify script 14 outputs against source masks and release CSVs.",
    )
    work = parser.parse_args().run
    status = pytest.main(
        ["-q", "-p", "no:cacheprovider", str(Path(__file__).resolve())]
    )
    if status:
        sys.exit(status)
    if work is None:
        return
    data = work / "data"
    dest = work / "tables"
    core.verify_inputs(data)
    check(data, dest)
    verify_masks(data, dest)
    verify_locations(data, dest)
    for name in TABLES:
        if not csv_matches(released(name), dest / (name + ".csv")):
            raise ValueError("CSV differs from release: " + name)
    print("All seven published CSVs reproduced.")


if __name__ == "__main__":
    main()
