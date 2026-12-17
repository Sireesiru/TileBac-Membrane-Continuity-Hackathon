# Lifafa | TileBac outer membrane measurements

This extension follows the [TileBac continuity benchmark](https://github.com/Sireesiru/TileBac-Membrane-Continuity-Hackathon/tree/0c31dc2edc0959ba440331ce800de4b5ffb21dbe). It measures the lengths and locations of interruptions in predicted outer membranes (OMs) and the fraction of the annotated outline without nearby prediction support. A gap in a prediction cannot establish a physical membrane break.

## Inspect the results

Download the HTML files and open them locally in a browser. Both work offline with embedded examples. GitHub's file preview cannot run the viewers.

| File | What to try |
|---|---|
| [Gap review](interactive/Lifafa-Gap-Review.html) | Pick an interval, open the full tile, compare the straight line with the reference path, then switch to Missing percentage. |
| [Envelope showcase](interactive/Lifafa-Envelope-Showcase.html) | Explore three previously computed examples of inner-to-outer membrane spacing, curvature and withheld readings. This separate v1.9 demonstration uses different images and units. |

![Model coverage across the 13 intervals](results/figures/fig2_gap_measurements.png)

## Findings

The 1024 px benchmark contains 57 annotated OMs across 52 test tiles. At each reference we selected the highest boundary-IoU prediction of the same class with score at least 0.5 and retained the 8-connected components associated with the reference, following the team's baseline.

**Gap length.** Among 25 fragmented YOLO predictions across 17 OM annotations, we selected 13 short intervals on nine OMs. Median predicted tip separation was 16.28 px (69.3 nm). The median chord and arc between their projections on the annotated contour were both 16.20 px (68.9 nm). Only the reference chord and arc share the same endpoints. Conversion uses 4.256 nm per 1024-grid pixel, following [script 11](https://github.com/Sireesiru/TileBac-Membrane-Continuity-Hackathon/blob/0c31dc2edc0959ba440331ce800de4b5ffb21dbe/code/11_boundary_continuity.py).

**Selection.** Project associated prediction pixels onto the reference polygon in cyclic order. Find unsupported runs with distinct endpoint components. At a 12 px support radius, 72 runs were at least 2 px long. Twenty passed the short-arc, flank and frame checks. One was unstable across 8 and 16 px. Further exploratory exclusions removed two near the frame, three with either length below 5 px and one overlapping interval. Eighteen longer intervals failed only the 50 px upper arc limit. Five selected intervals have a tip more than 5 px away from the outline. Results are descriptive. Repeated intervals on one OM are related observations.

**Model comparison.** A single connected rim path must reach both sides within a corridor around the reference. SAM3 bridged 12 of 13 intervals at both 8 and 12 px and 13 at 16 px. U-Net and Detectron2 each bridged six at 12 px. YOLOv11-75-1 is sensitive to this choice. Another YOLO mask contributes pixels there. The score in the viewer is for the detected object. It does not measure confidence in a gap.

**Coverage.** We removed the 5 px frame strip from the reference and predicted rim. We measured the continuous length of the remaining reference outside the union of disks around the predicted rim pixel centers. A missing prediction or one with no associated component contributes 100% missing. At 12 px, mean uncovered percentages across the same 57 annotations were 9.28% for YOLO26, 10.40% for YOLOv11, 14.16% for U-Net, 24.13% for Detectron2 and 5.92% for SAM3. A large tolerance can cover short interruptions. This measure includes localization errors and cannot quantify biological loss.

**Location.** All 13 intervals have a frame-relative midpoint coordinate measured clockwise along the visible outline from the highest point, breaking ties to the left. Seven also have a normalized distance to the nearer principal-axis tip along their side (0 at the tip, 0.5 halfway along the side). Three fall in the projected outer fifths and four in the middle. We withheld pole values for five intervals on clipped outlines and one on a nearly round outline. Use the current zone field. The legacy zone_v21 field is retained for comparison.

## Published tables

| Table | Unit of observation |
|---|---|
| [Gap measurements](results/14_gap_measurements.csv) | 13 selected intervals with coordinates, lengths, cross-model paths and locations |
| [Review decisions](results/14_gap_review_all20.csv) | 20 short candidates, including exclusion reasons |
| [Long intervals](results/14_long_intervals.csv) | 18 candidates excluded solely for length at the first screen |
| [Perimeter](results/14_perimeter.csv) | All 285 pairs of model and reference OM. Use this for whole-outline statistics. |
| [Severity summary](results/14_severity_summary.csv) | Model means, medians, matched-only and pooled estimates at 8, 12 and 16 px |
| [Continuity by medium](results/14_continuity_by_medium.csv) | Team baseline by model for 47 R2A and 10 MOPS-glucose OMs |
| [Synthetic validation](results/15_gap_validation_phantoms.csv) | 72 circular targets with known lengths |

The two media are unevenly represented. These comparisons cannot establish a causal effect of glucose. The screening and position rules were explored on previously inspected data. An independent expert review and new acquisitions would be needed for biological validation.

## Run the checks

Use 64-bit Python 3.11 in a fresh environment. From the repository root on Windows run the following. The first four commands work without the large input package.

~~~powershell
py -3.11 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
& $python code/15_gap_validation.py
~~~

For full regeneration, use the team's original TileBac_Hackathon_Package.tar.gz containing the saved predictions. The public test images alone are insufficient. The extension expects the pinned 1024 export and performs no network requests, training or GPU inference. The archive and weights are excluded here. Run these commands in the same terminal, using a fresh replay directory outside the checkout.

~~~powershell
& $python code/14_gap_length.py ../replay --archive "$HOME\Downloads\TileBac_Hackathon_Package.tar.gz"
& $python code/15_gap_validation.py ../replay
& $python code/16_gap_viewer.py ../replay
~~~

If the 59 verified files are already in ../replay/data, omit the --archive option and its argument. Script 14 computes the measurements and overlays. Script 15 runs the regression suite, audits geometry, mask membership, clipping and position, and compares seven CSVs against the release. Headers, labels, IDs and counts must match exactly. Floating-point measurements allow small rounding differences (relative tolerance 1e-11, absolute tolerance 1e-10). Script 16 rebuilds the gap HTML and four PNG figures. The earlier envelope viewer is a standalone reference demonstration. The extension leaves scripts 11–13 unchanged. Use normal Python with assertions enabled.

Synthetic controls recovered 72 of 72 targeted openings. Mean absolute errors were 0.506 px for the straight distance and 0.441 px for the arc. These validate geometry under controlled conditions. The maximum disagreement between the analytic coverage calculation and a separate dense numerical check was 0.081 percentage points across 855 comparisons.

## Credits

TileBac images, reference annotations, model predictions and continuity baseline were supplied by the TileBac team. [Benchmark data](https://huggingface.co/datasets/LynnMass/tilebac-ULDM-benchmark-dataset) by LynnMass, BCET Montage, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The gap study uses the 1024 COCO export v8. The envelope examples use the earlier separate native-tile study. Figures include crops, enlargement and overlays. See the [TileBac study](https://doi.org/10.64898/2026.06.08.731030). The Lifafa extension adds ordered measurements, coverage, positions, comparisons and interactive review. OpenAI Codex assisted with implementation and testing. Google Gemini assisted with code review. The original benchmark and previous envelope work are distinct from the v2.2 extension. Third-party software retains its own terms.
