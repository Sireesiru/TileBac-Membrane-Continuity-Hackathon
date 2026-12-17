"""TileBac 16. Build the self-contained gap reviewer and four figures."""

import argparse
import base64
import csv
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image


def figures(src, dest):
    fig = None
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    dest.mkdir(exist_ok=True, parents=True)

    def rows(name):
        return list(csv.DictReader((src / (name + ".csv")).open()))

    def text(x, y, s, size=13, b=False, align="left", grey=False):
        fig.text(
            x,
            y,
            s,
            fontsize=size,
            ha=align,
            va="center",
            fontweight="bold" if b else "normal",
            color="#444" if grey else "#111",
        )

    def rule(y, l=0.04, r=0.96, w=0.7):
        fig.add_artist(
            Line2D([l, r], [y, y], color="#333", lw=w, transform=fig.transFigure)
        )

    def start(title, sub):
        nonlocal fig
        fig = plt.figure(figsize=(40 / 3, 7.5), facecolor="white")
        text(0.04, 0.933, title, 24, True)
        text(0.04, 0.87, sub, 14, grey=True)
        rule(0.825)

    def save(name, caption):
        rule(0.112)
        text(0.04, 0.077, caption, 11)
        text(
            0.04,
            0.034,
            "TileBac ULDM, LynnMass and the TileBac team. 1024 px test set. CC BY 4.0. Measurements and figures by Lifafa 2.2.",
            10,
            grey=True,
        )
        fig.savefig(dest / (name + ".png"), dpi=300)
        plt.close(fig)

    base = rows("continuity")
    start(
        "Outer membrane prediction continuity by medium",
        "One connected prediction counts as continuous. Each model was scored on the same 57 annotated outer membranes.",
    )
    ax = fig.add_axes([0.183, 0.23, 0.413, 0.502])
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.set_xlim(-3, 103)
    ax.set_ylim(-0.5, 4.5)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xticklabels([str(x) + "%" for x in range(0, 101, 20)])
    ax.grid(axis="x", color="#d4d4d4", lw=0.75)
    ax.set_axisbelow(True)
    ax.set_yticks([])
    ax.tick_params(length=0)
    text(0.04, 0.77, "Model", 14, True)
    text(0.19, 0.77, "Continuity rate", 14, True)
    for x, label, m in [(0.72, "R2A", "o"), (0.895, "MOPS-glucose", "s")]:
        text(x, 0.77, label, 13, True, "center")
        fig.add_artist(
            Line2D(
                [x - (0.037 if m == "o" else 0.09)],
                [0.77],
                marker=m,
                markerfacecolor="black" if m == "o" else "white",
                color="black",
                markersize=9,
                transform=fig.transFigure,
            )
        )
    for i in range(5):
        a, b = base[2 * i : 2 * i + 2]
        assert a["model"] == b["model"] and a["medium"] == "R2A"
        y = 4 - i
        h = 0.23 + 0.502 * (y + 0.5) / 5
        text(0.04, h, a["model"], 15, True)
        ax.plot(
            [float(a["percent"]), float(b["percent"])],
            [y + 0.085, y - 0.085],
            color="#777",
            lw=1.5,
        )
        for j, (r, x) in enumerate([(a, 0.72), (b, 0.895)]):
            ax.plot(
                float(r["percent"]),
                y + (0.085 if not j else -0.085),
                marker="so"[1 - j],
                ms=9,
                mec="black",
                mfc="white" if j else "black",
                mew=1.4,
            )
            text(
                x,
                h,
                f"{r['continuous']}/{r['total']}  ({float(r['percent']):.1f}%)",
                13,
                False,
                "center",
            )
    save(
        "fig1_continuity_by_medium",
        "The glucose subset contains only 10 annotations. These results describe model behavior and cannot establish an effect of growth medium.",
    )
    a = rows("measurements")
    assert len(a) == 13
    start(
        "SAM3 spans 12 of 13 selected YOLO gaps",
        "Each row is a gap in a predicted outer membrane. A SAM3 bridge requires a connected boundary path within 12 px of the reference.",
    )
    keys = ["YOLO26-81-3", "YOLO26-44-4", "YOLOv11-75-1", "YOLOv11-110-1"]
    for i, k in enumerate(keys):
        x = 0.04 + (i % 2) * 0.177
        y = 0.505 - (i // 2) * 0.316
        im = fig.add_axes([x, y, 0.1485, 0.264])
        im.imshow(Image.open(src / "images" / (k + ".png")), interpolation="nearest")
        im.axis("off")
        text(x + 0.074, y - 0.024, k, 11, True, "center")
    ax = fig.add_axes([0.521, 0.216, 0.308, 0.548])
    ax.set_ylim(12.6, -0.6)
    ax.set_xlim(0, 225)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.tick_params(length=0, labelsize=11.8)
    ax.set_yticks(range(13))
    ax.set_yticklabels([r["key"] for r in a])
    ax.grid(axis="x", color="#ddd")
    ax.set_axisbelow(True)
    ax.spines[["left", "bottom"]].set_visible(False)
    text(0.52, 0.79, "Reference arc (nm)", 12, True)
    text(0.865, 0.79, "Review flag", 12, True)
    for i, r in enumerate(a):
        v = 4.256 * float(r["arc_px"])
        h = 0.216 + 0.548 * (12.6 - i) / 13.2
        ax.barh(
            i,
            v,
            height=0.48,
            color="#222" if int(r["SAM3_path_12"]) else "#fff",
            edgecolor="#222",
        )
        ax.text(v + 3, i, f"{v:.1f}", va="center", size=10)
        text(
            0.865,
            h,
            "Extra mask"
            if int(r["other_yolo_mask_pixels"])
            else ("Tip offset" if r["offset_flag"] == "True" else "—"),
            11,
        )
    text(
        0.04,
        0.139,
        "Yellow line, tip distance. Pink line, reference arc. The open bar marks the one gap without a SAM3 bridge at 12 px.",
        11,
    )
    save(
        "fig2_gap_measurements",
        "The median arc was 68.9 nm. Five gaps have a tip offset above 5 px. Another YOLO mask enters the longest gap. Biological breaks remain unconfirmed.",
    )
    start(
        "Where the 13 selected prediction gaps fall",
        "Frame position starts at the topmost visible point. Pole position uses the nearer tip on the same side of an elongated outline.",
    )
    cols = [0.04, 0.263, 0.39, 0.492, 0.622, 0.723, 0.815, 0.96]

    def row(y, items, b=False):
        for j, (x, v) in enumerate(zip(cols, items)):
            text(x, y, v, 12.15, b, "left" if j == 0 else "right")

    row(
        0.785,
        [
            "Interval",
            "Tips (nm)",
            "Chord (nm)",
            "Arc (nm)",
            "Missing OM",
            "Frame",
            "Pole",
            "Zone",
        ],
        True,
    )
    rule(0.754, w=0.5)
    for i, r in enumerate(a):
        pole = r["pole_arc_fraction"]
        row(
            0.728 - 0.040 * i,
            [
                r["key"],
                *[
                    f"{float(r[k]) * 4.256:.1f}"
                    for k in ("chord_px", "ref_chord_px", "arc_px")
                ],
                f"{float(r['missing_pct_12']):.2f}%",
                f"{float(r['observable_arc_pos']):.3f}",
                f"{float(pole):.3f}" if pole else "—",
                {
                    "end": "End",
                    "middle": "Middle",
                    "clipped_unknown": "Clipped",
                    "round_ambiguous": "Near round",
                }[r["zone"]],
            ],
        )
    rule(0.22, w=0.6)
    text(
        0.04,
        0.186,
        "Pole position runs from 0 at a tip to 0.5 halfway along a side. Five gaps on clipped outlines and one on a near-round outline lack pole scores.",
        11.5,
    )
    text(
        0.04,
        0.142,
        "Missing OM is the uncovered share of the entire visible reference at 12 px. Gaps on the same prediction share that value.",
        11.5,
    )
    save(
        "fig3_gap_table_summary",
        "The tip distance uses prediction pixels. The chord and arc use the same projected reference endpoints. All lengths use 4.256 nm per pixel.",
    )
    stats = rows("severity_summary")
    start(
        "How much of the outer membrane did each model miss?",
        "Mean share of the visible reference perimeter without a predicted rim within 12 px. Each of the 57 annotations has equal weight.",
    )
    ax = fig.add_axes([0.173, 0.277, 0.40, 0.418])
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.set_xlim(0, 32)
    ax.set_ylim(-0.5, 4.5)
    ax.set_xticks(range(0, 31, 5))
    ax.set_xticklabels([f"{x}%" for x in range(0, 31, 5)])
    ax.grid(axis="x", color="#ddd")
    ax.set_axisbelow(True)
    ax.set_yticks([])
    ax.tick_params(length=0)
    text(0.04, 0.756, "Model", 13, True)
    text(0.173, 0.756, "All 57 outlines", 13, True)
    for x, title in zip(
        [0.645, 0.791, 0.933], ["R2A (47)", "MOPS-glucose (10)", "Missed¹"]
    ):
        text(x, 0.756, title, 12.2, True, "center")
    for i in range(5):
        group, r2a, glu = stats[3 * i : 3 * i + 3]
        assert group["medium"] == "All" and r2a["medium"] == "R2A"
        y = 4 - i
        h = 0.277 + 0.418 * (y + 0.5) / 5
        text(0.04, h, group["model"], 14, True)
        v = float(group["mean_12"])
        ax.barh(y, v, color="#222", height=0.45)
        ax.text(v + 0.5, y, f"{v:.2f}%", va="center", fontsize=12)
        for x, item in zip([0.645, 0.791], [r2a, glu]):
            text(x, h, f"{float(item['mean_12']):.2f}%", 13, False, "center")
        text(
            0.933,
            h,
            str(int(group["no_match"]) + int(group["no_associated"])),
            13,
            False,
            "center",
        )
    text(
        0.04,
        0.183,
        "¹ No associated prediction counts as 100% missing. The outer 5 px are excluded. A 12 px tolerance can cover short interruptions.",
        11.8,
    )
    text(
        0.04,
        0.137,
        "The medium groups are small and uneven. The comparison describes prediction coverage and cannot establish biological membrane loss.",
        11.8,
    )
    save(
        "fig4_missing_percentage",
        "The supporting CSV includes results at 8 and 16 px, per-annotation medians, matched-only means and perimeter-weighted summaries.",
    )


# Offline page template with inline styling and local data only.
TEMPLATE = r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline';">
<title>Lifafa 2.2 | Outer membrane measurements</title>
<style>
*{box-sizing:border-box}body{max-width:1200px;margin:auto;padding:0 3% 28px;font:15px/1.5 Arial,sans-serif;color:#161616;background:white;font-variant-numeric:tabular-nums}
header,nav,.tools{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}header{padding:15px 0;border-bottom:2px solid;font-size:14px}
a{color:inherit;text-underline-offset:3px}h1{font:normal clamp(25px,3vw,35px)/1.1 Georgia,serif;margin:22px 0 8px}p{margin:6px 0 12px}nav{margin:18px 0 8px}
button,select{background:white;color:black;font:inherit;border:1px solid #999;padding:6px 11px;cursor:pointer;border-radius:3px;max-width:100%}
button:hover,button:focus-visible,button[aria-pressed=true]{background:#171717;color:white}button:disabled{opacity:.4;cursor:default}
#panels{display:grid;grid-template-columns:1fr 1fr 0.83fr;gap:20px;align-items:start}figure{margin:0}figcaption{font-size:14px;font-weight:bold;padding:6px 0}img{width:100%;display:block;aspect-ratio:1;cursor:zoom-in}
h2{font-size:16px;margin:4px 0 7px}aside{border-top:1px solid;padding-top:2px;margin-top:5px}dl{margin:8px 0}dl div{display:flex;justify-content:space-between;gap:6px;border-bottom:1px solid #ddd;padding:7px 0}dd{margin:0;font-weight:bold}
#notice{font-size:14px;padding:9px;background:#f1f1f1;border-left:3px solid}small,.fine{font-size:13px;color:#414141}#legend{margin:12px 0 18px}i{display:inline-block;width:22px;height:4px;vertical-align:middle;margin:0 5px 0 10px}i:first-child{margin-left:0}
details{border-top:1px solid #aaa;padding:11px 0}summary{font-weight:bold;cursor:pointer}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px}th,td{text-align:right;padding:6px;border-bottom:1px solid #ddd}td:first-child,th:first-child,td:last-child,th:last-child{text-align:left}tr[data-row]{cursor:pointer}tr[aria-selected=true]{background:#eee}tr[data-row]:hover{background:#e5e5e5}td button{border:0;background:none;text-decoration:underline;padding:1px}
dialog{padding:10px;border:1px solid;width:min(96vw,90vh)}dialog::backdrop{background:#000a}dialog img{cursor:zoom-out;image-rendering:pixelated}
footer{border-top:1px solid #bbb;margin-top:10px;padding-top:14px}
@media(max-width:900px){#panels{grid-template-columns:1fr 1fr;gap:12px}aside{grid-column:1/-1}}@media(max-width:540px){body{font-size:14px}#panels{grid-template-columns:1fr}.tools{width:100%}select{width:100%}}
#numbers div{padding:4px 0}#numbers{font-size:14px}#check{line-height:1.5;margin:10px 0}#check strong{display:block}#coords{margin-top:6px}
#register th,#register td{font-size:13px}#register td span{display:block;color:#505050;font-size:12px}
@media(min-width:901px){#panels{grid-template-columns:1fr 1fr minmax(286px,.88fr)}}
[hidden]{display:none!important}
.tabs{display:flex;gap:5px;margin:14px 0}.tabs button{font-weight:bold}
#scope{display:grid;grid-template-columns:repeat(3,1fr);border-block:1px solid #aaa;margin:10px 0 14px}
#scope article{padding:10px 0}#scope article+article{padding-left:16px;border-left:1px solid #ccc}
#scope b{font-size:19px;display:block}#scope small{display:block}
#records{max-height:390px}#records thead{position:sticky;top:0;background:#fff}
#perimeter h2{margin-top:20px}#perimeter .tools{margin:12px 0}
@media(max-width:680px){#scope{grid-template-columns:1fr}#scope article+article{padding-left:0;border:0;border-top:1px solid #ddd}}
#perimeter th:last-child,#perimeter td:last-child{text-align:right}
</style>
<header><strong>Lifafa 2.2 &nbsp; / &nbsp; TileBac</strong><span>Prediction review &nbsp; / &nbsp; 1024 px</span><div class="tools"><a download="measurements.csv" href="data:text/csv;base64,CSV_measurements">13 measurements (CSV)</a><a download="review.csv" href="data:text/csv;base64,CSV_review">All 20 screened (CSV)</a></div></header>
<h1>Outer membrane coverage and gaps</h1>
<div class="tabs"><button aria-pressed="true" id="localTab">Gap locations</button><button aria-pressed="false" id="allTab">Missing percentage</button></div>
<section id="perimeter" hidden>
<p>Mean share of the visible reference outline without a predicted rim nearby. Each membrane counts once per model. A missing prediction contributes 100%.</p>
<div class="tools"><label>Medium <select id="medium"><option>All</option><option>R2A</option><option>MOPS-glucose</option></select></label>
<a download="severity_summary.csv" href="data:text/csv;base64,CSV_severity_summary">Group summary (CSV)</a><a download="perimeter.csv" href="data:text/csv;base64,CSV_perimeter">285 comparisons (CSV)</a></div>
<div class="scroll"><table><thead><tr><th>Model</th><th>OMs</th><th>No match</th><th>No associated rim</th><th>Mean, 8 px</th><th>Mean, 12 px</th><th>Mean, 16 px</th><th>Median, 12 px</th></tr></thead><tbody id="group"></tbody></table></div>
<p class="fine">The primary radius is 12 px. A wider radius can cover short gaps. The outer 5 px of each image are excluded. Percentages quantify prediction coverage, not biological loss.</p>
<h2>Individual outlines</h2>
<div class="tools"><select id="model" aria-label="Filter models"><option>All models</option><option>YOLO26</option><option>YOLOv11</option><option>U-Net</option><option>Detectron2</option><option>SAM3</option></select><span id="count"></span></div>
<div id="records" class="scroll"><table><thead><tr><th>Model</th><th>Image</th><th>OM</th><th>Medium</th><th>Status</th><th>Visible nm</th><th>8 px</th><th>12 px</th><th>16 px</th><th>Missing nm at 12 px</th></tr></thead><tbody id="cells"></tbody></table></div>
</section>
<section id="gaps">
<p>13 short prediction gaps on 9 annotated membranes. SAM3 spans 12 of 13 at a 12 px radius. Physical breaks remain unconfirmed.</p>
<nav><div class="tools"><select id="sel" aria-label="Select interval"></select><button id="prev">Previous</button><button id="next">Next</button></div><button id="toggle" aria-pressed="false">Show full tile</button></nav>
<div id="scope"></div><div id="panels">
<figure><figcaption id="cap">Original crop</figcaption><img tabindex="0" id="original" alt="Test image"></figure>
<figure><figcaption>Fragments and measured interval</figcaption><img tabindex="0" id="overlay" alt="Model fragments on the original crop"></figure>
<aside><h2 id="id"></h2><div id="sub" class="fine"></div><dl id="numbers"></dl>
<div id="check" class="fine"></div><div id="notice"></div><p class="fine" id="coords"></p></aside></div>
<div id="legend" class="fine"><i style="background:#dfb400"></i>Tip-to-tip line <i style="background:#e522a1"></i>Reference arc <i style="background:#fff;border:1px solid #aaa"></i>Reference outline and projections <i style="background:#05a8be"></i><i style="background:#f08022"></i>Predicted fragments. Click an image to enlarge.</div>
<p class="fine">The frame position runs clockwise from the highest visible point. Pole position runs from 0 at the nearest axis tip to 0.5 halfway along that side. Both describe geometry. The arc and reference chord share projected endpoints.</p>
<details open><summary>Measurement register</summary>
<div class="scroll"><table id="register"><thead><tr><th>Interval</th><th>Image</th><th>Tips</th><th>Ref. chord</th><th>Ref. arc</th><th>Missing</th><th>Frame</th><th>Pole</th><th>SAM3</th><th>Zone</th><th>Review</th></tr></thead><tbody id="rows"></tbody></table></div></details>
<details><summary>18 longer intervals excluded by the 50 px arc limit</summary>
<p>These passed the original 5 px edge and flank checks. They did not undergo the short-gap follow-up checks. <a download="long_intervals.csv" href="data:text/csv;base64,CSV_long_intervals">Download CSV</a></p>
<div class="scroll"><table><thead><tr><th>Interval</th><th>Image</th><th>OM ID</th><th>Arc (px)</th><th>Arc (nm)</th></tr></thead><tbody id="longrows"></tbody></table></div></details>
</section><footer class="fine">TileBac ULDM, LynnMass, BCET Montage v8, CC BY 4.0. Crops and overlays from the 1024-pixel test set and predictions supplied by the TileBac team. All data are embedded locally.</footer>
<dialog id="modal"><button id="close">Close</button><img id="big" alt="Enlarged selection"></dialog>
<script>
const data=GAP_DATA;
const el=id=>document.getElementById(id), f=n=>Number(n).toFixed(2);
const yes=x=>+x?'Yes':'No', zone=r=>({clipped_unknown:'Clipped',round_ambiguous:'Near round',axis_ambiguous:'Unclear axis',end:'End',middle:'Middle'})[r.zone]||'Unknown';
const pos=v=>v===''?'—':(+v).toFixed(3), pct=v=>v===''?'—':f(v)+'%';
const summaries=DATA_severity_summary, records=DATA_perimeter;
function draw(){
 const medium=el('medium').value,model=el('model').value;
 const per=records.filter(r=>(medium==='All'||r.medium===medium)&&(model==='All models'||r.model===model));
 function tab(id,rows){el(id).innerHTML=rows.map(line=>'<tr>'+line.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')}
 tab('group',summaries.filter(r=>r.medium===medium).map(r=>[r.model,r.eligible,r.no_match,r.no_associated,pct(r.mean_8),'<b>'+pct(r.mean_12)+'</b>',pct(r.mean_16),pct(r.median_12)]));
 el('count').textContent=per.length+' comparisons';
 tab('cells',per.map(r=>[r.model,r.image_id,r.annotation_id,r.medium,r.status.replaceAll('_',' '),f(r.observable_perimeter_nm),pct(r.missing_pct_8),'<b>'+pct(r.missing_pct_12)+'</b>',pct(r.missing_pct_16),f(r.missing_nm_12)]))
 el('records').scrollTop=0;
}
function switchTab(all){
 el('perimeter').hidden=!all;el('gaps').hidden=all;
 el('allTab').setAttribute('aria-pressed',all);el('localTab').setAttribute('aria-pressed',!all);
}
el('allTab').onclick=()=>switchTab(true);el('localTab').onclick=()=>switchTab(false);
el('medium').onchange=el('model').onchange=draw;draw();
for(const r of LONG_DATA) el('longrows').insertRow().innerHTML=[r.key,r.image_id,r.annotation_id,f(r.arc_px),f(r.arc_nm)].map(x=>'<td>'+x+'</td>').join('');
let index=0,full=false;
function show(i){
 index=i;let r=data[i];el('sel').value=i;el('prev').disabled=i===0;el('next').disabled=i===data.length-1;
 el('original').src=full?r.field:r.raw;el('overlay').src=r.overlay;
 el('cap').textContent=full?'Full field with crop location':'Original crop (112 × 112 px)';
 el('toggle').textContent=full?'Show crop':'Show full tile';el('toggle').setAttribute('aria-pressed',full);
 el('id').textContent=r.key;el('sub').textContent='Image '+r.image_id+' / OM '+r.annotation_id+' / '+r.components+' components';
 el('scope').innerHTML=[['Missing on this OM',pct(r.missing_pct_12),'12 px radius, whole visible outline'],['Frame position',pos(r.observable_arc_pos),'Fraction of visible perimeter'],['Pole position',r.pole_arc_fraction===''?'Withheld':pos(r.pole_arc_fraction),zone(r)+' / '+(r.pole_arc_fraction===''?'axis unreliable':'fraction of side length')]].map(([a,b,c])=>'<article>'+a+'<b>'+b+'</b><small>'+c+'</small></article>').join('');
 el('numbers').innerHTML=[['Tip distance','chord'],['Reference chord','ref_chord'],['Reference arc','arc']].map(([k,v])=>'<div><dt>'+k+'</dt><dd>'+f(r[v+'_px'])+' px &nbsp; '+f(r[v+'_nm'])+' nm</dd></div>').join('');
 el('check').innerHTML='<strong>Connected path within 12 px</strong>SAM3 '+yes(r.SAM3_path_12)+' &nbsp; U-Net '+yes(r['U-Net_path_12'])+' &nbsp; Detectron2 '+yes(r.Detectron2_path_12)+'<br>YOLO score '+Number(r.yolo_score).toFixed(3)+' &nbsp; Extra pixels '+r.other_yolo_mask_pixels+'<br>Zone '+(zone(r)==='Clipped'?'unknown (clipped)':zone(r))+' &nbsp; Max offset '+f(Math.max(r.offset1_px,r.offset2_px))+' px';
 el('notice').textContent=(r.review==='include'?'Included. ':'Excluded: '+r.review+'. ')+(r.offset_flag?'Check alignment. A tip is over 5 px from the annotated outline.':'Both tips project within 5 px of the annotation.');
 if(+r.other_yolo_mask_pixels>0) el('notice').textContent+=' Another mask enters this interval.';
 if(Number(r.SAM3_path_8)===0 && Number(r.SAM3_path_12)===0 && Number(r.SAM3_path_16)===1) el('notice').textContent+=' SAM3 spans it only at 16 px.';
 if(r.zone==='round_ambiguous') el('notice').textContent+=' Near-round outline. Axis uncertain.';
 el('coords').textContent='Tip centers (x, y) in pixels: ('+r.x1+', '+r.y1+') to ('+r.x2+', '+r.y2+'). Origin at upper left.';
 Array.from(el('rows').children).forEach((tr,j)=>tr.setAttribute('aria-selected',i===j))
}
data.forEach((r,i)=>{
 el('sel').add(new Option((i+1)+' / '+data.length+'   '+r.key+(i>=13?'  excluded':''),i));
 const tr=el('rows').insertRow();tr.dataset.row=i;
 const distance=k=>f(r[k+'_px'])+' px<span>'+f(r[k+'_nm'])+' nm</span>';
 tr.innerHTML='<td><button>'+r.key+'</button></td>'+[r.image_id,distance('chord'),distance('ref_chord'),distance('arc'),pct(r.missing_pct_12),pos(r.observable_arc_pos),pos(r.pole_arc_fraction),yes(r.SAM3_path_12),zone(r),r.review==='include'?(+r.other_yolo_mask_pixels?'Check overlap':r.offset_flag?'Check offset':'Included'):r.review].map(x=>'<td>'+x+'</td>').join('');
 tr.onclick=()=>{show(i);el('sel').scrollIntoView({block:'center'})}
})
el('sel').onchange=e=>show(+e.target.value);el('next').onclick=()=>show(index+1);el('prev').onclick=()=>show(index-1);
el('toggle').onclick=()=>{full=!full;show(index)};
for(let id of ['original','overlay']){
 el(id).onclick=()=>{el('big').src=el(id).src;el('modal').showModal()};
 el(id).onkeydown=e=>{if(e.key==='Enter')el(id).click()}
}
el('close').onclick=el('big').onclick=()=>el('modal').close();show(0)
</script></html>
"""


def viewer(dest, output):
    sel = list(csv.DictReader((dest / "measurements.csv").open()))
    log = list(csv.DictReader((dest / "review.csv").open()))
    long = list(csv.DictReader((dest / "long_intervals.csv").open()))
    # Recover native types from the CSV columns used by the viewer.
    for row in sel + log:
        row["offset_flag"] = {"True": True, "False": False}[row["offset_flag"]]
    for row in long:
        row["arc_nm"] = float(row["arc_nm"])
    data = []
    for r in sel + [r for r in log if r["review"] != "include"]:
        t = dict(r)
        for k, suffix in [
            ("overlay", ".png"),
            ("raw", "-raw.png"),
            ("field", "-field.jpg"),
        ]:
            t[k] = (
                "data:image/"
                + ("jpeg" if k == "field" else "png")
                + ";base64,"
                + base64.b64encode(
                    (dest / "images" / (r["key"] + suffix)).read_bytes()
                ).decode()
            )
        data.append(t)
    html = TEMPLATE
    for key in (
        "measurements",
        "review",
        "long_intervals",
        "perimeter",
        "severity_summary",
    ):
        html = html.replace(
            "CSV_" + key,
            base64.b64encode((dest / (key + ".csv")).read_bytes()).decode(),
        )
    for file in ("severity_summary", "perimeter"):
        html = html.replace(
            "DATA_" + file,
            json.dumps(list(csv.DictReader((dest / (file + ".csv")).open()))),
        )
    html = html.replace("LONG_DATA", json.dumps(long))
    output.write_text(
        html.replace("GAP_DATA", json.dumps(data, separators=(",", ":"))),
        encoding="utf8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Same working directory as script 14")
    work = parser.parse_args().run
    viewer(work / "tables", work / "Lifafa-Gap-Review.html")
    figures(work / "tables", work / "figures")
    print("Viewer and figures written to", work)


if __name__ == "__main__":
    main()
