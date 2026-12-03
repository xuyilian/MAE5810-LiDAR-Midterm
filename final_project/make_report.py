"""Fill report/report_template.md with numbers computed from data/, then build the Word report with pandoc.

    python make_report.py

Every <<token>> in the template is replaced by a value computed here from data/runs/*.json or
data/studies.json, so the text cannot drift from the results.
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.join(HERE, "report")
ENVS = ["clear", "light_fog", "moderate_fog", "dense_fog"]
ENVN = {"clear": "clear", "light_fog": "100 m", "moderate_fog": "50 m", "dense_fog": "25 m"}
MODES = ["single", "independent", "collab"]
MODEN = {"single": "single", "independent": "independent", "collab": "collaborative"}
DENS = ["sparse", "medium", "dense"]

RUNS = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(HERE, "data", "runs", "*.json")))]
STUD = json.load(open(os.path.join(HERE, "data", "studies.json")))


def get(r, key):
    if key == "path_total":
        return sum(r["path_len"].values())
    cur = r
    for k in key.split("."):
        cur = cur[k]
    return np.nan if cur is None else cur


def sel(mode=None, env=None, density="medium", inspect=True):
    return [r for r in RUNS if (mode is None or r["mode"] == mode) and (env is None or r["env"] == env)
            and (density is None or r["density"] == density) and r["inspect"] == inspect]


def mean(key, mode, env, density="medium", inspect=True):
    v = np.array([get(r, key) for r in sel(mode, env, density, inspect)], float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def sd(key, mode, env, density="medium", inspect=True):
    v = np.array([get(r, key) for r in sel(mode, env, density, inspect)], float)
    return float(np.nanstd(v)) if np.isfinite(v).any() else float("nan")


def pooled(key, rs):
    """Pooled recall / precision over a set of missions."""
    base, what = key.rsplit(".", 1)
    tp = sum(get(r, base + ".tp") for r in rs)
    other = sum(get(r, base + (".fn" if what == "recall" else ".fp")) for r in rs)
    return 100.0 * tp / max(tp + other, 1)


def fmt(x, nd):
    return "n/a" if not np.isfinite(x) else f"{x:.{int(nd)}f}"


def token(m):
    body = m.group(1)
    if body == "nruns":
        return str(len(RUNS))
    if body == "minclear":
        return fmt(min(r["min_clearance"] for r in RUNS), 2)
    if body == "collisions":
        return str(sum(r["collisions"] for r in RUNS))
    if body == "degenerate_other":
        return str(sum(r["frontend"]["degenerate"] for r in RUNS) - max(r["frontend"]["degenerate"] for r in RUNS))
    if body == "degenerate_pct":
        return fmt(100.0 * sum(r["frontend"]["degenerate"] for r in RUNS) / sum(r["frontend"]["scans"] for r in RUNS), 1)
    kind, _, rest = body.partition(":") if ":" in body.split("|")[0] else ("", "", body)
    p = rest.split("|")
    insp = "noinspect" not in p
    p = [q for q in p if q != "noinspect"]
    if kind == "":
        key, mode, env, dens, scale, nd = p
        return fmt(mean(key, mode, env, dens, insp) * float(scale), nd)
    if kind == "red":
        key, a, b, env, dens = p
        return fmt(100.0 * (1.0 - mean(key, a, env, dens) / mean(key, b, env, dens)), 0)
    if kind == "pct":
        key, mode = p[0], p[1]
        env = next((q for q in p[2:] if q in ENVS), None)
        dens = next((q for q in p[2:] if q in DENS), "medium")
        return fmt(pooled(key, sel(mode, env, dens, insp)), 0)
    if kind == "allenv":
        key, mode, scale, nd = p
        v = np.array([get(r, key) for r in sel(mode, None, "medium")], float)
        return fmt(float(np.nanmean(v)) * float(scale), nd)
    if kind in ("minenv", "maxenv"):
        key, mode, scale, nd = p
        v = [mean(key, mode, e) for e in ENVS]
        return fmt((min(v) if kind == "minenv" else max(v)) * float(scale), nd)
    if kind in ("minall", "maxall"):
        key, scale, nd = p
        v = [mean(key, mo, e) for mo in MODES for e in ENVS]
        return fmt((min(v) if kind == "minall" else max(v)) * float(scale), nd)
    if kind == "coll":
        return str(sum(r["collisions"] for r in RUNS if r["mode"] == p[0]))
    if kind == "st":
        name = p[0]
        if name.startswith("rmax"):
            row = next(e for e in STUD["environment"] if e["visibility"] == float(p[1]))
            return fmt(row[name], p[2])
        if name == "pfa_theory_pct":
            row = next(e for e in STUD["environment"] if e["visibility"] == float(p[1]))
            return fmt(100 * row["pfa_theory"], p[2])
        if name == "pfa_sim_pct":
            row = next(e for e in STUD["environment"] if e["visibility"] == float(p[1]))
            return fmt(100 * row["pfa_sim"], p[2])
        if name in ("skew_raw", "skew_fix"):
            row = next(e for e in STUD["velocity"] if e["speed"] == float(p[1]) and e["yaw_rate"] == 0)
            return fmt(100 * row["err_raw_mean" if name == "skew_raw" else "err_deskew_mean"], p[2])
        if name == "target":
            row = next(e for e in STUD["target"] if e["visibility"] == float(p[1]) and e["material"] == p[2] and e["distance"] == 14.0)
            return fmt(row["n_mean"], p[3])
    raise KeyError(body)


def table1():
    head = ["Visibility", "Mode", "Mission time (s)", "Time to 95 % (s)", "Object compl. (%)", "Map RMSE (cm)",
            "Traj. RMSE (cm)", "Recall (%)", "Precision (%)", "3D IoU", "Centre err. (cm)", "Yaw err. (°)", "Dim. err. (cm)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for e in ENVS:
        for mo in MODES:
            rs = sel(mo, e)
            if not rs:
                continue
            row = [ENVN[e], MODEN[mo], f"{fmt(mean('t_done', mo, e), 0)} ± {fmt(sd('t_done', mo, e), 0)}",
                   fmt(mean("t95", mo, e), 0), fmt(100 * mean("map.completeness_objects", mo, e), 1),
                   fmt(100 * mean("map.rmse", mo, e), 1), fmt(100 * mean("ate_rmse", mo, e), 1),
                   fmt(pooled("detection.recall", rs), 0), fmt(pooled("detection.precision", rs), 0),
                   fmt(mean("detection.iou", mo, e), 2), fmt(100 * mean("detection.loc_err", mo, e), 1),
                   fmt(mean("detection.yaw_err", mo, e), 2), fmt(100 * mean("detection.dim_err", mo, e), 1)]
            lines.append("| " + " | ".join(row) + " |")
    cap = ("\n\n: Table A1. Environment study, medium clutter, mean over three seeds (mission time: mean ± standard deviation). "
           "Recall and precision are pooled over the 27 cuboids of the three scenes.\n")
    return "\n".join(lines) + cap


PARAMS = """| Group | Parameter | Value |
|---|---|---|
| Quadcopter | mass, inertia (x, y, z) | 1.2 kg; 0.012, 0.012, 0.022 kg m² |
| | drag coefficient, collision radius | 0.30 kg/s, 0.30 m |
| | position gains, attitude bandwidth, damping | k_p = 4.0, k_v = 3.6, 18 rad/s, 0.8 |
| | cruise speed, altitude A / B | 1.8 m/s, 2.2 m / 3.0 m |
| Wind | mean, gust std, gust time constant | (0.8, 0.3, 0) m/s, 0.5 m/s, 3 s |
| IMU | accelerometer noise, bias std, bias random walk | 0.02 m/s²/√Hz, 0.05 m/s², 0.002 m/s³/√Hz |
| | gyroscope noise, bias std, bias random walk | 0.001 rad/s/√Hz, 0.004 rad/s, 0.0001 rad/s²/√Hz |
| LiDAR [1] | channels, elevation range, azimuth steps, rate | 24, −30° to 10°, 360, 10 rev/s |
| | peak power, aperture, efficiency | 75 W, 25 mm, 0.5 |
| | noise, threshold, range gate | 4 nW rms, SNR 10, 0.5 to 60 m |
| | range noise floor, rise time, pulse width | 0.01 m, 1 ns, 5 ns |
| Fog | lidar ratio, overlap range, suppression factor | 20 sr, 2 m, 7.9e-4 |
| Filtering | reflectance gate, neighbour radius | 0.004, 0.3 m + 0.04 r (third neighbour) |
| GICP | voxel, neighbours, plane epsilon, correspondence distance | 0.4 m, 10, 0.01, 1.0 m (1.5 m for loops) |
| Keyframes | spacing, local-map window | 1.5 m or 20° or 4 s; 8 keyframes |
| Pose graph | odometry sigma, loop sigma | 0.04 m (0.5 m if degenerate), 0.008 rad; 0.05 m, 0.01 rad |
| Exploration | grid cell, obstacle inflation, λ, gain radius, r_c | 0.5 m, 1.0 m, 2.0, 4 m, 7 m |
| | structure cost: d_0, weight | 0.4 R_max, 3 |
| Inspection | views per object, standoff | 2, 2.5 m |
| Detection | voxel, cluster radius, ρ_4 threshold, IoU match | 0.1 m, 0.3 m, 0.5, 0.25 |

: Table A2. Model and algorithm parameters.
"""


def style_reference(path):
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor
    subprocess.run(f"pandoc -o '{path}' --print-default-data-file reference.docx", shell=True, check=True)
    d = Document(path)
    for sec in d.sections:
        sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Inches(1)
        sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    for st in d.styles:
        if st.type != 1:
            continue
        name = st.name
        st.font.name = "Times New Roman"
        if name in ("Normal", "Body Text", "First Paragraph", "Compact", "Bibliography"):
            st.font.size = Pt(11)
            st.paragraph_format.line_spacing = 1.5
            st.paragraph_format.space_after = Pt(6)
        if name.startswith("Heading") or name in ("Title", "Subtitle", "Author", "Date", "Abstract Title"):
            st.font.color.rgb = RGBColor(0, 0, 0)
            st.font.bold = name.startswith("Heading") or name == "Title"
        if name == "Heading 1":
            st.font.size = Pt(14)
        if name in ("Heading 2", "Heading 3"):
            st.font.size = Pt(12)
        if name == "Title":
            st.font.size = Pt(20)
        if name in ("Image Caption", "Table Caption", "Caption"):
            st.font.size = Pt(9.5)
            st.font.italic = False
            st.paragraph_format.line_spacing = 1.0
    d.save(path)


def postprocess(path):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt
    d = Document(path)
    for t in d.tables:
        for row in t.rows:
            for c in row.cells:
                for p in c.paragraphs:
                    p.paragraph_format.line_spacing = 1.0
                    p.paragraph_format.space_after = Pt(1)
                    for r in p.runs:
                        r.font.size = Pt(8)
    for p in d.paragraphs:
        if p.style.name == "Heading 1" and p.text.strip() in ("Abstract", "References", "Appendix A. Result and parameter tables"):
            p.paragraph_format.page_break_before = True
        if p._p.xpath(".//w:drawing"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    d.save(path)


def main(comments=None):
    text = open(os.path.join(REP, "report_template.md"), encoding="utf-8").read()
    for k, v in (comments or {}).items():
        text = text.replace(f"<<{k}>>", v)
    text = text.replace("<<TABLE1>>", table1()).replace("<<TABLE_PARAMS>>", PARAMS)
    text = re.sub(r"<<([^<>]+)>>", token, text)
    md = os.path.join(REP, "report.md")
    open(md, "w", encoding="utf-8").write(text)
    ref = os.path.join(REP, "reference.docx")
    style_reference(ref)
    out = os.path.join(REP, "Final_Project_Report_draft.docx")
    subprocess.run(["pandoc", md, "-o", out, "--reference-doc", ref, "--resource-path", REP,
                    "-f", "markdown+tex_math_dollars+pipe_tables+implicit_figures"], check=True, cwd=REP)
    postprocess(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
