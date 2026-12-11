"""
reporting.py
------------
Text and file outputs.

Functions:
  * print_table   Console table of segments ranked by depth, with optional
                  metric depth, LiDAR and radar columns.
  * save_results  Write per-segment results to JSON and CSV.
  * save_json     Write any JSON-serialisable object to a file.
"""

import csv
import json
from pathlib import Path

def _num(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def print_table(results, lidar=False, radar=False, metric=False, corrected=False,
                hide_labels=("sky",)):
    """Compact per-segment table.

    Columns: rank, ID, label, segment median metric depth (or relative depth if no
    metric model), optional corrected depth, LiDAR median and point count, radar
    point count, radar camera depth and metric depth at the matched pixels (the
    last two are directly comparable). Segments with labels in hide_labels are
    omitted.
    """
    hide = {h.lower() for h in hide_labels}
    rows = [r for r in results if r["label"].lower() not in hide]

    cols = [("#", 3, lambda r: str(r["depth_rank"])),
            ("ID", 3, lambda r: str(r["segment_id"])),
            ("Label", -14, lambda r: r["label"])]
    if metric:
        cols.append(("Metric m", 8, lambda r: "far" if r.get("metric_beyond_range")
                     else _num(r.get("metric_median_m"))))
    else:
        cols.append(("RelDepth", 8, lambda r: f"{r['relative_depth']:.3f}"))
    if corrected:
        cols.append(("Corr. m", 7, lambda r: _num(r.get("metric_scaled_m"))))
    if lidar:
        cols.append(("LiDAR m", 8, lambda r: _num(r.get("lidar_median_m"))))
        cols.append(("n", 4, lambda r: str(r.get("lidar_points", 0))))
    if radar:
        cols.append(("Radar n", 7, lambda r: str(r.get("radar_points", 0))))
        cols.append(("Radar m", 8, lambda r: _num(r.get("radar_median_m"))))
        cols.append(("Met@R m", 8, lambda r: _num(r.get("radar_metric_m"))))

    def cell(text, w):
        return text.ljust(-w) if w < 0 else text.rjust(w)

    header = "  ".join(cell(name, w) for name, w, _ in cols)
    print(header)
    print("-" * len(header))
    for r in rows:
        print("  ".join(cell(fn(r), w) for _, w, fn in cols))
    if len(rows) < len(results):
        print(f"({len(results) - len(rows)} segments of classes {sorted(hide)} not shown)")



def save_json(obj, path: Path):
    Path(path).write_text(json.dumps(obj, indent=2))
    print(f"Saved: {path}")


def save_results(results, out_dir: Path, stem: str):
    out_dir = Path(out_dir)
    save_json(results, out_dir / f"{stem}_segments.json")
    if not results:
        return
    fieldnames = list(dict.fromkeys(k for r in results for k in r))
    csv_path = out_dir / f"{stem}_segments.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved: {csv_path}")
