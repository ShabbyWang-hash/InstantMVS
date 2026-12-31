"""Validate the release manifests and redraw the ETH3D figure using only Python 3."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
data = json.loads((BENCH / "trials.json").read_text())
configs = {}
for path in sorted((ROOT / "configs").glob("*.json")):
    cfg = json.loads(path.read_text())
    p = cfg["preset"]
    configs[p] = cfg
    for key, expected in cfg["source_files"].items():
        src = ROOT / "engine" / p / key if p in ("compact43", "fast") else ROOT / "variants" / cfg.get("variant", p) / key
        if not src.exists():
            src = ROOT / "engine/fast" / key
        if sha256(src.read_bytes()).hexdigest() != expected:
            sys.exit(f"Source mismatch in {p} for {key}")

runs = defaultdict(list)
seen = set()
for row in data["trials"]:
    p = row["preset"]
    if p != "DPE-MVS" and configs[p]["tested_executable_sha256"] != row["exe_sha256"]:
        sys.exit(f"Wrong preset for trial {row['trial']}")
    if row["points"] < 1 or row["seconds"] <= 0 or row["trial"] in seen:
        sys.exit(f"Invalid trial {row['trial']}")
    seen.add(row["trial"])
    if row["protocol"].startswith("ETH3D") or row["protocol"] == "GPU screen":
        for a, c, f in row["scores"].values():
            if not 0 <= f <= 1 or abs(f - 2 * a * c / (a + c)) > 0.000002:
                sys.exit(f"Check F1 for {row['trial']}")
    if "gpu_screen" in row:
        screen = row["gpu_screen"]
        if screen["protocol"] != "GPU screen" or set(screen["scores"]) != set(row["scores"]):
            sys.exit(f"Invalid search record for {row['trial']}")
        for a, c, f in screen["scores"].values():
            if not 0 <= f <= 1 or abs(f - 2 * a * c / (a + c)) > 0.000002:
                sys.exit(f"Check search F1 for {row['trial']}")
    runs[row["scene"], p].append(row)

for scene, preset in [("pipes", "mid"), ("meadow", "early")]:
    trial, = runs[scene, preset]
    baseline = runs[scene, "DPE-MVS"]
    if trial["protocol"] != "ETH3D official evaluator" or "gpu_screen" not in trial or not baseline:
        sys.exit(f"Missing ETH3D comparison for {scene}")
    for field in ("protocol", "input_sha256", "evaluator_sha256"):
        if any(b[field] != trial[field] for b in baseline):
            sys.exit(f"Mismatched {field} for {scene}")
print(f"Verified {len(configs)} source manifests and {len(seen)} trial records.")
print("Scene     Preset        Seconds    F1@1cm    F1@2cm    Overall mm   Protocol")
for (scene, p), group in runs.items():
    timing = median(x["seconds"] for x in group)
    if "1cm" in group[0]["scores"]:
        metrics = "".join(f"{100 * median(x['scores'][k][-1] for x in group):10.3f}" for k in ["1cm", "2cm"]) + " " * 14
    else:
        metrics = f"{median(x['scores']['overall'] for x in group):34.5f}"
    print(f"{scene:10}{p:11}{timing:10.4f}{metrics}   {group[0]['protocol']}")

def chart():
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="578" viewBox="0 0 1240 578" role="img">',
           '<title>InstantMVS wall time and ETH3D point cloud F1 at 2 cm</title>',
           '<rect width="1240" height="578" fill="#f5f8fc" rx="16"/>',
           '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#142943">']
    def label(x, y, txt, size=17, bold=400, color="#142943", align="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" fill="{color}" text-anchor="{align}">{txt}</text>')
    def box(x,y,w,h,color,r=4):
        svg.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" rx="{r}" fill="{color}"/>')
    label(32,44,"Reconstruction quality and wall time",30,700)
    label(1204,42,"ETH3D   /   RTX 5090   /   F1 @ 2 cm",18,600,"#435d77","end")
    for x,scene in [(24,"meadow"),(630,"pipes")]:
        box(x,70,586,440,"#ffffff",12)
        meta = data["scenes"][scene]
        label(x+22,110,scene.title(),25,700)
        label(x+562,108,f"{meta['n']} views   ·   {meta['w']} × {meta['h']}",17,400,"#50617a","end")
        label(x+23,148,"PRESET",14,700,"#536581")
        label(x+165,148,"F1   /   0–100%",14,700,"#536581")
        label(x+560,148,"WALL TIME",14,700,"#536581","end")
        other = "triangle61" if scene == "meadow" else "fan45"
        rows = [("DPE-MVS","DPE-MVS"),("Compact43","compact43"),("Range98","range98"),
                (other.title(),other),("Aperture3","aperture3"),
                ("Best under 1 s","early" if scene=="meadow" else "mid"),
                ("Minimum time","focus1" if scene=="meadow" else "focus2")]
        for i,(title,p) in enumerate(rows):
            y = 186 + i*42 + (34 if i>=6 else 0)
            r = runs[scene,p]
            f = median(a["scores"]["2cm"][2] for a in r)
            t = median(a["seconds"] for a in r)
            color = "#6e819e" if i==0 else "#087d76" if i<6 else "#6046ba"
            if i==6:
                box(x+22,419,540,1,"#dfe6f2",0)
                label(x+22,442,"GPU SCREEN   /   APPROXIMATE",14,700,color)
            label(x+22,y,title,16,600)
            box(x+165,y-14,198,14,"#eaf0f6")
            box(x+165,y-14,198*f,14,color)
            label(x+451,y,f"{100*f+1e-9:.2f}%",17,700,color,"end")
            ts = f"{t:.4f}" if t<2 else f"{t:.2f}"
            label(x+562,y,ts+" s",16,400,"#253a53","end")
    label(34,548,"The first six rows use the official ETH3D evaluator. The last row uses the approximate GPU evaluator.",18,400,"#435d77")
    svg.append("</g></svg>")
    return "\n".join(svg)+"\n"

if "--write" in sys.argv:
    (ROOT / "docs/quality.svg").write_text(chart(), encoding="utf-8")
elif (ROOT / "docs/quality.svg").read_text(encoding="utf-8") != chart():
    sys.exit("Run python3 benchmarks/report.py --write to refresh the chart.")

