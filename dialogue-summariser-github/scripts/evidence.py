"""Produce the Milestone 3 testing evidence on this machine.

    python scripts/evidence.py            # writes evidence/evidence.md and evidence/evidence.json

1. Parity: the three inputs in model/parity_reference.json (scored in Colab) are re-run through the
   app's inference module; summaries must match and probabilities must agree to 3 decimal places.
2. Unseen inputs: every examples/unseen/*.txt (written for this project, not from DialogSum).
3. Invalid inputs: sent through the real Flask routes; each must return a message (4xx), not a crash.
4. Timing: one prediction on this CPU, 1 warm-up + N timed runs, median and range reported.
"""
import argparse
import io
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import torch  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", "model"))
p.add_argument("--runs", type=int, default=10)
args = p.parse_args()
os.environ["MODEL_DIR"] = args.model_dir

from app import app, summariser  # noqa: E402  (loads the model once, exactly as the app does)

out = {"machine": {}, "parity": [], "unseen": [], "invalid": [], "timing": {}}
md = []


def cpu_name():
    try:
        if platform.system() == "Darwin":
            import subprocess
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"]).decode().strip()
        if platform.system() == "Linux":
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


out["machine"] = {"cpu": cpu_name(), "os": f"{platform.system()} {platform.release()}",
                  "python": platform.python_version(), "torch": torch.__version__,
                  "threads": torch.get_num_threads()}
import transformers  # noqa: E402
out["machine"]["transformers"] = transformers.__version__
md.append("## Machine\n")
md.append(" | ".join(f"**{k}** {v}" for k, v in out["machine"].items()) + "\n")

# ------------------------------------------------------------------ 1. parity
md.append("## 1. Parity check (notebook vs application)\n")
ref_path = Path(args.model_dir) / "parity_reference.json"
parity_ok = True
if ref_path.exists():
    ref = json.loads(ref_path.read_text())
    md.append(f"Notebook reference: {ref['device']} {ref['dtype']}, torch {ref['torch']}, "
              f"transformers {ref['transformers']}.\n")
    md.append("| Input | Measure | Notebook | Application | Match (3 dp) |\n|---|---|---|---|---|")
    for case in ref["cases"]:
        r = summariser.predict(case["dialogue"])
        same_text = r.model_summary == case["summary"]
        rows = [("summary text", "", "", same_text)]
        for k in ("confidence", "min_token_prob", "seq_logprob"):
            a, b = case[k], getattr(r, k)
            rows.append((k, f"{a:.4f}", f"{b:.4f}", round(a, 3) == round(b, 3)))
        for k, a, b, ok in rows:
            parity_ok &= ok
            md.append(f"| {case['id']} | {k} | {a} | {b} | {'yes' if ok else 'NO'} |")
        out["parity"].append({"id": case["id"], "notebook": case, "app": r.to_dict(), "text_match": same_text})
        md.append(f"| | summary | {case['summary']} | {r.model_summary} | |")
    md.append(f"\n**Parity: {'PASS' if parity_ok else 'FAIL'}**\n")
else:
    md.append(f"_No {ref_path} found: run the export cell in Colab first._\n")
    parity_ok = False

# ------------------------------------------------------------------ 2. unseen
md.append("## 2. Unseen inputs (not from DialogSum)\n")
md.append("| File | Summary | Confidence | Band | Flags | Seconds |\n|---|---|---|---|---|---|")
for f in sorted(Path("examples/unseen").glob("*.txt")):
    r = summariser.predict(f.read_text(encoding="utf-8"))
    out["unseen"].append({"file": f.name, **r.to_dict()})
    flags = ", ".join(r.unsupported) or "none"
    md.append(f"| {f.name} | {r.summary} | {r.confidence:.3f} | {r.band.split(':')[0]} | {flags} | {r.seconds:.2f} |")
md.append("")

# ------------------------------------------------------------------ 3. invalid (through Flask)
md.append("## 3. Invalid inputs (through the Flask route)\n")
md.append("| Case | HTTP status | Message shown | Crash? |\n|---|---|---|---|")
client = app.test_client()
inv = Path("examples/invalid")
cases = [
    ("Empty text box", {"dialogue": ""}),
    ("Whitespace only", {"dialogue": "   \n\t  "}),
    ("Too short", {"file": (io.BytesIO((inv / "too_short.txt").read_bytes()), "too_short.txt")}),
    ("Prose, not a dialogue", {"file": (io.BytesIO((inv / "not_a_dialogue.txt").read_bytes()), "not_a_dialogue.txt")}),
    ("Wrong file type (.pdf)", {"file": (io.BytesIO((inv / "report.pdf").read_bytes()), "report.pdf")}),
    ("Image file (.png)", {"file": (io.BytesIO(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64), "photo.png")}),
    ("Non-UTF-8 .txt", {"file": (io.BytesIO((inv / "latin_bytes.txt").read_bytes()), "latin_bytes.txt")}),
    ("Upload over 100 KB", {"file": (io.BytesIO(b"A: hi\n" * 30000), "huge.txt")}),
]
import html  # noqa: E402
import re  # noqa: E402
all_handled = True
for name, data in cases:
    resp = client.post("/summarise", data=data, content_type="multipart/form-data")
    body = resp.get_data(as_text=True)
    m = re.search(r'role="alert"><strong>[^<]*</strong>\s*(.*?)</div>', body, re.S)
    msg = html.unescape(re.sub(r"\s+", " ", m.group(1)).strip()) if m else "(no message)"
    handled = 400 <= resp.status_code < 500 and m is not None
    all_handled &= handled
    out["invalid"].append({"case": name, "status": resp.status_code, "message": msg, "handled": handled})
    md.append(f"| {name} | {resp.status_code} | {msg} | {'no' if handled else 'YES'} |")
api = client.post("/api/summarise", json={"dialogue": ""})
md.append(f"| JSON API, empty | {api.status_code} | {api.get_json().get('error')} | "
          f"{'no' if api.status_code == 400 else 'YES'} |")
md.append(f"\n**All invalid inputs handled: {'YES' if all_handled else 'NO'}**\n")

# ------------------------------------------------------------------ 4. timing
md.append("## 4. Time for one prediction on this CPU\n")
text = sorted(Path("examples/unseen").glob("*.txt"))[0].read_text(encoding="utf-8")
summariser.predict(text)                                          # warm-up (first call is slower)
times = []
for _ in range(args.runs):
    t0 = time.perf_counter()
    summariser.predict(text)
    times.append(time.perf_counter() - t0)
t0 = time.perf_counter()
resp = client.post("/summarise", data={"dialogue": text})
http_time = time.perf_counter() - t0
out["timing"] = {"input": "examples/unseen/" + sorted(Path("examples/unseen").glob("*.txt"))[0].name,
                 "runs": args.runs, "median_s": statistics.median(times), "min_s": min(times),
                 "max_s": max(times), "through_flask_s": http_time}
md.append(f"Input: `{out['timing']['input']}`, 1 warm-up + {args.runs} runs, beam search (4 beams) "
          f"+ confidence re-scoring, {out['machine']['threads']} threads.\n")
md.append(f"| Median | Fastest | Slowest | One request through Flask |\n|---|---|---|---|\n"
          f"| {statistics.median(times):.2f} s | {min(times):.2f} s | {max(times):.2f} s | {http_time:.2f} s |\n")

Path("evidence").mkdir(exist_ok=True)
Path("evidence/evidence.json").write_text(json.dumps(out, indent=1, default=str))
Path("evidence/evidence.md").write_text("# Milestone 3 testing evidence\n\n" + "\n".join(md))
print("\n".join(md))
print("\nWritten: evidence/evidence.md, evidence/evidence.json")
sys.exit(0 if parity_ok and all_handled else 1)
