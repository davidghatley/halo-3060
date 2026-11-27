#!/usr/bin/env python3
"""Summarise one run from its raw logs: per-step training-log dicts from console.log, nvidia-smi samples.

usage: analyze.py <logs/NAME> [--skip N]   (N = optimizer steps treated as warmup, default 2)
Writes <logs/NAME>/steps.tsv and summary.json, prints the summary.
"""
import ast, csv, json, re, statistics as st, sys
from datetime import datetime

d = sys.argv[1]
skip = int(sys.argv[sys.argv.index("--skip") + 1]) if "--skip" in sys.argv else 2
text = open(f"{d}/console.log", errors="replace").read().replace("\r", "\n")

rows = []
for line in text.splitlines():
    line = line.strip()
    if line.startswith("{") and ("'loss'" in line or "'train_loss'" in line):
        try:
            rows.append(ast.literal_eval(line))
        except Exception:
            pass

def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None

steps = [r for r in rows if "loss" in r]
final = [r for r in rows if "train_loss" in r]
keys = sorted({k for r in steps for k in r})
with open(f"{d}/steps.tsv", "w") as f:
    f.write("step\t" + "\t".join(keys) + "\n")
    for i, r in enumerate(steps, 1):
        f.write(f"{i}\t" + "\t".join(str(r.get(k, "")) for k in keys) + "\n")

def stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    out = {"n": len(vals), "mean": st.mean(vals), "min": min(vals), "max": max(vals)}
    if len(vals) > 1:
        out["stdev"] = st.stdev(vals)
    return out

summary = {"run": d.rstrip("/").split("/")[-1], "optimizer_steps_logged": len(steps), "warmup_steps_skipped": skip}
steady = steps[skip:]
for k in keys:
    if any(s in k for s in ("time", "tokens_per", "tps", "mfu", "tflop", "memory", "mem", "throughput", "_gb", "data_wait")) \
            and k not in ("train_runtime", "train_tokens_per_second"):
        summary[k] = stats([num(r.get(k)) for r in steady])
losses = [num(r.get("loss")) for r in steps]
summary["loss_first5"] = losses[:5]
summary["loss_last5"] = losses[-5:]
if len(losses) >= 20:
    n = max(5, len(losses) // 10)
    summary[f"loss_mean_first{n}"] = st.mean(losses[:n])
    summary[f"loss_mean_last{n}"] = st.mean(losses[-n:])
summary["final"] = final[-1] if final else None

# nvidia-smi samples (whole card, includes ~1 GB desktop + other processes)
try:
    with open(f"{d}/smi.csv") as f:
        rdr = list(csv.reader(f))
    hdr = [h.strip() for h in rdr[0]]
    mu = hdr.index("memory.used [MiB]")
    vals = [int(r[mu]) for r in rdr[1:] if len(r) > mu and r[mu].strip().isdigit()]
    summary["smi_card_mem_used_MiB"] = {"baseline_first_sample": vals[0], "peak": max(vals), "samples": len(vals)}
    ut = hdr.index("utilization.gpu [%]")
    summary["smi_util_pct_mean"] = st.mean(int(r[ut]) for r in rdr[1:] if len(r) > ut and r[ut].strip().isdigit())
    tp = hdr.index("temperature.gpu")
    summary["smi_temp_max_C"] = max(int(r[tp]) for r in rdr[1:] if len(r) > tp and r[tp].strip().isdigit())
except Exception as e:
    summary["smi_error"] = repr(e)
# per-process (the training python's own allocation as the driver sees it)
try:
    peak = {}
    for r in csv.reader(open(f"{d}/smi_apps.csv")):
        if len(r) >= 4 and r[3].strip().isdigit():
            pid, name, mib = r[1].strip(), r[2].strip(), int(r[3])
            peak[(pid, name)] = max(peak.get((pid, name), 0), mib)
    summary["smi_process_peak_MiB"] = {f"{p} {n}": v for (p, n), v in sorted(peak.items(), key=lambda x: -x[1])[:4]}
except Exception as e:
    summary["smi_apps_error"] = repr(e)
for tag in ("Attention:", "Could not detect the GPU", "Detected GPU", "OutOfMemoryError", "Traceback"):
    m = [l.strip() for l in text.splitlines() if tag in l]
    if m:
        summary[f"log:{tag}"] = m[:2]
json.dump(summary, open(f"{d}/summary.json", "w"), indent=1, default=str)
print(json.dumps(summary, indent=1, default=str))
