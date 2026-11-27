#!/usr/bin/env python3
"""Write the YAML each case actually ran with (shipped YAML + its CLI overrides from logs/<case>/cmd.txt)
to configs/ran/<case>.yaml, and a unified diff against the shipped file to configs/ran/<case>.diff.
Keys are overridden in place so the diff shows only the changed lines (plus appended new keys)."""
import difflib, glob, os, re, shlex

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(f"{root}/configs/ran", exist_ok=True)
for cmd in sorted(glob.glob(f"{root}/logs/*/cmd.txt")):
    case = os.path.basename(os.path.dirname(cmd))
    argv = shlex.split(open(cmd).readline())
    cfg = argv[3]
    base = os.path.basename(cfg)
    if cfg.startswith("/proj/configs/"):  # a project variant: diff it against the shipped file it came from
        start = open(f"{root}/configs/{base}").read().splitlines(keepends=True)
        base = ("qwen3-4b-ultrachat-lora.yaml" if "-lora-" in base else "qwen3-4b-ultrachat-qlora.yaml")
    else:
        start = None
    shipped = open(f"{root}/configs/shipped/{base}").read().splitlines(keepends=True)
    out = list(start or shipped)
    appended = []
    for a in argv[4:]:
        k, v = a[2:].split("=", 1)
        if k == "output_dir":
            v = v + "   # run_case.sh sets this per case"
        pat = re.compile(rf"^{re.escape(k)}:\s")
        for i, line in enumerate(out):
            if pat.match(line):
                out[i] = f"{k}: {v}\n"
                break
        else:
            appended.append(f"{k}: {v}\n")
    if appended:
        out += ["\n", "# --- added at launch (CLI overrides) ---\n"] + appended
    open(f"{root}/configs/ran/{case}.yaml", "w").writelines(out)
    diff = difflib.unified_diff(shipped, out, f"shipped/{base}", f"ran/{case}.yaml")
    open(f"{root}/configs/ran/{case}.diff", "w").writelines(diff)
    print(case, "->", f"configs/ran/{case}.yaml")
