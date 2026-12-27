#!/usr/bin/env python
"""check_ready.py — verify that runs/, runs_dino/ and the data roots hold everything the three round-6 experiments
need (splithalf.sh, dino_extra.sh, deit.sh).  Read-only.  Usage:  python scripts/check_ready.py
"""
import os, json, sys
import numpy as np
try:
    import yaml
except ImportError:
    yaml = None

ok = True
def say(flag, msg):
    global ok
    ok &= flag
    print(("  OK   " if flag else "  MISS ") + msg)

def items(run, model):
    p = os.path.join(run, model, "items.npy")
    return np.load(p, mmap_mode="r").shape[0] if os.path.exists(p) else None

def check_run(run, teacher, students, need_audit, pca=None):
    cj = os.path.join(run, "corpus.json")
    if not os.path.exists(cj):
        say(False, f"{run}/corpus.json"); return
    n = len(json.load(open(cj))["items"])
    say(True, f"{run}/corpus.json ({n} items)")
    for m in [teacher] + students + ([pca] if pca else []):
        k = items(run, m)
        say(k == n, f"{run}/{m}/items.npy" + (f" ({k} rows)" if k is not None else " (absent)") + ("" if k in (None, n) else f" != {n} items"))
    if need_audit:
        for s in (0, 1, 2):
            say(os.path.exists(os.path.join(run, teacher, f"induced_seed{s}.npz")), f"{run}/{teacher}/induced_seed{s}.npz")
        say(os.path.exists(os.path.join(run, f"ceiling_{teacher}.json")), f"{run}/ceiling_{teacher}.json")
        for st in students + ([pca] if pca else []):
            p = os.path.join(run, f"survival_{st}.json")
            if os.path.exists(p):
                d = json.load(open(p)); say(d.get("tau") is not None, f"{p} (tau={d.get('tau')}, seeds={sorted(d.get('seeds', {}))})")
            else:
                say(False, p)

print("== (1) splithalf.sh: frozen embeddings of the DFN reference and MobileCLIP2 S0/S2/B/L-14")
for ds in ["stanford_cars", "fgvc_aircraft", "cifar100", "inat2021_birds", "places365"]:
    check_run(f"runs/{ds}", "openclip_vitl14_dfn2b", ["mobileclip2_s0", "mobileclip2_s2", "mobileclip2_b", "mobileclip2_l14"], need_audit=False)

print("\n== (2) dino_extra.sh: completed DINOv2 audits in runs_dino/")
for ds in ["stanford_cars", "fgvc_aircraft", "imagenetv2", "sop"]:
    check_run(f"runs_dino/{ds}", "dinov2_vitg14", ["dinov2_vitl14", "dinov2_vitb14", "dinov2_vits14"], need_audit=True, pca="dinov2_vitg14_pca512")

print("\n== (3) deit.sh: image roots from configs/ (phase 1 re-reads the images) and timm names")
for ds in ["stanford_cars", "fgvc_aircraft", "imagenetv2", "sop"]:
    cfg = f"configs/{ds}.yaml"
    if yaml and os.path.exists(cfg):
        root = yaml.safe_load(open(cfg))["dataset"]["args"].get("root", "?")
        say(os.path.isdir(root), f"{cfg} -> {root}")
    else:
        say(os.path.exists(cfg), cfg)
try:
    import timm
    have = set(timm.list_models(pretrained=True))
    for n in ["regnety_160.deit_in1k", "deit_tiny_distilled_patch16_224.fb_in1k", "deit_small_distilled_patch16_224.fb_in1k",
              "deit_base_distilled_patch16_224.fb_in1k", "deit_tiny_patch16_224.fb_in1k", "deit_small_patch16_224.fb_in1k", "deit_base_patch16_224.fb_in1k"]:
        say(n in have, f"timm {n}")
except ImportError:
    say(False, "timm not installed")
for s in ["36_splithalf.py", "splithalf.sh", "dino_extra.sh", "deit.sh", "17_export.py", "KEPT_validate_upstream_v2.py", "30_check_k.py"]:
    say(os.path.exists(f"scripts/{s}"), f"scripts/{s}")
say("regnety160_deit" in open("audit/models.py").read(), "audit/models.py has the DeiT registry")
for mod in ["igraph", "leidenalg", "faiss"]:
    try: __import__(mod); say(True, f"import {mod}")
    except ImportError: say(False, f"import {mod}")

print("\nALL READY" if ok else "\nSOMETHING MISSING — see MISS lines above")
sys.exit(0 if ok else 1)
