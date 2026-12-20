#!/usr/bin/env python3
"""
Resumable Linux store-build orchestrator invoking b2pack, plane_stats, and planepack.
Supports --plan, --dry-run, --status, and --verify.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time


def find_tool(build_dir, name):
    candidates = [
        os.path.join(build_dir, name),
        os.path.join("build-hip", name),
        os.path.join("build-cpu", name),
        shutil.which(name) or "",
    ]
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return os.path.join(build_dir, name)


def load_state(state_path):
    if os.path.isfile(state_path):
        with open(state_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"completed_steps": {}, "updated_at": None}


def save_state(state_path, state):
    state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tmp = state_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, state_path)


def load_model_dims(model_dir):
    """Auto-detect MoE dims from config.json (nested text_config or flat) or inference/config.json."""
    defaults = {
        "first_layer": 0,
        "layers": 40,
        "experts": 384,
        "hidden": 5120,
        "intermediate": 2304,
    }
    if not model_dir:
        return defaults
    first_dir = model_dir.split(";")[0].rstrip("/")
    for rel in ("config.json", os.path.join("inference", "config.json")):
        p = os.path.join(first_dir, rel)
        if not os.path.isfile(p):
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception:
            continue
        cfg = raw.get("text_config", raw) if isinstance(raw, dict) else {}
        if not isinstance(cfg, dict):
            continue
        defaults["layers"] = int(cfg.get("num_hidden_layers", cfg.get("n_layers", defaults["layers"])))
        defaults["experts"] = int(cfg.get("n_routed_experts", defaults["experts"]))
        defaults["hidden"] = int(cfg.get("hidden_size", cfg.get("dim", defaults["hidden"])))
        defaults["intermediate"] = int(cfg.get("moe_intermediate_size", cfg.get("moe_inter_dim", defaults["intermediate"])))
        defaults["first_layer"] = int(cfg.get("first_k_dense_replace", 0))
        break
    return defaults


def build_pipeline_steps(args):
    os.makedirs(args.out_dir, exist_ok=True)
    b2_pack = os.path.join(args.out_dir, "experts.b2pk")
    b2_idx = b2_pack + ".idx"
    codebook = os.path.join(args.out_dir, "plane_codebook.bin")
    plane_pack = os.path.join(args.out_dir, "experts.plpk")
    plane_idx = plane_pack + ".idx"

    dims = load_model_dims(args.model_dir)
    first_layer = args.first_layer if args.first_layer is not None else dims["first_layer"]
    layers = args.layers if args.layers is not None else dims["layers"]
    experts = args.experts if args.experts is not None else dims["experts"]
    hidden = args.hidden if args.hidden is not None else dims["hidden"]
    intermediate = args.intermediate if args.intermediate is not None else dims["intermediate"]

    b2pack_bin = find_tool(args.build_dir, "b2pack")
    stats_bin = find_tool(args.build_dir, "plane_stats")
    planepack_bin = find_tool(args.build_dir, "planepack")

    steps = []

    b2_cmd = [
        b2pack_bin,
        "--model-dir", args.model_dir,
        "--out", b2_pack,
        "--index", b2_idx,
        "--first-layer", str(first_layer),
        "--layers", str(layers),
        "--experts", str(experts),
        "--hidden", str(hidden),
        "--intermediate", str(intermediate),
    ]
    if args.verify:
        b2_cmd.append("--verify")
    steps.append(("b2pack", b2_cmd, [b2_pack, b2_idx]))

    stats_cmd = [
        stats_bin,
        "--model-dir", args.model_dir,
        "--b2-pack", b2_pack,
        "--b2-index", b2_idx,
        "--out", codebook,
        "--samples", str(args.samples),
    ]
    steps.append(("plane_stats", stats_cmd, [codebook]))

    plane_cmd = [
        planepack_bin,
        "--model-dir", args.model_dir,
        "--b2-pack", b2_pack,
        "--b2-index", b2_idx,
        "--codebook", codebook,
        "--out", plane_pack,
        "--index", plane_idx,
    ]
    if args.verify:
        plane_cmd.append("--verify")
    steps.append(("planepack", plane_cmd, [plane_pack, plane_idx]))

    return steps


def main():
    parser = argparse.ArgumentParser(description="Resumable b2 + plane store builder")
    parser.add_argument("--model-dir", default="", help="Semicolon-separated safetensors dirs")
    parser.add_argument("--out-dir", default="./stores", help="Output directory for packs & state")
    parser.add_argument("--build-dir", default="./build-cpu", help="Directory containing b2pack/plane_stats/planepack")
    parser.add_argument("--first-layer", type=int, default=None, help="First MoE layer index (auto from config.json)")
    parser.add_argument("--layers", type=int, default=None, help="Number of MoE layers (auto from config.json)")
    parser.add_argument("--experts", type=int, default=None, help="Experts per layer (auto from config.json)")
    parser.add_argument("--hidden", type=int, default=None, help="Hidden dimension D (auto from config.json)")
    parser.add_argument("--intermediate", type=int, default=None, help="Intermediate dimension FF (auto from config.json)")
    parser.add_argument("--samples", type=int, default=64, help="plane_stats sample count")
    parser.add_argument("--plan", action="store_true", help="Print execution plan and exit")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    parser.add_argument("--status", action="store_true", help="Show resumable state status and exit")
    parser.add_argument("--verify", action="store_true", help="Pass --verify to b2pack and planepack")
    args = parser.parse_args()

    state_path = os.path.join(args.out_dir, "build_stores_state.json")
    state = load_state(state_path)
    steps = build_pipeline_steps(args)

    if args.status:
        print(f"State file: {state_path}")
        print(f"Updated at: {state.get('updated_at')}")
        for name, _, outputs in steps:
            done = state["completed_steps"].get(name, {}).get("done", False)
            exists = all(os.path.isfile(p) for p in outputs)
            print(f"  - {name:12s}: done={done}, outputs_present={exists}")
        return 0

    if args.plan or args.dry_run:
        mode = "DRY-RUN" if args.dry_run else "PLAN"
        print(f"[{mode}] Store build pipeline -> {args.out_dir}")
        for idx, (name, cmd, outputs) in enumerate(steps, 1):
            done = state["completed_steps"].get(name, {}).get("done", False)
            status_tag = "SKIP (done)" if (done and all(os.path.isfile(p) for p in outputs)) else "RUN"
            print(f"  {idx}. [{status_tag}] {name}: {' '.join(cmd)}")
        return 0

    if not args.model_dir:
        print("Error: --model-dir is required unless --plan or --status is used.", file=sys.stderr)
        return 1

    for name, cmd, outputs in steps:
        already_done = state["completed_steps"].get(name, {}).get("done", False)
        if already_done and all(os.path.isfile(p) for p in outputs):
            print(f"[build_stores] Skipping completed step: {name}")
            continue

        if not os.path.isfile(cmd[0]):
            print(f"[build_stores] ERROR: tool binary not found: {cmd[0]}", file=sys.stderr)
            return 1

        print(f"[build_stores] Running {name}: {' '.join(cmd)}", flush=True)
        t0 = time.perf_counter()
        rc = subprocess.call(cmd)
        elapsed = time.perf_counter() - t0
        if rc != 0:
            print(f"[build_stores] Step {name} failed with exit code {rc}", file=sys.stderr)
            return rc

        state["completed_steps"][name] = {
            "done": True,
            "elapsed_s": round(elapsed, 3),
            "outputs": outputs,
        }
        save_state(state_path, state)
        print(f"[build_stores] Completed {name} in {elapsed:.2f}s", flush=True)

    print("[build_stores] All store-build steps completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
