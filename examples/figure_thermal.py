#!/usr/bin/env python3
"""Prepare or launch figure runs from the supplied configurations."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
FIGURE_CONFIGS = {
    "1a-beta025": "tf_L4x4_N8_V0.0x1.0_s0_g-1758215488.yaml",
    "1a-beta05": "tf_L4x4_N8_V0.0x1.0_s0_g-1758277540.yaml",
    "1b-v65": "tf_L4x4_N7_V0.0x6.5_s0_406171.yaml",
    "1c-u1": "tf_L4x4_N7x7_V0.0x1.0_s1_g-1757091082.yaml",
    "1c-u2": "tf_L4x4_N7x7_V0.0x2.0_s1_g-1757265019.yaml",
    "1c-u4": "tf_L4x4_N7x7_V0.0x4.0_s1_g-1757091072.yaml",
    "2a-u2-n26": "tf_L8x8_N26x26_V0.0x2.0_s1_1673613.yaml",
    "2a-u2-n28": "tf_L8x8_N28x28_V0.0x2.0_s1_1673624.yaml",
    "2a-u4-n26": "tf_L8x8_N26x26_V0.0x4.0_s1_1709788.yaml",
    "2a-u6p5-n26": "tf_L8x8_N26x26_V0.0x6.5_s1_1786030.yaml",
}


def config_defaults():
    """Read literal dataclass defaults without running the simulation entry point."""
    tree = ast.parse((ROOT / "finiteT-main.py").read_text())
    classes = {"ExperimentConfig": "", "ModelConfig": "model",
               "VMCConfig": "vmc", "ThermalConfig": "thermal"}
    defaults = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name not in classes:
            continue
        prefix = classes[node.name]
        for item in node.body:
            if not isinstance(item, ast.AnnAssign) or not isinstance(item.target, ast.Name):
                continue
            try:
                value = ast.literal_eval(item.value)
            except (ValueError, TypeError):
                continue
            key = f"{prefix}.{item.target.id}" if prefix else item.target.id
            defaults[key] = value
    return defaults


def flatten(mapping, prefix=""):
    for key, value in mapping.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            yield from flatten(value, path)
        else:
            yield path, value


def value_as_cli(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=FIGURE_CONFIGS)
    parser.add_argument("--family", choices=("1a", "1b", "1c", "2a"), help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, required=True, help="random seed for this run")
    parser.add_argument("--model", choices=("final",), default="final", help="use the final lastv3 model")
    parser.add_argument("--jastrow", choices=("new",), default="new", help="use the final Jastrow")
    parser.add_argument("--edge", choices=("on", "off"), default="on", help="edge interactions (default: on)")
    parser.add_argument("--exp-name", required=True, help="fresh output name for this new run")
    parser.add_argument("--folder", default=".", help="output root (the run goes under runs/thermal)")
    parser.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                        help="explicit OmegaConf override, repeat as needed")
    parser.add_argument("--execute", action="store_true", help="launch; otherwise only print the recipe")
    args = parser.parse_args(argv)
    if args.family is not None and not args.case.startswith(args.family + "-"):
        parser.error(f"case {args.case!r} does not belong to figure {args.family}")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be an integer from 0 to 2**32-1")
    if args.exp_name in ("", ".", "..") or Path(args.exp_name).name != args.exp_name:
        parser.error("--exp-name must be one directory name")
    path = ROOT / "configs" / "figure_runs" / FIGURE_CONFIGS[args.case]
    saved = dict(flatten(yaml.safe_load(path.read_text())))
    # Original configuration records may contain disabled legacy model flags.
    for legacy_flag in ("tj", "long_range"):
        if saved.pop(legacy_flag, False) is not False:
            parser.error(f"the saved configuration requests unsupported {legacy_flag}")
    known = config_defaults()
    unknown = sorted(set(saved) - set(known))
    if unknown:
        parser.error("saved fields are not recognized by current config: " + ", ".join(unknown))
    chosen_new_jast = True
    settings = dict(saved)
    settings.update({"seed": args.seed, "exp_name": args.exp_name, "folder": args.folder,
                     "model.new_jast": chosen_new_jast,
                     "thermal.minsr_method": 5})
    # Keep periodic restart points even when an older config disabled them.
    if settings.get("thermal.save_uchpt_every") is None:
        settings["thermal.save_uchpt_every"] = 10
    if args.case.startswith("1a-"):
        settings["thermal.l4_fig1a_schedule"] = True
    elif args.case.startswith("1c-"):
        settings["thermal.l4_fig1c_first_pct"] = 0.3 if args.case == "1c-u2" else 0.4
    settings.update({"model.name": "lastv3", "model.optimized": True,
                     "model.use_edge_int": args.edge == "on", "model.use_vit": True,
                     "model.use_qk": False, "model.transl_inv": False,
                     "model.small_det": True, "model.new_jast": True,
                     "model.use_bf": True, "model.use_j": True, "model.n_det": 1})
    for override in args.override:
        if "=" not in override:
            parser.error("--override requires KEY=VALUE")
        key, raw = override.split("=", 1)
        if key == "thermal.minsr_method":
            parser.error("figure recipes use current NTK minSR method 5")
        if key not in known:
            parser.error(f"unknown override field: {key}")
        if key in ("seed", "exp_name", "folder", "model.name", "model.new_jast", "model.use_edge_int",
                   "model.optimized", "model.use_vit", "model.use_qk", "model.transl_inv",
                   "model.small_det", "model.use_bf", "model.use_j", "model.n_det"):
            parser.error(f"choose {key} using its dedicated option")
        settings[key] = yaml.safe_load(raw)
    if settings.get("model.n_det") != 1 or not settings.get("model.use_bf") or not settings.get("model.use_j"):
        parser.error("these figure recipes require one determinant, backflow and Jastrow")
    if args.model == "final" and not settings.get("model.optimized"):
        parser.error("the final lastv3 selection requires model.optimized=true")
    output = Path(args.folder).expanduser() / "runs" / "thermal" / args.exp_name
    if args.execute and output.exists():
        parser.error(f"output directory already exists: {output}; choose a fresh experiment name")
    defaults_used = {k: v for k, v in known.items() if k not in settings}
    print("Source configuration:", path.relative_to(ROOT))
    print("Chosen model:", settings["model.name"], "new_jast:", chosen_new_jast,
          "edge:", args.edge)
    print("Default settings:")
    for key, value in sorted(defaults_used.items()):
        print(f"  {key}={value_as_cli(value)}")
    cmd = [sys.executable, "finiteT-main.py"] + [f"{k}={value_as_cli(v)}" for k, v in settings.items()]
    print("Command:", shlex.join(cmd), flush=True)
    if args.execute:
        output.mkdir(parents=True, exist_ok=False)
        manifest = {
            "description": "Figure run configuration",
            "case": args.case,
            "source_configuration": str(path.relative_to(ROOT)),
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "chosen_model": args.model,
            "chosen_jastrow": args.jastrow,
            "edge_option": args.edge,
            "default_settings": defaults_used,
            "explicit_settings": settings,
        }
        (output / "historical_config.yaml").write_bytes(path.read_bytes())
        (output / "figure_recipe.json").write_text(json.dumps(manifest, indent=2) + "\n")
        env = os.environ.copy()
        env.setdefault("FINITET_DISABLE_LOCAL_DIAGNOSTICS", "1")
        env.setdefault("FINITET_DISABLE_SHARDING", "1")
        env.setdefault("MPLBACKEND", "Agg")
        return subprocess.call(cmd, cwd=ROOT, env=env)
    print("Dry run only; add --execute to launch. The paper-scale 8x8 runs are expensive.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
