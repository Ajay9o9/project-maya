"""Build a separate Hy4.1-Flash Maya-M config for one 24 GiB RTX 3090."""
import argparse
import copy
import json
from pathlib import Path

SEED = Path(__file__).resolve().parents[2] / "data/hy4-hot-seed/hy4-expert-hot-Hy4-Flash-Maya-M.bin"


def configure(source, output, *, ranked=True):
    cfg = copy.deepcopy(source)
    args = cfg["args"]
    if (cfg.get("installer", {}).get("hy4_quant") != "41-maya-m"
            or cfg.get("backend", "cuda") != "cuda" or len(cfg.get("gpu", [])) != 1
            or "--dfly2" not in args or "--pack" not in args):
        raise ValueError("Expected a single-GPU CUDA Hy4.1 Maya-M config with --dfly2")
    if any(k in args for k in ("--profile", "--profile-out", "--gpu-fetch", "--tp", "--gpus",
                               "--parallel", "--drafting", "--mtp", "--draft")):
        raise ValueError("Use a standard single-GPU setup without placement or drafting overrides")
    if output.suffix != ".json":
        raise ValueError("Choose a .json output file")
    for key, value in (("--max-context", "262144"), ("--chunk", "1024"), ("--kv", "q8"),
                       ("--reserve-gb", "0.65"), ("--kv-streaming", "off"), ("--kv-spill", "off"),
                       ("--vram-experts", "0.1640625"), ("--draft-floor", "0.90")):
        if key in args:
            args[args.index(key) + 1] = value
        else:
            args.extend([key, value])
    env = cfg["env"] = dict(cfg.get("env") or {})
    env.update(HY4_HOT="0", HY4_STREAM_NT="1", HY4_ATTN_SUB="128", HY4_Q4X="0", MAYA_VRAM_LATE_MB="448")
    if ranked:
        # A missing private file selects the bundled seed. Leave learned scores untouched.
        scores = output.with_suffix(".hot.bin")
        if not SEED.is_file() or scores.exists() or scores.is_symlink():
            raise ValueError("The bundled seed must exist and the new config needs an unused .hot.bin path")
        env.update(HY4_HOT="1", HY4_HOT_FILE=str(scores.absolute()), HY4_HOT_SEED=str(SEED),
                   HY4_HOT_SWAPS="0", HY4_HOT_LEARN="0")
    cfg["log"] = str(output.absolute().with_suffix(".log"))
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--placement", choices=("ranked", "first"), default="ranked",
                        help="Use the shipped Hy4 Maya-M ranking or keep the first 84 experts per layer")
    args = parser.parse_args()
    try:
        cfg = configure(json.loads(args.source.read_text(encoding="utf-8")), args.output,
                        ranked=args.placement == "ranked")
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
            f.write("\n")
    except (OSError, ValueError, KeyError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
