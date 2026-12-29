"""Build a separate Hy4.1-Flash Maya-M config for one 24 GiB RTX 3090."""
import argparse
import copy
import json
from pathlib import Path

if __package__:
    from .hy41_seed import PRIOR as SEED, load_seed
else:
    from hy41_seed import PRIOR as SEED, load_seed


CALIBRATED = SEED.parent / "rtx3090" / "hy41-maya-m.bin"
WINDOWED = CALIBRATED.with_name("hy41-maya-m-windowed.bin")


def configure(source, output, *, ranked=True, seed=None, lend=False, adaptive=False,
              cpu_pipeline=False, warm_cache=False, overlap_engram=False, direct_load=False,
              engram_threads=None, host_stage_slots=None, scale_index=False, vision_cpu=False,
              parallel_index=False):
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
    if parallel_index:
        env["HY4_IX_PARALLEL"] = "1"
    if vision_cpu:
        if "--vision" in args:
            if args[args.index("--vision") + 1] != "on":
                raise ValueError("Remove --vision off before selecting CPU vision")
        else:
            args.extend(["--vision", "on"])
        env["HY4_VISION_CPU"] = "1"
    if lend or adaptive:
        if not ranked or int(env.get("HY4_PSTREAM", "0")):
            raise ValueError("Lending requires ranked placement without pinned streaming")
        if not adaptive and int(env.get("HY4_KV_GROW", "0")):
            raise ValueError("Use --adaptive to combine lending with KV growth")
        env.update(HY4_LEND="1", HY4_LEND_DFLY="1", HY4_LEND_ASYNC="0")
    if adaptive:
        if "HY4_DFLY_DUMP" in env:
            raise ValueError("Adaptive placement requires the normal decode buffers without DFly dumps")
        env.update(HY4_KV_GROW="1", HY4_LEND_SPLIT="1", HY4_LEND_PACK="1", HY4_LEND_ADAPT="1")
    if cpu_pipeline:
        if any(int(env.get(v, "0")) for v in ("HY4_LANE_SMALL_FAST", "HY4_LANE_WAVE")) or "HY4_PROF" in env:
            raise ValueError("Use --cpu-pipeline without wave scheduling, small fast mode or profiling")
        env["HY4_LANE_PIPE"] = "1"
    if warm_cache:
        if (not ranked or "HY4_NO_WARMUP" in env or any(k in args for k in ("--pin-engram", "--pin-experts")) or
                any(int(env.get(v, "0")) for v in ("HY4_EG_POPULATE", "HY4_LANE_WARM", "HY4_PSTREAM",
                                                  "HY4_PIN_EXPERTS", "HY4_PIN_ENGRAM"))):
            raise ValueError("Synchronous warm-up requires unpinned ranked experts and no background warm-up")
        env.update(HY4_LANE_WARM_SYNC="3", HY4_LANE_STAGE_SLOTS="64", HY4_ENGRAM_ODIRECT="1")
    if host_stage_slots is not None:
        if type(host_stage_slots) is not int or host_stage_slots not in (32, 64, 128):
            raise ValueError("Host staging requires 32, 64 or 128 slots")
        if "HY4_FETCH" in env or int(env.get("HY4_PSTREAM", "0")):
            raise ValueError("Host staging overrides require the ordinary CPU lane")
        env["HY4_LANE_STAGE_SLOTS"] = str(host_stage_slots)
    if engram_threads is not None:
        if type(engram_threads) is not int or not 1 <= engram_threads <= 64:
            raise ValueError("Engram threads must be an integer from 1 to 64")
        env["HY4_EG_THREADS"] = str(engram_threads)
    if direct_load:
        if "--pin-experts" in args or int(env.get("HY4_PIN_EXPERTS", "0")):
            raise ValueError("Direct loading requires unpinned experts")
        env["HY4_LOAD_DIRECT"] = "1"
    if scale_index:
        if "--pin-engram" in args or any(int(env.get(k, "0")) for k in ("HY4_EG_POPULATE", "HY4_PIN_ENGRAM")):
            raise ValueError("The scale index requires direct reads without a pinned or preloaded Engram table")
        env.update(HY4_ENGRAM_ODIRECT="1", HY4_ENGRAM_SCALE_INDEX="1")
    if overlap_engram:
        if ("--pin-engram" in args or "HY4_PROF" in env or int(env.get("HY4_EG_ASYNC", "1")) == 0 or
                any(int(env.get(k, "0")) for k in ("HY4_EG_POPULATE", "HY4_PIN_ENGRAM", "HY4_PSTREAM",
                                                  "HY4_EG_SERIAL"))):
            raise ValueError("Engram overlap requires asynchronous direct reads without profiling or pinned streaming")
        env.update(HY4_ENGRAM_ODIRECT="1", HY4_EG_PREFILL="1")
    if not ranked and seed is not None:
        raise ValueError("A custom seed requires ranked placement")
    if ranked:
        seed = SEED if seed is None else seed.resolve()
        load_seed(seed)
        # A missing private file selects the chosen seed. Leave learned scores untouched.
        scores = output.with_suffix(".hot.bin")
        if scores.exists() or scores.is_symlink():
            raise ValueError("The new config needs an unused .hot.bin path")
        env.update(HY4_HOT="1", HY4_HOT_FILE=str(scores.absolute()), HY4_HOT_SEED=str(seed),
                   HY4_HOT_SWAPS="0", HY4_HOT_LEARN="0")
    cfg["log"] = str(output.absolute().with_suffix(".log"))
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--placement", choices=("ranked", "first", "calibrated", "windowed"),
                        default="ranked",
                        help="Shipped, file order, calibrated per token or calibrated per verification window")
    parser.add_argument("--seed", type=Path, help="Custom HY4HOT1 seed from hy41_seed.py for ranked placement")
    parser.add_argument("--lend", action="store_true", help="Reuse prompt-only GPU buffers during decode")
    parser.add_argument("--adaptive", action="store_true",
                        help="Lend spare KV and prompt buffers and refresh temporary slots during decode")
    parser.add_argument("--parallel-index", action="store_true",
                        help="Use parallel selection of attention positions in CUDA decode")
    parser.add_argument("--vision-cpu", action="store_true",
                        help="Encode pictures on the CPU and skip the GPU vision warm-up")
    parser.add_argument("--cpu-pipeline", action="store_true",
                        help="Schedule CPU expert projections in one queue during decode on a single NUMA node")
    parser.add_argument("--warm-cache", action="store_true",
                        help="On Linux, warm CPU experts at startup, reduce pinned staging and request direct "
                             "Engram reads")
    parser.add_argument("--overlap-engram", action="store_true",
                        help="On Linux, overlap direct Engram reads with GPU processing during prefill")
    parser.add_argument("--direct-load", action="store_true",
                        help="On Linux, keep permanent GPU weights out of the file cache during startup")
    parser.add_argument("--scale-index", action="store_true",
                        help="Index frequent BF16 Engram scales on Linux (up to 640 MiB extra RAM)")
    parser.add_argument("--engram-threads", type=int,
                        help="Request 1–64 Engram workers, capped by the available logical CPUs")
    parser.add_argument("--host-stage-slots", type=int, choices=(32, 64, 128),
                        help="Set pinned CPU staging slots without resizing the GPU arena")
    args = parser.parse_args()
    if args.seed and args.placement != "ranked":
        parser.error("--seed is only valid with ranked placement")
    seed = {"calibrated": CALIBRATED, "windowed": WINDOWED}.get(args.placement, args.seed)
    try:
        cfg = configure(json.loads(args.source.read_text(encoding="utf-8")), args.output,
                        ranked=args.placement != "first", seed=seed, lend=args.lend, adaptive=args.adaptive,
                        cpu_pipeline=args.cpu_pipeline, warm_cache=args.warm_cache,
                        overlap_engram=args.overlap_engram, direct_load=args.direct_load,
                        engram_threads=args.engram_threads, host_stage_slots=args.host_stage_slots,
                        scale_index=args.scale_index, vision_cpu=args.vision_cpu,
                        parallel_index=args.parallel_index)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
            f.write("\n")
    except (OSError, ValueError, KeyError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
