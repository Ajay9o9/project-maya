"""Build a Hy4.1-Flash Maya-M hot expert seed from a local --profile-out file."""
import argparse
import math
from pathlib import Path
import struct

PRIOR = Path(__file__).resolve().parents[2] / "data/hy4-hot-seed/hy4-expert-hot-Hy4-Flash-Maya-M.bin"
LAYERS, EXPERTS, PICKS = 42, 512, 16
HEADER = struct.pack("<8sii", b"HY4HOT1", LAYERS, EXPERTS)
COUNTS = struct.Struct(f"<{LAYERS * EXPERTS}I")
SCORES = struct.Struct(f"<{LAYERS * EXPERTS}f")


def load_seed(path):
    with path.open("rb") as f:
        if f.read(len(HEADER)) != HEADER:
            raise ValueError("Expected a 42-layer, 512-expert HY4HOT1 seed")
        raw = f.read(SCORES.size + 1)
    if len(raw) != SCORES.size:
        raise ValueError("Incorrect seed length")
    values = SCORES.unpack(raw)
    if not all(math.isfinite(v) and v >= 0 for v in values) or not any(values[EXPERTS:]):
        raise ValueError("Expected finite nonnegative scores with a positive routed expert score")
    return values


def counts(path):
    with path.open("rb") as f:
        raw = f.read(COUNTS.size + 1)
    if len(raw) != COUNTS.size:
        raise ValueError("Expected 42 x 512 unsigned 32-bit --profile-out counters")
    return COUNTS.unpack(raw)


def build_seed(profile, *, start=None, prior=PRIOR, prior_weight=0.30):
    """Subtract a same-session snapshot to exclude warm-up. Normalize to 1024 routed rows."""
    if not 0 <= prior_weight <= 1:
        raise ValueError("Prior weight must be between 0 and 1")
    active = counts(profile)
    if start is not None:
        active = [end - begin for end, begin in zip(active, counts(start))]
    if min(active) < 0 or any(active[:EXPERTS]):
        raise ValueError("Invalid counter delta or nonzero counts in the dense first layer")
    totals = [sum(active[i:i + EXPERTS]) for i in range(EXPERTS, len(active), EXPERTS)]
    if not totals[0] or totals[0] % PICKS or len(set(totals)) != 1:
        raise ValueError("Expected the same positive number of 16-way routes in each expert layer")
    base = load_seed(prior)
    n, m = sum(active), sum(base)
    scale = 1024 * (LAYERS - 1) * PICKS
    values = [scale * ((1 - prior_weight) * v / n + prior_weight * q / m) for v, q in zip(active, base)]
    return HEADER + SCORES.pack(*values), totals[0] // PICKS


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("profile", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--start", type=Path, help="Earlier snapshot from this run, e.g. after warm-up")
    cli.add_argument("--prior", type=Path, default=PRIOR)
    cli.add_argument("--prior-weight", type=float, default=0.30)
    args = cli.parse_args()
    try:
        data, rows = build_seed(args.profile, start=args.start, prior=args.prior, prior_weight=args.prior_weight)
        with args.output.open("xb") as f:
            f.write(data)
        print(f"Wrote {args.output} from {rows} routed rows")
    except (OSError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
