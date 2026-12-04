"""tools/mtp_from_gguf.py - the MTP draft layer's runtime files (what tools/mtp_rt.py writes) straight from a qwen4exp
GGUF that ships its NextN block (nextn_predict_layers 1: CYBER-FROST-3.8-PS's blk.48, Qwen4-35B-A3B's blk.40), so
drafting needs no second download.

    python tools/mtp_from_gguf.py --gguf <model>.gguf --out <pack>/mtp [--experts native|q2_0] [--hnorm stream|joint]

The geometry (n_embd, the expert width and count, the hyper-connection streams) is the file's own.  --experts native
keeps the GGUF's expert rows as they are (gate rows, up rows, down rows: native_expert_grouped's blob, declared in
experts.txt) - the default where the engine has a kernel for their type (the K-quants and i-quants); q2_0 requantizes
them to 2 bits as before.  Qwen4 GGUFs (llama.cpp conversion/qwen4exp.py) write hc_*_down_inject as one [down | inject]
weight: it is split here.  --hnorm stream normalizes the hidden input once per hyper-connection stream, as llama.cpp's
qwen4exp graph does (the default for such files); joint keeps one norm over all streams (the earlier files' default).

The block's tensors are dequantized (gguf-py) and written as the drafter reads them (src/core/mtp.cpp):
  experts.bin   the 512 routed experts as Q2_0 blobs (gate/up rows interleaved, then down; codes, then scales) - the
                drafter's only expert format.  A draft's quality only moves the acceptance rate: every drafted token is
                checked by the model itself, so the answer is the same with or without the drafter.
  dense.bin     the projections as Q8_0, the hyper-connection and router weights as BF16, the norms as F32
  dense.txt     one line per tensor: name kind rows cols offset bytes

The GGUF holds the trunk's norms with the Gemma "+1" already applied (llama.cpp's converter); the NextN block's two
input norms (enorm, hnorm) are taken as stored too (--input-norms-plus-one adds it, for a file that kept the raw
gammas).  eh_proj is [embedding | hidden] along its input (--eh-order hidden-first for the other order).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_gguf_py  # noqa: E402
add_gguf_py()
import gguf  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

from mtp_rt import blob_of, q8_0  # noqa: E402  (the runtime layout, ggml's Q8_0 rounding)

H, FF, NE, HC = 2560, 640, 512, 4   # Qwen3.8-Flash-Next's; main() takes the file's own
NATIVE_TYPES = set(range(10, 15)) | set(range(16, 24)) | {29}   # the types native_expert_grouped has kernels for


def q2_0(w: np.ndarray) -> np.ndarray:
    """tools/mtp_pack.py's Q2_0 (64-value blocks, grid {-1,0,1,2} x d, the scale chosen per block for the least squared
    error) - kept here so this tool needs no BF16 checkpoint."""
    x = w.reshape(-1, 64).astype(np.float32)
    amax = np.abs(x).max(axis=1, keepdims=True)
    best_err = np.full((x.shape[0], 1), np.inf, dtype=np.float32)
    best_d = np.zeros_like(amax)
    for f in np.linspace(0.5, 1.0, 17, dtype=np.float32):
        d = amax * f
        inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
        q = np.clip(np.rint(x * inv), -1, 2)
        err = ((q * d - x) ** 2).sum(axis=1, keepdims=True)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_d = np.where(better, d, best_d)
    d16 = best_d.astype(np.float16)
    d = d16.astype(np.float32)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    codes = (np.clip(np.rint(x * inv), -1, 2) + 1).astype(np.uint8)
    c = codes.reshape(-1, 16, 4)
    packed = (c[:, :, 0] | (c[:, :, 1] << 2) | (c[:, :, 2] << 4) | (c[:, :, 3] << 6)).astype(np.uint8)
    out = np.empty((x.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.reshape(-1)


def bf16(x: np.ndarray) -> bytes:
    """float32 -> BF16, round to nearest even."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).tobytes()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the model's GGUF (the shard holding the NextN block)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eh-order", choices=("emb-first", "hidden-first"), default="emb-first")
    ap.add_argument("--input-norms-plus-one", action="store_true")
    ap.add_argument("--experts", choices=("auto", "native", "q2_0"), default="auto",
                    help="native: the GGUF's own expert rows; q2_0: requantized to 2 bits; auto: native where supported")
    ap.add_argument("--draft-vocab", default="auto",
                    help="the draft head's token subset to copy into --out as draft_vocab.bin (auto: data/draft_vocab-qwen4.bin "
                         "for a Qwen4 file; none: the full vocabulary)")
    ap.add_argument("--hnorm", choices=("auto", "stream", "joint"), default="auto",
                    help="the hidden input's norm: per hyper-connection stream (llama.cpp's qwen4exp graph) or joint")
    a = ap.parse_args()
    t0 = time.time()
    global H, FF, NE, HC
    r = gguf.GGUFReader(a.gguf)
    arch = str(bytes(r.fields["general.architecture"].parts[-1]), "utf-8")
    kv = lambda k: int(r.fields[f"{arch}.{k}"].parts[-1][0]) if f"{arch}.{k}" in r.fields else None  # noqa: E731
    nextn, blocks = kv("nextn_predict_layers"), kv("block_count")
    if arch != "qwen4exp" or not nextn or not blocks:
        print(f"{a.gguf}: not a qwen4exp GGUF with a NextN block (architecture {arch}, nextn_predict_layers {nextn})")
        return 2
    b = blocks - nextn
    tens = {t.name: t for t in r.tensors}
    H, FF, NE = kv("embedding_length"), kv("expert_feed_forward_length"), kv("expert_count")
    HC = kv("hyper_connection.count") or 4
    merged = f"blk.{b}.hc_attn_down_inject.weight" in tens
    hnorm = a.hnorm if a.hnorm != "auto" else ("stream" if merged else "joint")

    def f32(name: str) -> np.ndarray:
        t = tens[f"blk.{b}.{name}"]
        return np.asarray(dequantize(np.asarray(t.data), t.tensor_type), dtype=np.float32).reshape(
            [int(x) for x in reversed(t.shape)])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # ---- the experts: per expert, so the whole block never sits in RAM as float32
    gate_t, up_t, down_t = (tens[f"blk.{b}.ffn_{k}_exps.weight"] for k in ("gate", "up", "down"))
    raw = [np.asarray(t.data) for t in (gate_t, up_t, down_t)]
    gu_type, d_type = int(gate_t.tensor_type), int(down_t.tensor_type)
    native_ok = gu_type == int(up_t.tensor_type) and gu_type in NATIVE_TYPES and (d_type in NATIVE_TYPES or d_type == 6)
    if a.experts == "native" and not native_ok:
        print(f"--experts native: no native kernel for gate/up type {gu_type}, down type {d_type} (use a K-quant file)")
        return 2
    native = a.experts == "native" or (a.experts == "auto" and native_ok)
    blob = 0
    if native:   # the GGUF's rows unchanged: expert e's gate rows, then its up rows, then its down rows
        rows = [np.ascontiguousarray(x).reshape(NE, -1) for x in raw]
        blob = sum(x.shape[1] for x in rows)
        with open(out / "experts.bin.tmp", "wb") as f:
            for e in range(NE):
                for x in rows:
                    f.write(x[e].tobytes())
        (out / "experts.txt").write_text(
            f"format native\ngu_type {gu_type}\nd_type {d_type}\nn_expert {NE}\nn_embd {H}\nn_ff {FF}\n"
            f"blob_bytes {blob}\nhnorm {hnorm}\n", encoding="utf-8")
    else:
        (out / "experts.txt").write_text(f"format s2\nhnorm {hnorm}\n", encoding="utf-8")
    with open(out / "experts.bin.tmp", "ab" if native else "wb") as f:
        for e in (range(0) if native else range(NE)):
            g = dequantize(raw[0][e], gate_t.tensor_type).reshape(FF, H)
            u = dequantize(raw[1][e], up_t.tensor_type).reshape(FF, H)
            d = dequantize(raw[2][e], down_t.tensor_type).reshape(H, FF)
            gu = q2_0(np.concatenate([g, u], axis=0)).reshape(2 * FF, H // 64 * 18)
            dn = q2_0(d).reshape(H, FF // 64 * 18)
            f.write(blob_of(gu, dn, H, FF))
            if (e + 1) % 128 == 0:
                print(f"  experts {e + 1}/{NE} ({time.time() - t0:.0f} s)", flush=True)
    (out / "experts.bin.tmp").replace(out / "experts.bin")
    # ---- the rest, by the drafter's names
    def pair(merged_name: str, a_name: str, b_name: str):
        """[a | b] merged along the output rows (llama.cpp's create_merged): (a, b), b being the last HC rows."""
        if f"blk.{b}.{merged_name}" in tens:
            m = f32(merged_name)
            return m[:-HC], m[-HC:]
        return f32(a_name), f32(b_name)
    hc_attn_down, hc_attn_inject = pair("hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight")
    hc_ffn_down, hc_ffn_inject = pair("hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight")
    eh = f32("nextn.eh_proj.weight")                     # (H, 2H): rows out, columns in
    emb, hid = (eh[:, :H], eh[:, H:]) if a.eh_order == "emb-first" else (eh[:, H:], eh[:, :H])
    plus = 1.0 if a.input_norms_plus_one else 0.0
    dense = [
        ("fc_embedding.weight", "q8_0", emb), ("fc_hidden.weight", "q8_0", hid),
        ("pre_fc_norm_embedding.weight", "f32", f32("nextn.enorm.weight") + plus),
        ("pre_fc_norm_hidden.weight", "f32", f32("nextn.hnorm.weight") + plus),
        ("self_attn.q_proj.weight", "q8_0", f32("attn_q.weight")),
        ("self_attn.k_proj.weight", "q8_0", f32("attn_k.weight")),
        ("self_attn.v_proj.weight", "q8_0", f32("attn_v.weight")),
        ("self_attn.o_proj.weight", "q8_0", f32("attn_output.weight")),
        ("self_attn.q_norm.weight", "f32", f32("attn_q_norm.weight")),
        ("self_attn.k_norm.weight", "f32", f32("attn_k_norm.weight")),
        ("attn_hyper_connection.hc_norm.weight", "f32", f32("hc_attn_norm.weight")),
        ("attn_hyper_connection.input_mix_weight_down.weight", "bf16", hc_attn_down),
        ("attn_hyper_connection.input_mix_weight_up.weight", "bf16", f32("hc_attn_up.weight")),
        ("attn_hyper_connection.block_inject_weight.weight", "bf16", hc_attn_inject),
        ("mlp_hyper_connection.hc_norm.weight", "f32", f32("hc_ffn_norm.weight")),
        ("mlp_hyper_connection.input_mix_weight_down.weight", "bf16", hc_ffn_down),
        ("mlp_hyper_connection.input_mix_weight_up.weight", "bf16", f32("hc_ffn_up.weight")),
        ("mlp_hyper_connection.block_inject_weight.weight", "bf16", hc_ffn_inject),
        ("hyper_connection_mixer.hc_norm.weight", "f32", f32("nextn.hc_head_norm.weight")),
        ("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", f32("nextn.hc_head_down.weight")),
        ("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", f32("nextn.hc_head_up.weight")),
        ("mlp.gate.weight", "bf16", f32("ffn_gate_inp.weight")),
        ("mlp.shared_expert.gate_proj.weight", "q8_0", f32("ffn_gate_shexp.weight")),
        ("mlp.shared_expert.up_proj.weight", "q8_0", f32("ffn_up_shexp.weight")),
        ("mlp.shared_expert.down_proj.weight", "q8_0", f32("ffn_down_shexp.weight")),
        ("mlp.shared_expert_gate.weight", "bf16", f32("ffn_gate_inp_shexp.weight").reshape(1, -1)),
    ]
    lines, off = [], 0
    with open(out / "dense.bin", "wb") as f:
        for name, kind, x in dense:
            x = np.asarray(x, dtype=np.float32)
            if x.ndim == 1:
                rows, cols = 1, x.size
            else:
                rows, cols = x.shape[0], int(np.prod(x.shape[1:]))
            raw_b = q8_0(x.reshape(rows, cols)) if kind == "q8_0" else bf16(x) if kind == "bf16" else x.tobytes()
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(raw_b)
            lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw_b)}")
            off += len(raw_b)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # the draft head's token subset: the drafter scores only these rows of the head (a ~8x smaller read a draft step)
    dv = a.draft_vocab
    if dv == "auto":
        dv = str(Path(__file__).resolve().parent.parent / "data" / "draft_vocab-qwen4.bin") if merged else "none"
    if dv != "none":
        import shutil
        shutil.copyfile(dv, out / "draft_vocab.bin")
        print(f"draft vocabulary: {Path(dv).name} -> {out / 'draft_vocab.bin'}")
    elif (out / "draft_vocab.bin").exists():
        (out / "draft_vocab.bin").unlink()
    print(f"MTP draft layer from blk.{b} of {Path(a.gguf).name} (n_embd {H}, {NE} experts x {FF}, experts "
          f"{'native ' + str(gu_type) + '/' + str(d_type) if native else 'q2_0'}, hnorm {hnorm}): experts.bin {(out / 'experts.bin').stat().st_size} B, "
          f"dense.bin {off} B, {len(lines)} tensors -> {out} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
