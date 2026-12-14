#!/usr/bin/env python3
"""Deterministic tiny DeepSeek-V4.1 PyTorch + Contract E1 reference & golden generator."""

import json
import math
import os
import struct
import sys
import numpy as np
import torch
from safetensors.torch import save_file

# Contract E1 tables
E2M1_VALS = np.array(
    [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0,
     0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0],
    dtype=np.float32,
)

def build_e4m3_table():
    tbl = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 15 and m == 7:
            tbl[b] = np.nan
        elif e == 0:
            tbl[b] = s * (m / 8.0) * (2.0 ** -6)
        else:
            tbl[b] = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
    return tbl

E4M3_TABLE = build_e4m3_table()
E8M0_TABLE = np.array([2.0 ** (i - 127) if i < 255 else np.nan for i in range(256)], dtype=np.float32)

def e4m3_encode_np(arr: np.ndarray) -> np.ndarray:
    flat = arr.ravel().astype(np.float32)
    out = np.zeros(flat.shape[0], dtype=np.uint8)
    for idx, v in enumerate(flat):
        if np.isnan(v):
            out[idx] = 0x7F
            continue
        sign = 0x80 if np.signbit(v) else 0x00
        av = abs(float(v))
        if av >= 448.0:
            out[idx] = sign | 0x7E
        elif av < 0.015625:
            scaled = av * 512.0
            fl = math.floor(scaled)
            frac = scaled - fl
            m = int(fl)
            if frac > 0.5 or (frac == 0.5 and (m & 1) != 0):
                m += 1
            out[idx] = sign | (0x08 if m >= 8 else m)
        else:
            u = struct.unpack("<I", struct.pack("<f", av))[0]
            exp_f = ((u >> 23) & 0xFF) - 127
            mant_f = u & 0x7FFFFF
            m3 = mant_f >> 20
            rem = mant_f & 0xFFFFF
            if rem > 0x80000 or (rem == 0x80000 and (m3 & 1) != 0):
                m3 += 1
                if m3 == 8:
                    m3 = 0
                    exp_f += 1
            e4 = exp_f + 7
            if e4 > 15 or (e4 == 15 and m3 == 7):
                out[idx] = sign | 0x7E
            else:
                out[idx] = sign | ((e4 << 3) | m3)
    return out.reshape(arr.shape)

def pow2_ceil_ue8m0(amax: float, mult: float) -> int:
    val = max(amax * mult, 2.0 ** -126)
    e = math.ceil(math.log2(val))
    return max(0, min(254, e + 127))

def act_quant_fp8(x: np.ndarray):
    M, K = x.shape
    kb = K // 32
    q = np.zeros((M, K), dtype=np.uint8)
    s = np.zeros((M, kb), dtype=np.float32)
    for m in range(M):
        for b in range(kb):
            blk = x[m, b * 32:(b + 1) * 32]
            amax = max(1e-4, float(np.max(np.abs(blk))))
            sb = pow2_ceil_ue8m0(amax, 1.0 / 448.0)
            sc = float(E8M0_TABLE[sb])
            s[m, b] = sc
            q[m, b * 32:(b + 1) * 32] = e4m3_encode_np(blk * np.float32(1.0 / sc))
    return q, s

def linear_fp8(x: np.ndarray, w_q: np.ndarray, w_s: np.ndarray) -> np.ndarray:
    a_q, a_s = act_quant_fp8(x)
    M, K = a_q.shape
    N = w_q.shape[0]
    kb = K // 32
    a_f = E4M3_TABLE[a_q].reshape(M, kb, 32).astype(np.float64)
    w_f = E4M3_TABLE[w_q].reshape(N, kb, 32).astype(np.float64)
    # w_s has shape [ceil(N/32), kb]
    w_s_exp = np.repeat(w_s, 32, axis=0)[:N, :]
    a_scaled = a_f * a_s[:, :, None].astype(np.float64)
    w_scaled = w_f * w_s_exp[:, :, None].astype(np.float64)
    out = np.einsum("mkd,nkd->mn", a_scaled, w_scaled)
    return out.astype(np.float32)

def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    return (x * inv.astype(np.float32)) * w

def swiglu_np(gate: np.ndarray, up: np.ndarray, limit: float) -> np.ndarray:
    if limit > 0.0:
        gate = np.minimum(gate, limit)
        up = np.clip(up, -limit, limit)
    sig = 1.0 / (1.0 + np.exp(-gate))
    return (gate * sig) * up

def expert_fp4_swiglu(x: np.ndarray, w1_c, w1_s, w2_c, w2_s, w3_c, w3_s, rw: float, limit: float) -> np.ndarray:
    def unpack_fp4(c, s, N, K):
        lo = c & 0xF
        hi = (c >> 4) & 0xF
        codes = np.empty((N, K), dtype=np.float32)
        codes[:, 0::2] = E2M1_VALS[lo]
        codes[:, 1::2] = E2M1_VALS[hi]
        sc = E8M0_TABLE[s].reshape(N, K // 32, 1)
        return (codes.reshape(N, K // 32, 32) * sc).reshape(N, K)

    D = x.shape[-1]
    FF = w1_c.shape[0]
    w1 = unpack_fp4(w1_c, w1_s, FF, D).astype(np.float64)
    w3 = unpack_fp4(w3_c, w3_s, FF, D).astype(np.float64)
    w2 = unpack_fp4(w2_c, w2_s, D, FF).astype(np.float64)
    x64 = x.astype(np.float64)
    gate = (x64 @ w1.T).astype(np.float32)
    up = (x64 @ w3.T).astype(np.float32)
    hid = swiglu_np(gate, up, limit).astype(np.float64)
    out = (hid @ w2.T).astype(np.float32)
    return out * rw

def precompute_rope(rd: int, max_s: int, theta: float, orig_len: int, factor: float, beta_fast: float, beta_slow: float):
    half = rd // 2
    inv_freq = np.zeros(half, dtype=np.float64)
    for i in range(half):
        base = 1.0 / (theta ** ((2.0 * i) / rd))
        if orig_len > 0 and factor > 1.0:
            def find_corr(n_rot):
                return (rd * math.log(orig_len / (n_rot * 2.0 * math.pi))) / (2.0 * math.log(theta))
            low = math.floor(find_corr(beta_fast))
            high = math.ceil(find_corr(beta_slow))
            span = max(high - low, 1e-3)
            ramp = min(1.0, max(0.0, (i - low) / span))
            inv_freq[i] = (1.0 - ramp) * (base / factor) + ramp * base
        else:
            inv_freq[i] = base
    mscale = (0.1 * math.log(factor) + 1.0) if (orig_len > 0 and factor > 1.0) else 1.0
    pos = np.arange(max_s, dtype=np.float64)[:, None]
    ang = pos * inv_freq[None, :]
    return (np.cos(ang) * mscale).astype(np.float32), (np.sin(ang) * mscale).astype(np.float32)

def yarn_rope(x: np.ndarray, cos_t: np.ndarray, sin_t: np.ndarray, rd: int, inverse: bool = False) -> np.ndarray:
    # x: [S, H, D]
    half = rd // 2
    out = x.copy()
    x0 = x[:, :, :half]
    x1 = x[:, :, half:rd]
    c = cos_t[:, None, :]
    sv = -sin_t[:, None, :] if inverse else sin_t[:, None, :]
    out[:, :, :half] = x0 * c - x1 * sv
    out[:, :, half:rd] = x0 * sv + x1 * c
    return out

def hc_split_sinkhorn(mixes: np.ndarray, scale: np.ndarray, base: np.ndarray, hc_mult: int, iters: int, eps: float):
    N_tok = mixes.shape[0]
    pre = 1.0 / (1.0 + np.exp(-(mixes[:, :hc_mult] * scale[0] + base[:hc_mult])))
    post = 2.0 / (1.0 + np.exp(-(mixes[:, hc_mult:2*hc_mult] * scale[1] + base[hc_mult:2*hc_mult])))
    c_raw = mixes[:, 2*hc_mult:] * scale[2] + base[2*hc_mult:]
    c_raw = c_raw.reshape(N_tok, hc_mult, hc_mult)
    c_raw = c_raw - np.max(c_raw, axis=(1, 2), keepdims=True)
    comb = np.exp(c_raw)
    for _ in range(iters):
        comb = comb / (np.sum(comb, axis=2, keepdims=True) + eps)
        comb = comb / (np.sum(comb, axis=1, keepdims=True) + eps)
    return pre.astype(np.float32), post.astype(np.float32), comb.astype(np.float32)

def moe_gate_topk(logits: np.ndarray, bias: np.ndarray, topk: int, route_scale: float):
    M, E = logits.shape
    sp = np.where(logits > 20.0, logits, np.log1p(np.exp(np.clip(logits, -80.0, 20.0))))
    scores = np.sqrt(np.maximum(sp, 0.0))
    biased = scores + bias[None, :]
    idx = np.zeros((M, topk), dtype=np.int32)
    w = np.zeros((M, topk), dtype=np.float32)
    for m in range(M):
        order = sorted(range(E), key=lambda e: (-biased[m, e], e))[:topk]
        idx[m] = order
        sel = scores[m, order]
        wsum = float(np.sum(sel))
        w[m] = sel * (route_scale / wsum if wsum > 0 else 0.0)
    return w, idx

def sparse_attn_np(q: np.ndarray, kv: np.ndarray, topk_idxs: np.ndarray, scale: float) -> np.ndarray:
    # q: [M, H, D], kv: [S, D], topk_idxs: [M, topk]
    M, H, D = q.shape
    out = np.zeros_like(q)
    for m in range(M):
        idxs = [p for p in topk_idxs[m] if p >= 0]
        if not idxs:
            continue
        k_sel = kv[idxs]  # [L, D]
        for h in range(H):
            sc = (k_sel @ q[m, h]) * scale
            mx = np.max(sc)
            p = np.exp(sc - mx).astype(np.float32)
            u32 = p.view(np.uint32)
            u32 = (u32 + 0x7FFF + ((u32 >> 16) & 1)) & 0xFFFF0000
            p = u32.view(np.float32)
            out[m, h] = (p[:, None] * k_sel).sum(axis=0) / np.sum(p)
    return out

def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/tiny_v41"
    os.makedirs(out_dir, exist_ok=True)

    cfg = {
        "vocab_size": 256,
        "hidden_size": 128,
        "moe_intermediate_size": 64,
        "n_layers": 4,
        "n_mtp_layers": 1,
        "n_heads": 4,
        "head_dim": 64,
        "qk_rope_head_dim": 32,
        "q_lora_rank": 64,
        "o_lora_rank": 32,
        "o_groups": 2,
        "n_routed_experts": 8,
        "n_activated_experts": 2,
        "dspark_n_routed_experts": 4,
        "dspark_n_activated_experts": 2,
        "dspark_block_size": 3,
        "dspark_noise_token_id": 0,
        "dspark_markov_rank": 32,
        "dspark_target_layer_ids": [2, 3],
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-4,
        "norm_eps": 1e-6,
        "swiglu_limit": 7.0,
        "route_scale": 1.0,
        "window_size": 16,
        "compress_ratios": [0, 2, 1, 1, 0],
        "kv_source_layers": [1, 2],
        "index_source_layers": [1, 2, 3],
        "index_n_heads": 4,
        "index_head_dim": 32,
        "index_topk": 8,
        "candidate_source_layer": 2,
        "candidate_topk_blocks": 4,
        "candidate_block_size": 2,
        "rope_theta": 10000.0,
        "compress_rope_theta": 10000.0,
        "original_seq_len": 4096,
        "rope_factor": 40.0,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "engram_layer_ids": [1],
        "engram_num_embeddings": [128],
        "engram_max_ngram_size": 3,
        "engram_n_heads": 2,
        "engram_head_dim": 32,
        "engram_pad_token_id": 0,
        "engram_compressed_vocab_size": 256,
        "max_seq_len": 64,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    rng = np.random.default_rng(12345)
    D, FF, V = cfg["hidden_size"], cfg["moe_intermediate_size"], cfg["vocab_size"]
    hc = cfg["hc_mult"]
    H, HD, RD = cfg["n_heads"], cfg["head_dim"], cfg["qk_rope_head_dim"]
    q_lora, o_lora, o_groups = cfg["q_lora_rank"], cfg["o_lora_rank"], cfg["o_groups"]

    tensors = {}
    def add_fp8(name, N, K, std=0.05):
        w_q = rng.choice(np.array([0x00, 0x30, 0x38, 0x34, 0xB0, 0xB8, 0xB4, 0x28], dtype=np.uint8), size=(N, K))
        nb = (N + 31) // 32
        kb = K // 32
        w_s = np.full((nb, kb), std, dtype=np.float32)
        tensors[name + ".weight"] = torch.from_numpy(w_q).view(torch.float8_e4m3fn)
        tensors[name + ".scale"] = torch.from_numpy(w_s)
        return w_q, w_s

    def add_fp4_expert(prefix, D_in, FF_in):
        def mk(r, c):
            codes = rng.integers(0, 256, size=(r, c // 2), dtype=np.uint8)
            scales = np.full((r, c // 32), 122, dtype=np.uint8)
            return codes, scales
        w1_c, w1_s = mk(FF_in, D_in)
        w2_c, w2_s = mk(D_in, FF_in)
        w3_c, w3_s = mk(FF_in, D_in)
        tensors[prefix + ".w1.weight"] = torch.from_numpy(w1_c)
        tensors[prefix + ".w1.scale"] = torch.from_numpy(w1_s)
        tensors[prefix + ".w2.weight"] = torch.from_numpy(w2_c)
        tensors[prefix + ".w2.scale"] = torch.from_numpy(w2_s)
        tensors[prefix + ".w3.weight"] = torch.from_numpy(w3_c)
        tensors[prefix + ".w3.scale"] = torch.from_numpy(w3_s)
        return (w1_c, w1_s, w2_c, w2_s, w3_c, w3_s)

    embed_w = rng.normal(0.0, 0.1, size=(V, D)).astype(np.float32)
    norm_w = np.ones(D, dtype=np.float32)
    tensors["embed.weight"] = torch.from_numpy(embed_w)
    tensors["norm.weight"] = torch.from_numpy(norm_w)
    head_w = add_fp8("head", V, D, 0.05)

    mix_rows = 2 * hc + hc * hc
    layers = []
    for l in range(cfg["n_layers"]):
        p = f"layers.{l}"
        lw = {}
        lw["attn_hc_mix"] = rng.normal(0.0, 0.02, size=(mix_rows, hc * D)).astype(np.float32)
        lw["attn_hc_scale"] = np.array([0.1, 0.1, 0.1], dtype=np.float32)
        lw["attn_hc_base"] = np.zeros(mix_rows, dtype=np.float32)
        lw["ffn_hc_mix"] = rng.normal(0.0, 0.02, size=(mix_rows, hc * D)).astype(np.float32)
        lw["ffn_hc_scale"] = np.array([0.1, 0.1, 0.1], dtype=np.float32)
        lw["ffn_hc_base"] = np.zeros(mix_rows, dtype=np.float32)
        for k, v in lw.items():
            name = f"{p}.{k}.weight" if "mix" in k else f"{p}.{k}"
            tensors[name] = torch.from_numpy(v)

        lw["attn_norm"] = np.ones(D, dtype=np.float32)
        lw["q_norm"] = np.ones(q_lora, dtype=np.float32)
        lw["ffn_norm"] = np.ones(D, dtype=np.float32)
        tensors[f"{p}.attn_norm.weight"] = torch.from_numpy(lw["attn_norm"])
        tensors[f"{p}.attn.q_norm.weight"] = torch.from_numpy(lw["q_norm"])
        tensors[f"{p}.ffn_norm.weight"] = torch.from_numpy(lw["ffn_norm"])

        lw["wq_a"] = add_fp8(f"{p}.attn.wq_a", q_lora, D, 0.04)
        lw["wq_b"] = add_fp8(f"{p}.attn.wq_b", H * HD, q_lora, 0.04)
        lw["wkv"] = add_fp8(f"{p}.attn.wkv", HD, D, 0.04)

        # Grouped wo_a: [o_lora, (H/o_groups)*HD], scale [o_groups * ceil((o_lora/o_groups)/32), ...]
        in_g = (H // o_groups) * HD
        out_g = o_lora // o_groups
        wo_a_q = rng.choice(np.array([0x00, 0x30, 0x38, 0xB0, 0xB8], dtype=np.uint8), size=(o_lora, in_g))
        wo_a_s = np.full((o_groups * ((out_g + 31) // 32), in_g // 32), 0.04, dtype=np.float32)
        tensors[f"{p}.attn.wo_a.weight"] = torch.from_numpy(wo_a_q).view(torch.float8_e4m3fn)
        tensors[f"{p}.attn.wo_a.scale"] = torch.from_numpy(wo_a_s)
        lw["wo_a"] = (wo_a_q, wo_a_s)
        lw["wo_b"] = add_fp8(f"{p}.attn.wo_b", D, o_lora, 0.04)

        if l in cfg["index_source_layers"]:
            lw["idx_wq"] = add_fp8(f"{p}.attn.indexer.wq", cfg["index_n_heads"] * cfg["index_head_dim"], D, 0.04)
            lw["idx_wk"] = add_fp8(f"{p}.attn.indexer.wk", cfg["index_head_dim"], D, 0.04)

        lw["gate_w"] = rng.normal(0.0, 0.1, size=(cfg["n_routed_experts"], D)).astype(np.float32)
        lw["gate_bias"] = np.zeros(cfg["n_routed_experts"], dtype=np.float32)
        tensors[f"{p}.moe.gate.weight"] = torch.from_numpy(lw["gate_w"])
        tensors[f"{p}.moe.gate.bias"] = torch.from_numpy(lw["gate_bias"])

        lw["experts"] = [add_fp4_expert(f"{p}.moe.experts.{e}", D, FF) for e in range(cfg["n_routed_experts"])]
        lw["shared_w1"] = add_fp8(f"{p}.moe.shared_experts.w1", FF, D, 0.04)
        lw["shared_w2"] = add_fp8(f"{p}.moe.shared_experts.w2", D, FF, 0.04)
        lw["shared_w3"] = add_fp8(f"{p}.moe.shared_experts.w3", FF, D, 0.04)
        layers.append(lw)

    # Engram
    eng_dim = cfg["engram_n_heads"] * cfg["engram_head_dim"]
    eng_n = cfg["engram_num_embeddings"][0]
    eng_table_q = rng.choice(np.array([0x38, 0xB8], dtype=np.uint8), size=(eng_n, eng_dim))
    eng_table_s = np.full((eng_n, eng_dim // 32), 0.05, dtype=np.float32)
    tensors["engram.0.table.weight"] = torch.from_numpy(eng_table_q).view(torch.float8_e4m3fn)
    tensors["engram.0.table.scale"] = torch.from_numpy(eng_table_s)
    eng_wkv = add_fp8("engram.0.wkv", 2 * D, eng_dim, 0.04)
    eng_qw = np.ones(D, dtype=np.float32)
    eng_kw = np.ones(D, dtype=np.float32)
    tensors["engram.0.q_w"] = torch.from_numpy(eng_qw)
    tensors["engram.0.k_w"] = torch.from_numpy(eng_kw)

    eng_mults = [int(x) | 1 for x in rng.integers(1, 2**62, size=cfg["engram_max_ngram_size"], dtype=np.uint64)]
    with open(os.path.join(out_dir, "engram_hash.bin"), "wb") as f:
        f.write(struct.pack("<IIII", 0x454E4748, 1, 1, cfg["engram_max_ngram_size"]))
        for m in eng_mults:
            f.write(struct.pack("<Q", m))

    # DSpark MTP
    dw = {}
    p = "mtp.0"
    dw["attn_norm"] = np.ones(D, dtype=np.float32)
    dw["q_norm"] = np.ones(q_lora, dtype=np.float32)
    dw["ffn_norm"] = np.ones(D, dtype=np.float32)
    tensors[f"{p}.attn_norm.weight"] = torch.from_numpy(dw["attn_norm"])
    tensors[f"{p}.attn.q_norm.weight"] = torch.from_numpy(dw["q_norm"])
    tensors[f"{p}.ffn_norm.weight"] = torch.from_numpy(dw["ffn_norm"])
    dw["wq_a"] = add_fp8(f"{p}.attn.wq_a", q_lora, D, 0.04)
    dw["wq_b"] = add_fp8(f"{p}.attn.wq_b", H * HD, q_lora, 0.04)
    dw["wkv"] = add_fp8(f"{p}.attn.wkv", HD, D, 0.04)
    dw_wo_a_q = rng.choice(np.array([0x00, 0x30, 0x38, 0xB0, 0xB8], dtype=np.uint8), size=(o_lora, in_g))
    dw_wo_a_s = np.full((o_groups * ((out_g + 31) // 32), in_g // 32), 0.04, dtype=np.float32)
    tensors[f"{p}.attn.wo_a.weight"] = torch.from_numpy(dw_wo_a_q).view(torch.float8_e4m3fn)
    tensors[f"{p}.attn.wo_a.scale"] = torch.from_numpy(dw_wo_a_s)
    dw["wo_a"] = (dw_wo_a_q, dw_wo_a_s)
    dw["wo_b"] = add_fp8(f"{p}.attn.wo_b", D, o_lora, 0.04)
    dw["gate_w"] = rng.normal(0.0, 0.1, size=(cfg["dspark_n_routed_experts"], D)).astype(np.float32)
    dw["gate_bias"] = np.zeros(cfg["dspark_n_routed_experts"], dtype=np.float32)
    tensors[f"{p}.moe.gate.weight"] = torch.from_numpy(dw["gate_w"])
    tensors[f"{p}.moe.gate.bias"] = torch.from_numpy(dw["gate_bias"])
    dw["experts"] = [add_fp4_expert(f"{p}.moe.experts.{e}", D, FF) for e in range(cfg["dspark_n_routed_experts"])]
    dw["shared_w1"] = add_fp8(f"{p}.moe.shared_experts.w1", FF, D, 0.04)
    dw["shared_w2"] = add_fp8(f"{p}.moe.shared_experts.w2", D, FF, 0.04)
    dw["shared_w3"] = add_fp8(f"{p}.moe.shared_experts.w3", FF, D, 0.04)
    dw["hidden_proj"] = rng.normal(0.0, 0.05, size=(D, len(cfg["dspark_target_layer_ids"]) * D)).astype(np.float32)
    dw["markov_u"] = rng.normal(0.0, 0.05, size=(cfg["dspark_markov_rank"], D)).astype(np.float32)
    dw["markov_v"] = rng.normal(0.0, 0.05, size=(V, cfg["dspark_markov_rank"])).astype(np.float32)
    dw["conf_w"] = rng.normal(0.0, 0.1, size=(D,)).astype(np.float32)
    dw["conf_b"] = np.array([0.0], dtype=np.float32)
    tensors[f"{p}.hidden_proj.weight"] = torch.from_numpy(dw["hidden_proj"])
    tensors[f"{p}.markov_u.weight"] = torch.from_numpy(dw["markov_u"])
    tensors[f"{p}.markov_v.weight"] = torch.from_numpy(dw["markov_v"])
    tensors[f"{p}.conf.weight"] = torch.from_numpy(dw["conf_w"])
    tensors[f"{p}.conf.bias"] = torch.from_numpy(dw["conf_b"])

    save_file(tensors, os.path.join(out_dir, "model.safetensors"))
    index_json = {"metadata": {}, "weight_map": {k: "model.safetensors" for k in tensors.keys()}}
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump(index_json, f, indent=2)

    # Run Python reference forward pass
    rope_cos, rope_sin = precompute_rope(RD, cfg["max_seq_len"], cfg["rope_theta"], 0, 1.0, 32.0, 1.0)
    comp_cos, comp_sin = precompute_rope(RD, cfg["max_seq_len"], cfg["compress_rope_theta"],
                                         cfg["original_seq_len"], cfg["rope_factor"], cfg["beta_fast"], cfg["beta_slow"])
    win_kv = [np.zeros((cfg["window_size"], HD), dtype=np.float32) for _ in range(cfg["n_layers"])]
    tok_hist = []

    def forward_tokens(tokens, start_pos):
        S = len(tokens)
        while len(tok_hist) < start_pos + S:
            tok_hist.append(cfg["engram_pad_token_id"])
        for t, tok in enumerate(tokens):
            tok_hist[start_pos + t] = tok
        h = np.repeat(embed_w[tokens][:, None, :], hc, axis=1)
        main_hidden = []

        for l in range(cfg["n_layers"]):
            if l in cfg["engram_layer_ids"]:
                emb_buf = np.zeros((S, eng_dim), dtype=np.float32)
                for t in range(S):
                    pos = start_pos + t
                    hval = 0
                    for n in range(cfg["engram_max_ngram_size"]):
                        p_idx = pos - n
                        tk = tok_hist[p_idx] if p_idx >= 0 else cfg["engram_pad_token_id"]
                        hval ^= ((tk & 0xFFFFFFFF) * eng_mults[n]) & 0xFFFFFFFFFFFFFFFF
                    row = hval % eng_n
                    emb_buf[t] = (E4M3_TABLE[eng_table_q[row]].reshape(eng_dim // 32, 32) * eng_table_s[row][:, None]).ravel()
                kv_e = linear_fp8(emb_buf, *eng_wkv)
                key_e, val_e = kv_e[:, :D], kv_e[:, D:]
                k_rms = rmsnorm(key_e, eng_kw, cfg["norm_eps"])
                inv_sd = 1.0 / math.sqrt(D)
                for t in range(S):
                    for m in range(hc):
                        qn = rmsnorm(h[t:t+1, m, :], eng_qw, cfg["norm_eps"])[0]
                        alpha = 1.0 / (1.0 + math.exp(-float(np.dot(qn, k_rms[t])) * inv_sd))
                        h[t, m] += alpha * val_e[t]

            if l in cfg["dspark_target_layer_ids"]:
                main_hidden.append(np.mean(h, axis=1))

            lw = layers[l]
            mixes = h.reshape(S, hc * D) @ lw["attn_hc_mix"].T
            pre, post, comb = hc_split_sinkhorn(mixes, lw["attn_hc_scale"], lw["attn_hc_base"], hc, 20, 1e-4)
            h_in = np.einsum("tm,tmd->td", pre, h)
            xn = rmsnorm(h_in, lw["attn_norm"], cfg["norm_eps"])
            q_a = rmsnorm(linear_fp8(xn, *lw["wq_a"]), lw["q_norm"], cfg["norm_eps"])
            q = linear_fp8(q_a, *lw["wq_b"]).reshape(S, H, HD)
            cr = cfg["compress_ratios"][l]
            cs = comp_cos[start_pos:start_pos+S] if cr > 0 else rope_cos[start_pos:start_pos+S]
            sn = comp_sin[start_pos:start_pos+S] if cr > 0 else rope_sin[start_pos:start_pos+S]
            q = yarn_rope(q, cs, sn, RD, False)
            kv_new = linear_fp8(xn, *lw["wkv"]).reshape(S, 1, HD)
            kv_new = yarn_rope(kv_new, cs, sn, RD, False).reshape(S, HD)
            kv_q, kv_s = act_quant_fp8(kv_new)
            for t in range(S):
                slot = (start_pos + t) % cfg["window_size"]
                win_kv[l][slot] = (E4M3_TABLE[kv_q[t]].reshape(HD // 32, 32) * kv_s[t][:, None]).ravel()

            topk = min(cfg["window_size"], cfg["index_topk"])
            topk_idxs = np.full((S, topk), -1, dtype=np.int32)
            for t in range(S):
                cur = start_pos + t
                first = max(0, cur - cfg["window_size"] + 1)
                cnt = min(topk, cur - first + 1)
                for j in range(cnt):
                    topk_idxs[t, j] = (cur - j) % cfg["window_size"]

            attn_out = sparse_attn_np(q, win_kv[l], topk_idxs, 1.0 / math.sqrt(HD))
            attn_out = yarn_rope(attn_out, cs, sn, RD, True).reshape(S, H * HD)
            o_lora_buf = np.zeros((S, o_lora), dtype=np.float32)
            for g in range(o_groups):
                wq_g = lw["wo_a"][0][g * out_g:(g + 1) * out_g]
                ws_g = lw["wo_a"][1][g * ((out_g + 31) // 32):(g + 1) * ((out_g + 31) // 32)]
                o_lora_buf[:, g * out_g:(g + 1) * out_g] = linear_fp8(attn_out[:, g * in_g:(g + 1) * in_g], wq_g, ws_g)
            sub_out = linear_fp8(o_lora_buf, *lw["wo_b"])
            h = np.einsum("tmk,tkd->tmd", comb, h) + post[:, :, None] * sub_out[:, None, :]

            mixes_f = h.reshape(S, hc * D) @ lw["ffn_hc_mix"].T
            pre_f, post_f, comb_f = hc_split_sinkhorn(mixes_f, lw["ffn_hc_scale"], lw["ffn_hc_base"], hc, 20, 1e-4)
            h_in_f = np.einsum("tm,tmd->td", pre_f, h)
            xn_f = rmsnorm(h_in_f, lw["ffn_norm"], cfg["norm_eps"])
            r_logits = xn_f @ lw["gate_w"].T
            rw, ridx = moe_gate_topk(r_logits, lw["gate_bias"], cfg["n_activated_experts"], cfg["route_scale"])
            moe_out = np.zeros((S, D), dtype=np.float32)
            for t in range(S):
                for k in range(cfg["n_activated_experts"]):
                    eid = ridx[t, k]
                    moe_out[t] += expert_fp4_swiglu(xn_f[t:t+1], *lw["experts"][eid], float(rw[t, k]), cfg["swiglu_limit"])[0]
            sg = linear_fp8(xn_f, *lw["shared_w1"])
            su = linear_fp8(xn_f, *lw["shared_w3"])
            moe_out += linear_fp8(swiglu_np(sg, su, cfg["swiglu_limit"]), *lw["shared_w2"])
            h = np.einsum("tmk,tkd->tmd", comb_f, h) + post_f[:, :, None] * moe_out[:, None, :]

        h_final = rmsnorm(np.mean(h, axis=1), norm_w, cfg["norm_eps"])
        logits = linear_fp8(h_final, *head_w)
        mh_cat = np.concatenate(main_hidden, axis=-1) if main_hidden else None
        return logits, mh_cat

    d_win_kv = np.zeros((cfg["window_size"], HD), dtype=np.float32)
    def forward_draft(anchor_tok, mh_vec, start_pos):
        def proj(tok, mh):
            if mh is not None:
                return (mh @ dw["hidden_proj"].T) + embed_w[tok]
            return embed_w[tok].copy()
        if start_pos == 0:
            x = proj(anchor_tok, mh_vec)[None, :]
            xn = rmsnorm(x, dw["attn_norm"], cfg["norm_eps"])
            kv = linear_fp8(xn, *dw["wkv"]).reshape(1, 1, HD)
            kv = yarn_rope(kv, rope_cos[0:1], rope_sin[0:1], RD, False)
            d_win_kv[0] = kv.reshape(HD)
            return [], []
        B_blk = cfg["dspark_block_size"]
        h = np.zeros((B_blk, D), dtype=np.float32)
        h[0] = proj(anchor_tok, mh_vec)
        for b in range(1, B_blk):
            h[b] = embed_w[cfg["dspark_noise_token_id"]]
        xn = rmsnorm(h, dw["attn_norm"], cfg["norm_eps"])
        qa = rmsnorm(linear_fp8(xn, *dw["wq_a"]), dw["q_norm"], cfg["norm_eps"])
        q = yarn_rope(linear_fp8(qa, *dw["wq_b"]).reshape(B_blk, H, HD),
                      rope_cos[start_pos:start_pos+B_blk], rope_sin[start_pos:start_pos+B_blk], RD, False)
        kv_n = yarn_rope(linear_fp8(xn, *dw["wkv"]).reshape(B_blk, 1, HD),
                         rope_cos[start_pos:start_pos+B_blk], rope_sin[start_pos:start_pos+B_blk], RD, False).reshape(B_blk, HD)
        for b in range(B_blk):
            d_win_kv[(start_pos + b) % cfg["window_size"]] = kv_n[b]
        t_idxs = np.full((B_blk, cfg["window_size"]), -1, dtype=np.int32)
        for b in range(B_blk):
            cur = start_pos + b
            first = max(0, cur - cfg["window_size"] + 1)
            for j in range(cur - first + 1):
                t_idxs[b, j] = (cur - j) % cfg["window_size"]
        ao = sparse_attn_np(q, d_win_kv, t_idxs, 1.0 / math.sqrt(HD))
        ao = yarn_rope(ao, rope_cos[start_pos:start_pos+B_blk], rope_sin[start_pos:start_pos+B_blk], RD, True).reshape(B_blk, H * HD)
        ol = np.zeros((B_blk, o_lora), dtype=np.float32)
        for g in range(o_groups):
            wq_g = dw["wo_a"][0][g * out_g:(g + 1) * out_g]
            ws_g = dw["wo_a"][1][g * ((out_g + 31) // 32):(g + 1) * ((out_g + 31) // 32)]
            ol[:, g * out_g:(g + 1) * out_g] = linear_fp8(ao[:, g * in_g:(g + 1) * in_g], wq_g, ws_g)
        h = h + linear_fp8(ol, *dw["wo_b"])
        xn_f = rmsnorm(h, dw["ffn_norm"], cfg["norm_eps"])
        rw, ridx = moe_gate_topk(xn_f @ dw["gate_w"].T, dw["gate_bias"], cfg["dspark_n_activated_experts"], cfg["route_scale"])
        mo = np.zeros((B_blk, D), dtype=np.float32)
        for b in range(B_blk):
            for k in range(cfg["dspark_n_activated_experts"]):
                mo[b] += expert_fp4_swiglu(xn_f[b:b+1], *dw["experts"][ridx[b, k]], float(rw[b, k]), cfg["swiglu_limit"])[0]
        mo += linear_fp8(swiglu_np(linear_fp8(xn_f, *dw["shared_w1"]), linear_fp8(xn_f, *dw["shared_w3"]), cfg["swiglu_limit"]), *dw["shared_w2"])
        h = h + mo
        v_logits = (h @ dw["markov_u"].T) @ dw["markov_v"].T
        toks = np.argmax(v_logits, axis=1).astype(np.int32).tolist()
        confs = [1.0 / (1.0 + math.exp(-float(np.dot(h[b], dw["conf_w"]) + dw["conf_b"][0]))) for b in range(B_blk)]
        return toks, confs

    prefill_tokens = [1, 5, 12, 42, 7, 99, 13, 200, 3, 88]
    prefill_logits, mh_prefill = forward_tokens(prefill_tokens, 0)
    tok1 = int(np.argmax(prefill_logits[-1]))
    dec1_logits, mh_dec1 = forward_tokens([tok1], 10)
    tok2 = int(np.argmax(dec1_logits[-1]))
    dec2_logits, mh_dec2 = forward_tokens([tok2], 11)

    # DSpark seed at start_pos=0, then draft at start_pos=1
    forward_draft(prefill_tokens[0], mh_prefill[0], 0)
    draft_toks, draft_confs = forward_draft(tok2, mh_dec2[0], 1)

    with open(os.path.join(out_dir, "golden.bin"), "wb") as f:
        f.write(struct.pack("<II", 0x474F4C44, len(prefill_tokens)))
        f.write(np.array(prefill_tokens, dtype=np.int32).tobytes())
        f.write(prefill_logits.astype(np.float32).tobytes())
        f.write(struct.pack("<i", tok1))
        f.write(dec1_logits.astype(np.float32).tobytes())
        f.write(struct.pack("<i", tok2))
        f.write(dec2_logits.astype(np.float32).tobytes())
        f.write(struct.pack("<ii", tok2, cfg["dspark_block_size"]))
        f.write(np.array(draft_toks, dtype=np.int32).tobytes())
        f.write(np.array(draft_confs, dtype=np.float32).tobytes())

    print(f"Generated tiny_v41 checkpoint + golden.bin in {out_dir} (tok1={tok1}, tok2={tok2}, draft={draft_toks})")

if __name__ == "__main__":
    main()
