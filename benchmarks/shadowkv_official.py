"""ShadowKV's official implementation, end to end, for the systems table and RULER.

ShadowKV (Sun et al., "ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference",
ICML 2025; github.com/ByteDance-Seed/ShadowKV, Apache-2.0): pre-RoPE keys kept as a low-rank SVD on the GPU,
values whole, per-chunk landmarks (mean key of 8 tokens) plus 48 outlier chunks kept exact; at each decode
step the top chunks by landmark score are gathered (sparse_budget tokens), their keys rebuilt from the
low-rank factors and re-RoPEd, and attended with flash-attn.

Arms (bench_systems_cuda.py --arms ... / run_ruler_cuda.py --arm ...):
  shadowkv      ShadowKVCache: everything on the GPU (values whole, keys low-rank). Batch 1 only.
  shadowkv_cpu  ShadowKVCache_CPU: values offloaded to pinned host memory and gathered over PCIe per step,
                the paper's throughput system. Its decode buffer holds sparse_budget + 128 tokens past the
                outliers, so it generates at most ~120 tokens: systems rows only, at --gen <= 100 (the
                paper's e2e.py decodes 100).

Settings are the paper's for Llama-3.1-8B at 128k: sparse_budget 2048, rank 160, chunk 8 (README's RULER
command; test/e2e.py uses 2048 at 122k), bf16 (its default dtype), minference off. Prefill runs the whole
prompt in one forward through flash-attn, as ShadowKV does; prompts must exceed 4,096 tokens (its prefill
test is q_len > 4096).

ShadowKV pins an older stack (torch 2.3.1, transformers 4.43.1, vllm 0.5.3.post1, flashinfer 0.1.6,
flash-attn 2.6.3) than DKV's runtime, so these arms run under its own interpreter: bench_systems_cuda.py
--shadowkv-python <venv python> --shadowkv-path <checkout>, and run_ruler_cuda.py run directly by that
interpreter (Difftention's scripts/cloud/setup_shadowkv.sh builds both). Its model classes are chosen by
name; only Llama-family checkpoints are wired here (Llama-3.1-8B-Instruct, Llama-3.2-3B-Instruct).

Measured as bench_systems_cuda's systems-v2 protocol: one generate of 1+K tokens per repeat, t0 before the
prefill, one timestamp per emitted token after a device sync, TTFT = t[0] - t0, decode/s = (n-1) /
(t[-1] - t[0]). Greedy (ShadowKV's sample_token at temperature 0 is argmax). EOS is not a stop here, as in
kivi_official.py, so every arm decodes the same count. The decode loop is ShadowKV's own generate() loop
(prefill, H2D, then inference() per token) with the timestamps added; H2D falls inside the first decode step.
kv_physical_gb is the GPU bytes of every tensor the cache object holds (buffers are allocated at max_length
up front, as ShadowKV does); kv_host_gb the pinned host bytes (shadowkv_cpu).
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict, List, Optional

ARMS = ("shadowkv", "shadowkv_cpu")
SPARSE_BUDGET, RANK, CHUNK = 2048, 160, 8
MIN_PROMPT = 4097                     # ShadowKV's prefill branch is q_len > 4096


def _import(sk_path: str):
    if not sk_path or not os.path.isdir(os.path.join(sk_path, "models")):
        raise RuntimeError(f"ShadowKV checkout not found at {sk_path!r} (--shadowkv-path)")
    for p in (os.path.join(sk_path, "_stubs"), sk_path):
        if p not in sys.path:
            sys.path.insert(0, p)
    import models                                               # noqa: F401  (ShadowKV's package)
    from models import choose_model_class
    return choose_model_class


def load(model_id: str, arm: str, sk_path: str, max_length: int):
    """ShadowKV's model at the paper's settings; returns (tokenizer, llm, info)."""
    import torch
    if arm not in ARMS:
        raise ValueError(f"unknown ShadowKV arm {arm!r}")
    if "llama" not in model_id.lower():
        raise ValueError(f"only Llama-family checkpoints are wired for ShadowKV, got {model_id}")
    cls = _import(sk_path)(model_id)
    llm = cls(model_name=model_id, batch_size=1, device="cuda:0", max_length=int(max_length),
              dtype=torch.bfloat16, attn_mode=arm, sparse_budget=SPARSE_BUDGET, rank=RANK,
              chunk_size=CHUNK, minference=False)
    rev = ""
    try:
        with open(sk_path.rstrip("/") + ".rev", encoding="utf-8") as f:
            rev = f.read().strip()[:12]
    except OSError:
        pass
    info = {"backend": "shadowkv_official", "attn_mode": arm, "sparse_budget": SPARSE_BUDGET, "rank": RANK,
            "chunk_size": CHUNK, "dtype": "bfloat16", "max_length": int(max_length), "shadowkv_rev": rev}
    return llm.tokenizer, llm, info


def _kv_bytes(cache) -> Dict[str, int]:
    import torch
    seen, gpu, host = set(), 0, 0
    stack = list(vars(cache).values())
    while stack:
        x = stack.pop()
        if torch.is_tensor(x):
            if x.data_ptr() in seen or x.numel() == 0:
                continue
            seen.add(x.data_ptr())
            n = x.numel() * x.element_size()
            if x.is_cuda:
                gpu += n
            else:
                host += n
        elif isinstance(x, (list, tuple)):
            stack.extend(x)
    return {"gpu": gpu, "host": host}


def _dense_per_token(llm) -> int:
    return 2 * llm.num_layers * llm.num_key_value_heads * llm.head_dim * 2          # K and V, bf16


def generate(llm, ids: List[int], n_tokens: int, stop_ids: Optional[set] = None,
             stamp: bool = False) -> Dict[str, Any]:
    """ShadowKV's generate loop, greedy, with optional per-token timestamps.

    Stops early only on stop_ids (RULER); with stop_ids=None it decodes exactly n_tokens (systems).
    """
    import torch
    if len(ids) < MIN_PROMPT:
        raise ValueError(f"ShadowKV needs a prompt over 4096 tokens (its prefill branch), got {len(ids)}")
    if len(ids) + n_tokens + 1 > llm.max_length:
        raise ValueError(f"prompt {len(ids)} + {n_tokens} new tokens exceeds max_length {llm.max_length}")
    inp = torch.tensor([ids], device=llm.device)
    ts: List[float] = []
    gen: List[int] = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        logits = llm.prefill(inp)
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tid = int(nxt[0, 0].item())                             # the device sync of every step
        if stamp:
            ts.append(time.perf_counter())
        t_first = time.perf_counter()
        if not (stop_ids and tid in stop_ids):
            gen.append(tid)
            llm.kv_cache.H2D()
            while len(gen) < n_tokens:
                logits = llm.inference(input_ids=nxt, position_ids=llm.get_ctx(nxt))
                nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                tid = int(nxt[0, 0].item())
                if stamp:
                    ts.append(time.perf_counter())
                if stop_ids and tid in stop_ids:
                    break
                gen.append(tid)
    torch.cuda.synchronize()
    t_end = time.perf_counter()
    return {"ids": gen, "ts": ts, "t0": t0, "t_first": t_first, "t_end": t_end}


def make_call(llm, ids: List[int]):
    """The arm's _call(n_tokens) -> {ttft_s, decode_tps, gen_tokens, peak_gb, ...} (systems-v2)."""
    import torch
    per_token = _dense_per_token(llm)
    cpu_max = 100                         # ShadowKVCache_CPU's decode buffer: sparse_budget + 128 past the outliers

    def _call(n_tokens: int) -> Dict[str, Any]:
        if llm.attn_mode == "shadowkv_cpu" and n_tokens > cpu_max + 1:
            raise ValueError(f"shadowkv_cpu decodes at most ~120 tokens (its buffer); run it at --gen <= {cpu_max}")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        g = generate(llm, ids, n_tokens, stop_ids=None, stamp=True)
        ts = g["ts"]
        r: Dict[str, Any] = {
            "ttft_s": ts[0] - g["t0"],
            "decode_tps": (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else float("nan"),
            "gen_tokens": len(ts),
            "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
            "first_tokens": g["ids"][:16],
        }
        kb = _kv_bytes(llm.kv_cache)
        dense = per_token * (len(ids) + len(ts) - 1)
        r.update(kv_physical_gb=kb["gpu"] / 1e9, kv_host_gb=kb["host"] / 1e9, kv_dense_equiv_gb=dense / 1e9,
                 kv_compression_x=dense / kb["gpu"] if kb["gpu"] else None)
        return r

    return _call


def run_item(llm, tok, ids: List[int], gen_len: int, stop_ids: set) -> Dict[str, Any]:
    """One RULER item, in kv_baselines.run_baseline's record shape (text = the completion only)."""
    import torch
    torch.cuda.reset_peak_memory_stats()
    g = generate(llm, ids, gen_len, stop_ids=stop_ids, stamp=False)
    dec = g["t_end"] - g["t_first"]
    kb = _kv_bytes(llm.kv_cache)
    dense = _dense_per_token(llm) * len(ids)
    return {"method": llm.attn_mode, "prompt_tokens": len(ids), "ttft_s": g["t_first"] - g["t0"],
            "decode_s": dec, "decode_tps": len(g["ids"]) / dec if dec > 0 else 0.0,
            "peak_decode_gb": torch.cuda.max_memory_allocated() / 1e9,
            "kv_physical_gb": kb["gpu"] / 1e9, "kv_host_gb": kb["host"] / 1e9, "kv_dense_equiv_gb": dense / 1e9,
            "kv_compression_x": dense / kb["gpu"] if kb["gpu"] else 0.0,
            "gen_tokens": len(g["ids"]), "text": tok.decode(g["ids"], skip_special_tokens=True),
            "shadowkv": {"sparse_budget": SPARSE_BUDGET, "rank": RANK, "chunk_size": CHUNK}}
