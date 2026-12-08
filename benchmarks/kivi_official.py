"""KIVI's official implementation and FlashAttention dense, end to end, for the systems table.

Arms (bench_systems_cuda.py --arms ...):
  kivi4, kivi2  KIVI's own model code (github.com/jy-yuan/KIVI, models/llama_kivi.py:
                LlamaForCausalLM_KIVI): flash-attn prefill, then decode through KIVI's fused
                kernels (quant/: cuda_bmm_fA_qB_outer, triton_quantize_and_pack_along_last_dim).
                Group 32, residual 128 (KIVI's settings in the kernel ladder, scripts/bench_kernels.py).
  dense_fa      the stock HF Llama with attn_implementation="flash_attention_2", same stack,
                same dtype: the dense baseline the paper's speed numbers are against.

KIVI pins an older stack (transformers 4.36-4.43, flash-attn 2.5, torch 2.1) than DKV's runtime,
so these arms run under their own interpreter: bench_systems_cuda.py --kivi-python <venv python>
(set up by Difftention's scripts/cloud/setup_kivi_e2e.sh). KIVI ships Llama and Mistral models
only, so these arms run Llama (the paper's Llama-3.1-8B-Instruct); fp16, as KIVI's kernels take.

Measured as bench_systems_cuda's systems-v2 protocol: one generate of 1+K tokens per repeat, t0 at
generate() entry, one timestamp per emitted token after a device sync (a StoppingCriteria, called
once per token after sampling), TTFT = t[0] - t0, decode/s = (n-1) / (t[-1] - t[0]). EOS is
suppressed (min_new_tokens) so every arm decodes the same count. kv_physical_gb is the bytes of
every tensor in the returned cache.

Prefill computes logits for the last position only (last_token_logits), as transformers >= 4.45
does in generate and as the DKV arm does: transformers 4.43 (this stack) projects every prompt
position to the vocabulary and upcasts it to fp32, 62.6 GiB at 128k on Llama-3.1 (Dec 8 A100 run:
dense_fa OOMed there, and that buffer sat in every dense/KIVI peak). KIVI's flash path takes a 2D
mask only when config._flash_attn_2_enabled is set (the transformers 4.36 flag its code checks);
unset, it builds a 4D causal mask, 64 GiB at 128k, so it is set here.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict, List

ARMS = ("kivi4", "kivi2", "dense_fa")
GROUP, RESIDUAL = 32, 128


def last_token_logits(model):
    """Project only the last position to the vocabulary: generate reads logits[:, -1] and nothing else."""
    def pre(_mod, args):
        h = args[0]
        return (h[:, -1:, :], *args[1:]) if h.dim() == 3 and h.shape[1] > 1 else None
    model.lm_head.register_forward_pre_hook(pre)
    return model


def load(model_id: str, arm: str, kivi_path: str):
    import torch
    from transformers import AutoTokenizer, LlamaConfig
    tok = AutoTokenizer.from_pretrained(model_id)
    if arm == "dense_fa":
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, attn_implementation="flash_attention_2",
            low_cpu_mem_usage=True).cuda().eval()
        return tok, last_token_logits(model), {"backend": "hf_flash_attention_2", "last_token_logits": True}
    if not kivi_path or not os.path.isdir(kivi_path):
        raise RuntimeError(f"KIVI checkout not found at {kivi_path!r} (--kivi-path)")
    for p in (kivi_path, os.path.join(kivi_path, "quant")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from models.llama_kivi import LlamaForCausalLM_KIVI
    cfg = LlamaConfig.from_pretrained(model_id)
    bits = 4 if arm == "kivi4" else 2
    cfg.k_bits = cfg.v_bits = bits
    cfg.group_size = GROUP
    cfg.residual_length = RESIDUAL
    cfg.use_flash = True                         # KIVI asserts it: its only supported path
    cfg._flash_attn_2_enabled = True             # its flash path's 2D mask (else a 4D seq x seq mask)
    model = LlamaForCausalLM_KIVI.from_pretrained(
        model_id, config=cfg, torch_dtype=torch.float16, low_cpu_mem_usage=True).cuda().eval()
    model.config._flash_attn_2_enabled = True    # from_pretrained may rebuild the config
    return tok, last_token_logits(model), {"backend": "kivi_official", "bits": bits, "group_size": GROUP,
                                           "residual_length": RESIDUAL, "last_token_logits": True}


def _cache_bytes(pkv) -> int:
    import torch
    n = 0
    stack = [pkv]
    while stack:
        x = stack.pop()
        if torch.is_tensor(x):
            n += x.numel() * x.element_size()
        elif isinstance(x, (list, tuple)):
            stack.extend(x)
        elif hasattr(x, "layers"):                                       # Cache, transformers >= 4.56
            for lay in x.layers:
                stack.extend([getattr(lay, "keys", None), getattr(lay, "values", None)])
        elif hasattr(x, "key_cache") and hasattr(x, "value_cache"):     # DynamicCache, 4.36-4.55
            stack.extend(x.key_cache)
            stack.extend(x.value_cache)
    return n


def make_call(model, ids: List[int]):
    """The arm's _call(n_tokens) -> {ttft_s, decode_tps, gen_tokens, peak_gb, ...}."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    dev = next(model.parameters()).device
    cuda = dev.type == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    inp = torch.tensor([ids], device=dev)
    cfg = model.config
    per_token = (2 * cfg.num_hidden_layers * cfg.num_key_value_heads
                 * (cfg.hidden_size // cfg.num_attention_heads)
                 * torch.finfo(next(model.parameters()).dtype).bits // 8)   # K and V at the model's dtype
    eos = getattr(cfg, "eos_token_id", None)
    pad = eos[0] if isinstance(eos, list) else eos

    class _Stamp(StoppingCriteria):
        def __init__(self):
            self.t: List[float] = []

        def __call__(self, input_ids, scores, **kw):
            sync()
            self.t.append(time.perf_counter())
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

    def _call(n_tokens: int) -> Dict[str, Any]:
        sync()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        st = _Stamp()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(inp, attention_mask=torch.ones_like(inp),
                                 max_new_tokens=n_tokens, min_new_tokens=n_tokens,
                                 do_sample=False, use_cache=True,
                                 stopping_criteria=StoppingCriteriaList([st]),
                                 return_dict_in_generate=True, pad_token_id=pad)
        sync()
        ts = st.t
        if not ts:
            raise RuntimeError("no token timestamps recorded")
        r: Dict[str, Any] = {
            "ttft_s": ts[0] - t0,
            "decode_tps": (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0]
            else float("nan"),
            "gen_tokens": len(ts),
            "peak_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9 if cuda else None,
            "first_tokens": out.sequences[0, len(ids):len(ids) + 16].tolist(),
        }
        pkv = getattr(out, "past_key_values", None)
        dense_bytes = per_token * (len(ids) + len(ts) - 1)  # + generated tokens, less the last (never fed back)
        if pkv is not None:
            kb = _cache_bytes(pkv)
            r.update(kv_physical_gb=kb / 1e9, kv_dense_equiv_gb=dense_bytes / 1e9,
                     kv_compression_x=dense_bytes / kb if kb else None)
        else:
            r["kv_error"] = "generate returned no past_key_values"
        del out
        return r

    return _call
