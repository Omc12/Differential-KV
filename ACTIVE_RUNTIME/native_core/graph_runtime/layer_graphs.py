"""Piecewise CUDA graphs for the decode step (DKV_LAYER_GRAPHS, default on).

A whole-step graph needs DKV's routing, ring-buffer fills, window offsets and
compression hand-off as device-resident state (static_decode_graph.py says why
it stays off). The REST of a decoder layer has none of that: input RMSNorm
before attention, and residual add + post-attention RMSNorm + MLP + residual
add after it, are fixed-shape pure tensor functions at decode (one token).
Eagerly they are ~22 launches per layer (the RMSNorm alone is ~7: to, pow,
mean, add, rsqrt, mul, to, mul), ~600 per token on a 28-layer model at ~11 us
of host time each. Here each layer's two pieces are captured once as CUDA
graphs and replayed, and DKV's attention runs eagerly between them -- the
piecewise scheme vLLM uses around attention it cannot capture.

Same kernels, same inputs: the outputs are bit-identical to the eager layer
(tests/test_layer_graphs.py). Only one-token decode on CUDA is graphed;
prefill, training, CPU/MPS and any layer that is not exactly
    norm -> self_attn -> +residual -> norm -> mlp -> +residual
take the original forward. DKV_LAYER_GRAPHS=0 (read at install) disables it.

The replay returns the graph's static output buffer; the next layer copies it
into its own input before the buffer is written again (the same layer's
replay at the next token), and nothing downstream keeps a reference.
"""
from __future__ import annotations

import inspect
import os
from typing import Optional

import torch

_LAYER_CHILDREN = {"self_attn", "mlp", "input_layernorm", "post_attention_layernorm"}
_FWD_MARKERS = ("self.input_layernorm(hidden_states)", "self.self_attn(",
                "residual + hidden_states", "self.post_attention_layernorm(hidden_states)",
                "self.mlp(hidden_states)")


# ONE memory pool for every layer graph. A private pool per graph rounds each
# graph's few-KB intermediates up to its own 2 MB segment: ~110 MB for 56
# graphs on a 28-layer model, i.e. VRAM taken from the KV budget. Sharing is safe
# here: replays run one at a time on one stream, each graph's intermediates are
# dead once its replay ends, and its static inputs/outputs stay referenced, so
# the allocator never hands them to another graph. The pool belongs to one
# install() (one model): a process-wide handle goes stale once every graph
# that used it is freed (the allocator then asserts on the next capture).


class _StaticGraph:
    """fn(*tensors) -> tensor, captured on first call per (shapes, dtypes, mode)."""

    def __init__(self, fn, pool, stream):
        self.fn = fn
        self.pool = pool
        self.stream = stream
        self.key = None
        self.graph = None

    def __call__(self, *xs):
        key = (tuple((x.shape, x.dtype, x.device) for x in xs), torch.is_inference_mode_enabled())
        if key != self.key:
            self._capture(xs, key)
        for s, x in zip(self.ins, xs):
            s.copy_(x)
        self.graph.replay()
        return self.out

    def _capture(self, xs, key):
        self.graph = None
        self.ins = [x.detach().clone(memory_format=torch.contiguous_format) for x in xs]
        side = self.stream
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):                       # lazy inits (cuBLAS handles, workspaces)
                self.fn(*self.ins)
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        # thread_local: DKV's compressor / prefetch threads keep using their own
        # streams while this thread captures.
        with torch.cuda.graph(g, pool=self.pool, stream=side, capture_error_mode="thread_local"):
            self.out = self.fn(*self.ins)
        self.graph, self.key = g, key


def _layer_ok(layer) -> Optional[str]:
    names = {n for n, _ in layer.named_children()}
    if names != _LAYER_CHILDREN:
        return f"children {sorted(names)}"
    try:
        src = inspect.getsource(type(layer).forward)
    except (OSError, TypeError):
        return "forward source unavailable"
    missing = [m for m in _FWD_MARKERS if m not in src]
    if missing:
        return f"forward differs ({missing[0]!r} not found)"
    rets = [ln.strip() for ln in src.splitlines() if ln.strip().startswith("return")]
    if rets != ["return hidden_states"]:
        return "forward does not return the bare hidden states"
    return None


def _make_forward(layer, orig, pool, stream):
    pre = _StaticGraph(lambda h: layer.input_layernorm(h), pool, stream)

    def _post(residual, attn):
        h = residual + attn
        return h + layer.mlp(layer.post_attention_layernorm(h))
    post = _StaticGraph(_post, pool, stream)

    def forward(hidden_states, *args, **kwargs):
        if (hidden_states.dim() != 3 or hidden_states.shape[1] != 1 or not hidden_states.is_cuda
                or torch.is_grad_enabled() or args
                or torch.cuda.is_current_stream_capturing()):
            return orig(hidden_states, *args, **kwargs)
        attn = layer.self_attn(hidden_states=pre(hidden_states), **kwargs)
        if isinstance(attn, tuple):
            attn = attn[0]
        return post(hidden_states, attn)
    forward._dkv_graphs = (pre, post)                    # for tests / inspection
    return forward


def install(model, layers) -> int:
    """Graph the non-attention pieces of every eligible decoder layer; -> count."""
    if os.environ.get("DKV_LAYER_GRAPHS", "1") == "0" or not torch.cuda.is_available():
        return 0
    # One pool and ONE side stream for every warm-up and capture: cuBLAS keeps a
    # workspace per stream it sees, so a fresh stream per graph (torch.cuda.graph's
    # default) cost ~10 MB of VRAM per graph.
    n, why, pool, stream = 0, None, torch.cuda.graph_pool_handle(), None
    for layer in layers:
        if getattr(layer, "_dkv_layer_graphs", False):
            n += 1
            continue
        try:
            if next(layer.parameters()).device.type != "cuda":
                continue
        except StopIteration:
            continue
        why = _layer_ok(layer)
        if why is not None:
            continue
        if stream is None:
            stream = torch.cuda.Stream(device=next(layer.parameters()).device)
        layer.forward = _make_forward(layer, layer.forward, pool, stream)
        layer._dkv_layer_graphs = True
        n += 1
    if n == 0 and why:
        print(f"[DKV] layer graphs not used: {why}", flush=True)
    return n
