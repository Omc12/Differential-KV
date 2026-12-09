"""CUDA-graph decode for the routed codes store (DKV_LEAN_GRAPH, Dec 2026).

Why. A DKV decode token on the codes store was ~60% host time: each layer's
dkv_forward runs ~2,400 lines of Python per token around four attention
kernels (RTX 4070 SUPER, Llama-3.2-3B: 30.4 ms/token at 8k with the GPU busy
17.3 ms; 49.9 vs 21.0 ms at 32k). The existing whole-step graph
(static_decode_graph, DKV_FAST_DECODE) is declined whenever routing is
selective, because a captured graph freezes the routed set, and its
between-step ingest loop is itself per-layer Python.

What. A held decode step is a fixed sequence of kernels once every
per-token quantity lives on the device:

  per layer, inside ONE graph for the whole model step:
    q/k/v projections, q/k norms, RoPE        (the module's own layers)
    append k (rotated), v and k (unrotated)   at the window ring's device length
    route the current query                   route_fused(async_out): score, edge, select
    update the routed-slot buffer             replace (every DKV_DECODE_CACHE_INTERVAL
                                              tokens) or add the new blocks (fresh union)
    attend [routed codes blocks | window]     codes_static_attend: counts read on device
    o_proj

so the wrapper replays one graph per token. Routing is the same router with
the CURRENT token's query: the interval route every 16 tokens replaces the set
and every other token adds the blocks the current query routes to (the fresh
union of dkv_attention, which does that one token late by default).

Window and store. The window is a ring of W = (dense rows at entry) +
DKV_LEAN_SPAN rows per layer: it starts as the ACCUMULATING blocks' rows
(what eager attends), and each token is appended. Nothing is ingested during
a span; when the ring is full (or generate ends) flush() replays the staged
tokens through the manager's own single-token ingest, in order, so blocks,
anchors, compression and the pool end exactly as token-by-token decode leaves
them, then drains compression. The next step re-enters with a new window and
re-captures (candidate blocks and pool tensors can only change at a flush).

During a span the tokens past the entry window are attended exactly (they are
in the ring), where eager would by then have compressed the oldest of them
into the store: the window is wider, never narrower.

Scope: CUDA, batch 1, every decoder layer a DKV attention layer with full
RoPE (no NoPE / partial rotary / gated attention), the codes store on an
unrotated pool, the fused residual router. Anything else keeps eager decode.
DKV_LEAN_GRAPH=0 turns it off.
"""
import os
import sys
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:                                                # noqa: BLE001
    HAS_TRITON = False

ENABLED = os.environ.get("DKV_LEAN_GRAPH", "1").strip().lower() not in ("0", "false", "off", "")
try:
    SPAN = max(16, int(os.environ.get("DKV_LEAN_SPAN", "512")))
except ValueError:
    SPAN = 512

# The session whose captured (or capturing) step is running; dkv_forward hands
# a decode call to it. None outside the lean step.
ACTIVE = None


if HAS_TRITON:
    @triton.jit
    def _apply_route_kernel(OUT, OUTPOS, AI, NSEL, SLOT, ANC, CNT, FLAG, CAP,
                            BLK: tl.constexpr):
        # One program. FLAG != 0: the routed set becomes OUT[:k] (the interval
        # route) and entries past k are cleared to -1. FLAG == 0: OUT[:k] (the
        # current query's blocks, the held set already excluded) are appended
        # after the live count. Cleared entries are -1 so an isin() over the
        # whole buffer never matches them. CNT = min(new count, CAP).
        i = tl.arange(0, BLK)
        m = i < CAP
        k = tl.load(NSEL)
        rep = tl.load(FLAG) != 0
        base = tl.where(rep, 0, tl.load(CNT))
        j = i - base
        new = m & (j >= 0) & (j < k)
        jj = tl.where(new, j, 0)
        s = tl.load(OUT + jj, mask=new, other=-1)
        pos = tl.load(OUTPOS + jj, mask=new, other=0)
        a = tl.load(AI + pos, mask=new, other=0)
        old_s = tl.load(SLOT + i, mask=m, other=-1)
        old_a = tl.load(ANC + i, mask=m, other=0)
        keep = (~rep) | (i < k)
        tl.store(SLOT + i, tl.where(new, s, tl.where(keep, old_s, -1)), mask=m)
        tl.store(ANC + i, tl.where(new, a, old_a), mask=m)
        tl.store(CNT, tl.minimum(base + k, CAP))


def apply_route(out, outpos, cand_anchors, nsel, slots, anchors, count, flag):
    cap = int(slots.numel())
    _apply_route_kernel[(1,)](out, outpos, cand_anchors, nsel, slots, anchors, count, flag,
                              cap, BLK=max(16, triton.next_power_of_2(cap)), num_warps=4)


def _rotate(k, cos, sin):
    """k [H, n, D] at per-row cos/sin [n, D] (rotate_half form)."""
    h = k.shape[-1] // 2
    rh = torch.cat([-k[..., h:], k[..., :h]], dim=-1)
    return (k.float() * cos.float() + rh.float() * sin.float()).to(k.dtype)


class _Layer:
    __slots__ = ("idx", "cand", "cand_anc", "plan", "slots", "anchors", "count",
                 "win_k", "win_v", "stage_k", "wlen", "start", "route_all")


class LeanSession:
    """One session's lean decode span: buffers, graph, flush."""

    def __init__(self, wrapper, sid: str):
        self.w = wrapper
        self.sid = sid
        self.mgr = wrapper.manager
        self.layers = {}
        self.graph = None
        self.logits = None
        self.n_new = 0            # tokens appended this span
        self.steps = 0            # replays this span (the interval phase)
        self.interval = max(1, int(os.environ.get(
            "DKV_SRL_ROUTE_EVERY", os.environ.get("DKV_DECODE_CACHE_INTERVAL", "16"))))
        self.why = None

    # ── eligibility and entry ────────────────────────────────────────────
    @staticmethod
    def eligible(wrapper, sid) -> Optional[str]:
        """None if the lean graph can serve this session, else why not."""
        if not (ENABLED and HAS_TRITON and torch.cuda.is_available()):
            return "off"
        mgr = wrapper.manager
        pool = getattr(mgr, "native_pool", None)
        if pool is None or not getattr(pool, "_allocated", True):
            return "no pool"
        try:
            from native_core.sparse_decode.codes_attend import applies
            from native_core.sparse_decode.triton_fused_decode import pool_stores_rotated_k
        except Exception as e:                                   # noqa: BLE001
            return f"import {e}"
        why = applies(pool)
        if why is not None:
            return why
        if pool_stores_rotated_k():
            return "rotated pool"
        if os.environ.get("DKV_ROUTER", "residual").strip().lower() != "residual":
            return "router mode"
        if os.environ.get("DKV_ROUTE_FUSED", "1") == "0":
            return "fused router off"
        if getattr(mgr, "dual_scale", False):
            return "dual scale"
        # The codes path eager decode takes (_remat_attend -> codes_fused_attend)
        # applies no sparse bias; residuals in the dense half is a different path.
        from native_core.sparse_decode.triton_fused_decode import residuals_in_dense
        if residuals_in_dense():
            return "residuals in dense"
        from runtime.dkv_attention import resolve_decoder_layers, layer_uses_rope
        layers = resolve_decoder_layers(wrapper.model)
        for l in layers:
            a = getattr(l, "self_attn", None)
            if a is None or not layer_uses_rope(a):
                return "layer without RoPE attention"
            if not hasattr(a, "q_proj") or not hasattr(a, "k_proj") or getattr(a, "v_proj", None) is None:
                return "fused or missing projections"
        m = getattr(wrapper.model, "model", None)
        if getattr(m, "rotary_emb", None) is None:
            return "no model rotary_emb"
        return None

    def _drain(self):
        mgr = self.mgr
        if hasattr(mgr, "finalize_compressed_blocks"):
            import time
            dl = time.monotonic() + 30.0
            while time.monotonic() < dl:
                mgr.finalize_compressed_blocks()
                if getattr(mgr, "_pending_cpu_blocks", 0) <= 0:
                    break
                time.sleep(0.002)

    def enter(self, cur_pos: int) -> bool:
        """Build the span's buffers from the manager's state. False = decline."""
        from runtime.dkv_attention import resolve_decoder_layers
        from native_core.srl.query_router import route_blocks_relevance
        mgr, sid = self.mgr, self.sid
        self._drain()
        pool = mgr.native_pool
        dev = torch.device("cuda", torch.cuda.current_device())
        # RoPE for every position this span can reach, from the model's own
        # rotary_emb (what dkv_forward builds its session table with)
        n_pos = max(int(cur_pos), int(pool.U.shape[1])) + SPAN + 2
        hp = torch.arange(n_pos, device=dev, dtype=torch.long).unsqueeze(0)
        cos_t, sin_t = self.w.model.model.rotary_emb(
            torch.zeros(1, 1, 1, device=dev, dtype=self.w.model.dtype), hp)
        RD = int(cos_t.shape[-1])
        cos_f, sin_f = cos_t.reshape(-1, RD), sin_t.reshape(-1, RD)
        layers = resolve_decoder_layers(self.w.model)
        D = int(pool.head_dim)
        if RD != D:
            self.why = "partial rotary"
            return False
        srl_state = getattr(mgr, "_session_srl", {}).get(sid)
        self.layers = {}
        for li, layer in enumerate(layers):
            attn = layer.self_attn
            bi, dense, ai, _, _ = mgr.get_cached_decode_blocks(sid, li, dev)
            if bi is None or bi.numel() == 0:
                self.why = "no compressed blocks"
                return False
            H_q = int(attn.q_proj.out_features) // D
            if H_q * D != attn.q_proj.out_features:
                self.why = "gated or odd q_proj"
                return False
            scale = self._scale(attn, D)
            q0 = torch.zeros(H_q, D, device=dev, dtype=pool.dtype)
            plan = route_blocks_relevance(Q=q0, pool=pool, block_indices=bi, anchor_indices=ai,
                                          scale=scale, cos=cos_t, sin=sin_t, srl_state=srl_state,
                                          layer_idx=li, plan_only=True)
            L = _Layer()
            L.idx, L.cand = li, bi.to(torch.int32).contiguous()
            L.cand_anc = ai.to(torch.int32).contiguous()
            if isinstance(plan, dict):
                L.plan, L.route_all = plan, False
                cap = int(bi.numel())          # a fresh union can reach every candidate
            elif plan == "all":
                L.plan, L.route_all = None, True
                cap = int(bi.numel())
            else:
                self.why = "router not fused for this layer"
                return False
            L.slots = torch.full((cap,), -1, dtype=torch.int32, device=dev)
            L.anchors = torch.zeros(cap, dtype=torch.int32, device=dev)
            L.count = torch.zeros(1, dtype=torch.int32, device=dev)
            if L.route_all:
                L.slots.copy_(L.cand)
                L.anchors.copy_(L.cand_anc)
                L.count.fill_(cap)
            # the window eager attends: every ACCUMULATING block, anchor + active rows
            r = mgr.assemble_dense_window_kv(sid, li, dense, self.w.model.dtype)
            if len(r) < 4 or r[0] is None:
                self.why = "empty window"
                return False
            dk, dv, dlen, blocks = r
            pos = []
            for b in blocks or []:
                pos.extend(b.token_indices)
            if dk is None or dlen <= 0 or len(pos) != dlen:
                self.why = f"window layout (dlen {dlen}, positions {len(pos)})"
                return False
            if max(pos) + SPAN + 2 > cos_f.shape[0] or cur_pos + SPAN + 2 > cos_f.shape[0]:
                self.why = "rope table too short for a span"
                return False
            H = int(dk.shape[1])
            W = dlen + SPAN
            L.win_k = torch.zeros(H, W, D, device=dev, dtype=dk.dtype)
            L.win_v = torch.zeros(H, W, D, device=dev, dtype=dv.dtype)
            L.stage_k = torch.zeros(H, SPAN, D, device=dev, dtype=dk.dtype)   # this span's tokens only
            p = torch.tensor(pos, device=dev, dtype=torch.long)
            L.win_k[:, :dlen] = _rotate(dk[0, :, :dlen], cos_f[p], sin_f[p])
            L.win_v[:, :dlen] = dv[0, :, :dlen]
            L.wlen = torch.full((1,), dlen, dtype=torch.int32, device=dev)
            L.start = dlen
            self.layers[li] = L
        self.cos_t, self.sin_t = cos_t, sin_t
        self.flag = torch.ones(1, dtype=torch.int32, device=dev)
        self.flag_host = torch.ones(1, dtype=torch.int32).pin_memory()
        self.n_new = 0
        self.steps = 0
        return True

    def _scale(self, module, D):
        # the scale prefill published for the decode kernels (eager uses it for
        # both routing and attention)
        s = getattr(self.mgr.native_pool, "dkv_attn_scale", None)
        if s is None:
            s = getattr(self.mgr, "dkv_attn_scale", None)
        if s is None:
            s = getattr(module, "scaling", None) or D ** -0.5
        return float(s)

    # ── the per-layer step, run eagerly while warming up and recorded once ──
    def attend(self, module, li, hidden_states, position_embeddings, new_conv, past_kv):
        from runtime.dkv_attention import apply_rotary_pos_emb
        from native_core.srl.route_fused import route_fused
        from native_core.sparse_decode.codes_attend import codes_static_attend
        L = self.layers[li]
        pool = self.mgr.native_pool
        D = L.win_k.shape[-1]
        H = L.win_k.shape[0]
        H_q = module.q_proj.out_features // D
        q = module.q_proj(hidden_states).view(1, 1, H_q, D).transpose(1, 2)
        k = module.k_proj(hidden_states).view(1, 1, H, D).transpose(1, 2)
        v = module.v_proj(hidden_states).view(1, 1, H, D).transpose(1, 2)
        if hasattr(module, "q_norm"):
            q = module.q_norm(q)
        if hasattr(module, "k_norm"):
            k = module.k_norm(k)
        if getattr(module, "v_norm", None) is not None:
            v = module.v_norm(v)
        cos, sin = position_embeddings
        uk = k
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        idx = L.wlen.long()
        L.win_k.index_copy_(1, idx, k[0].to(L.win_k.dtype))
        L.win_v.index_copy_(1, idx, v[0].to(L.win_v.dtype))
        L.stage_k.index_copy_(1, idx - L.start, uk[0].to(L.stage_k.dtype))
        L.wlen.add_(1)
        scale = self._scale(module, D)
        if not L.route_all:
            pl = L.plan
            # isin() picks its algorithm on the host (a sync, illegal in a capture)
            excl = (L.cand.unsqueeze(1) == L.slots.unsqueeze(0)).any(1) & (self.flag == 0)
            out, outpos, nsel, _ = route_fused(q[0, :, 0, :], pool, L.cand, L.cand_anc,
                                               self.cos_t, self.sin_t, scale, pl["k_eff"],
                                               pl["kbt"], pl["beta"], pl["P"], pl["kmax"], pl["R"],
                                               exclude=excl, async_out=True)
            apply_route(out, outpos, L.cand_anc, nsel, L.slots, L.anchors, L.count, self.flag)
        o = codes_static_attend(q, pool, L.slots, L.anchors, L.count, self.cos_t, self.sin_t,
                                L.win_k, L.win_v, L.wlen, H_q // H, scale)
        if o is None:
            raise RuntimeError("lean decode: no codes kernel configuration runs here")
        o = module.o_proj(o.transpose(1, 2).reshape(1, 1, H_q * D))
        return (o, None) if new_conv else (o, None, past_kv)

    # ── capture / replay ──────────────────────────────────────────────────
    def _snapshot(self):
        return {li: (L.wlen.clone(), L.slots.clone(), L.anchors.clone(), L.count.clone())
                for li, L in self.layers.items()}

    def _restore(self, snap):
        for li, (a, b, c, d) in snap.items():
            L = self.layers[li]
            L.wlen.copy_(a)
            L.slots.copy_(b)
            L.anchors.copy_(c)
            L.count.copy_(d)

    def _forward(self):
        return self.w.model(input_ids=self.ids, position_ids=self.pos, use_cache=False)

    def capture(self, input_ids, pos_tensor):
        global ACTIVE
        self.ids = input_ids.clone()
        self.pos = pos_tensor.clone()
        snap = self._snapshot()
        ACTIVE = self
        try:
            with torch.no_grad():
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(2):
                        self._forward()
                        self._restore(snap)
                torch.cuda.current_stream().wait_stream(side)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out = self._forward()
                self.logits = out.logits[:, -1, :]
            self._restore(snap)
            torch.cuda.synchronize()
        except Exception:
            torch.cuda.synchronize()
            self._restore(snap)
            raise
        finally:
            ACTIVE = None
        self.graph = g

    def step(self, input_ids, pos_tensor):
        """One decode token: [1, V] logits (a fresh tensor)."""
        if self.graph is None:
            self.capture(input_ids, pos_tensor)
        self.ids.copy_(input_ids, non_blocking=True)
        self.pos.copy_(pos_tensor, non_blocking=True)
        self.flag_host[0] = 1 if self.steps % self.interval == 0 else 0
        self.flag.copy_(self.flag_host, non_blocking=True)
        self.graph.replay()
        self.steps += 1
        self.n_new += 1
        return self.logits.clone()

    def full(self) -> bool:
        return self.n_new >= SPAN

    # ── leaving a span ────────────────────────────────────────────────────
    def flush(self):
        """Hand the span's tokens to the manager as token-by-token decode would."""
        torch.cuda.synchronize()
        mgr, sid = self.mgr, self.sid
        n = self.n_new
        if n:
            for t in range(n):
                for li in sorted(self.layers):
                    L = self.layers[li]
                    r = L.start + t
                    k = L.stage_k[:, t:t + 1].unsqueeze(0)
                    v = L.win_v[:, r:r + 1].unsqueeze(0)
                    mgr.ingest_streaming(sid, li, k, v)
        self._drain()
        self.graph = None
        self.layers = {}
        self.logits = None
        self.n_new = 0


def session_for(wrapper, sid):
    """The wrapper's lean session for sid, or None when eager decode must serve it."""
    st = wrapper.__dict__.setdefault("_dkv_lean", {})
    ent = st.get(sid)
    if ent == "declined":
        return None
    if ent is None:
        why = LeanSession.eligible(wrapper, sid)
        if why is not None:
            st[sid] = "declined"
            if os.environ.get("DKV_LEAN_WHY") == "1" or why not in ("off",):
                print(f"[DKV] lean CUDA-graph decode declined for this session: {why}",
                      file=sys.stderr, flush=True)
            return None
        ent = st[sid] = LeanSession(wrapper, sid)
    return ent
