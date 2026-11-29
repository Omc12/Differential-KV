#!/usr/bin/env python3
"""Scored multi-turn conversations over one long document.

WHAT THIS MEASURES
------------------
Every DKV quality number so far is single-turn: one prompt, one answer. In a
conversation, turn k+1 is served differently. The wrapper keeps the session and
prefills only the new tokens, so the follow-up is read against the history as
DKV left it after turn k -- already compressed into records -- and the rows a
block kept exact were chosen with turn 1's question in view. Neither happens
when the same text arrives as one fresh prompt.

So each follow-up turn is answered twice, by the same arm, from the SAME
token sequence:

  inc      the conversation as served: the session is extended in place.
  scratch  the identical transcript (the arm's own earlier answers included)
           prefilled from nothing in a fresh session.

inc - scratch, paired per turn, is the multi-turn effect and nothing else: same
arm, same tokens, only the serving path differs. Turn 1 is the same request in
both modes and is not re-run.

THE CONTROL THAT MUST READ ZERO
-------------------------------
The dense arm runs the same two modes (cache extended in place vs re-prefilled).
Attention is exact either way, so its inc/scratch answers should agree on every
turn; disagreements there measure the harness and kernel ordering, not
compression. Read DKV's delta only against that floor.

THE TASK
--------
A document of natural text (the repo's papers, not a tiled sentence: see
colab/needle_depth_sweep.py on why tiled filler inflates recall) with N facts
"The access code for <Name> is <7 digits>." spread through it. Q facts are
asked, one per turn, in random order; the rest are lookalike distractors. A
turn is correct when the first 7-digit number in the answer is the gold code.

Every turn records whether the prefix check reused the session (`reuse`). A
turn that silently re-prefilled is not a multi-turn measurement and is
excluded from the paired comparison.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ACTIVE = os.path.join(REPO, "ACTIVE_RUNTIME")
sys.path.insert(0, HERE)

NAT_FILES = ("ACTIVE_RUNTIME/nat_paper.txt", "benchmarks/berry_paper.txt",
             "benchmarks/random_features_paper.txt")
SYL = ["ka", "lo", "mi", "ren", "do", "va", "shi", "tor", "bel", "an", "zu",
       "pe", "gri", "mon", "sa", "fen", "il", "ro", "dak", "nu", "the", "or"]
CODE_RE = re.compile(r"(?<!\d)\d{7}(?!\d)")


# ── the document and the conversation script ───────────────────────────────

def _name(rng: random.Random) -> str:
    first = "".join(rng.choice(SYL) for _ in range(2)).capitalize()
    last = "".join(rng.choice(SYL) for _ in range(3)).capitalize()
    return f"{first} {last}"


def build_item(tok, ctx: int, seed: int, n_facts: int, n_asked: int) -> Dict[str, Any]:
    """A natural-text document of about `ctx` tokens with n_facts facts."""
    rng = random.Random(seed)
    names: List[str] = []
    while len(names) < n_facts:
        nm = _name(rng)
        if nm not in names:
            names.append(nm)
    codes: List[str] = []
    while len(codes) < n_facts:
        c = str(rng.randint(1_000_000, 9_999_999))
        if c not in codes:
            codes.append(c)
    facts = [f"The access code for {n} is {c}." for n, c in zip(names, codes)]

    parts = []
    for rel in NAT_FILES:
        fp = os.path.join(REPO, rel)
        if os.path.exists(fp):
            parts.append(io.open(fp, encoding="utf-8", errors="ignore").read())
    if not parts:
        raise SystemExit("no natural filler files found")
    body = tok.encode("\n\n".join(parts), add_special_tokens=False)
    fact_tokens = sum(len(tok.encode(f + "\n", add_special_tokens=False)) for f in facts)
    budget = max(1000, ctx - fact_tokens - 200)
    # Start the tiling at a seeded offset so items differ in their haystack too.
    off = rng.randrange(len(body))
    allf = (body[off:] + body * (budget // max(1, len(body)) + 2))[:budget]

    depths = sorted(rng.uniform(0.04, 0.96) for _ in range(n_facts))
    order = list(range(n_facts))
    rng.shuffle(order)                     # which fact sits at which depth
    cuts = [int(d * len(allf)) for d in depths]
    segs, prev = [], 0
    for cut in cuts:
        segs.append(tok.decode(allf[prev:cut]))
        prev = cut
    segs.append(tok.decode(allf[prev:]))
    doc = segs[0]
    fact_depth = {}
    for i, fi in enumerate(order):
        doc += "\n" + facts[fi] + "\n" + segs[i + 1]
        fact_depth[fi] = depths[i]

    asked = rng.sample(range(n_facts), n_asked)
    turns = [{"fact": fi, "name": names[fi], "gold": codes[fi],
              "depth": round(fact_depth[fi], 3),
              "question": (f"What is the access code for {names[fi]}? "
                           "Reply with the 7-digit code only.")}
             for fi in asked]
    return {"seed": seed, "doc": doc, "turns": turns,
            "n_facts": n_facts, "names": names, "codes": codes}


class Chat:
    """Builds a transcript that only ever grows by appending text.

    The model's chat template renders history differently from the turn being
    generated on some families (Qwen3 drops the think block from past assistant
    turns), so re-rendering the whole conversation each turn would change
    earlier tokens and defeat the prefix check. Instead the joiner between an
    answer and the next question, and the generation tail after it, are read
    off one template rendering and appended verbatim. Every arm and both modes
    see exactly the same text.
    """

    def __init__(self, tok, thinking: bool = False):
        self.tok = tok

        def render(msgs):
            try:
                return tok.apply_chat_template(msgs, tokenize=False,
                                               add_generation_prompt=True,
                                               enable_thinking=thinking)
            except (TypeError, ValueError):
                return tok.apply_chat_template(msgs, tokenize=False,
                                               add_generation_prompt=True)
        self.render = render
        s2 = render([{"role": "user", "content": "AAAQ1AAA"},
                     {"role": "assistant", "content": "BBBA1BBB"},
                     {"role": "user", "content": "CCCQ2CCC"}])
        b, c = s2.find("BBBA1BBB"), s2.find("CCCQ2CCC")
        if b < 0 or c < 0 or c < b:
            raise SystemExit("chat template did not render the probe turns verbatim")
        self.joiner = s2[b + len("BBBA1BBB"):c]
        self.tail = s2[c + len("CCCQ2CCC"):]

    def first(self, user: str) -> str:
        return self.render([{"role": "user", "content": user}])

    def follow(self, transcript: str, answer_text: str, question: str) -> str:
        return transcript + answer_text + self.joiner + question + self.tail


def first_code(text: str) -> Optional[str]:
    m = CODE_RE.search(text or "")
    return m.group(0) if m else None


# ── arms ───────────────────────────────────────────────────────────────────

class DenseArm:
    """Plain transformers. inc extends the cache; scratch re-prefills."""

    def __init__(self, model_id: str, quant: str, chunk: int):
        import kv_baselines as KB
        from run_longbench_cuda import load_plain, derive_stop_ids
        self.KB = KB
        self.tok, self.model = load_plain(model_id, quant, False)
        self.stop = derive_stop_ids(self.tok)
        self.chunk = chunk
        self.past, self.cached = None, []

    def _greedy(self, past, logits, pos: int, max_new: int):
        import torch
        gen = []
        with torch.no_grad():
            for _ in range(max_new):
                nid = int(torch.argmax(logits))
                gen.append(nid)
                o = self.model(input_ids=torch.tensor([[nid]], device="cuda"),
                               position_ids=torch.tensor([[pos]], device="cuda"),
                               past_key_values=past, use_cache=True)
                past, logits, pos = o.past_key_values, o.logits[0, -1], pos + 1
                if nid in self.stop:
                    break
        return gen, past

    def scratch(self, prompt: str, max_new: int):
        ids = self.tok(prompt).input_ids
        past, logits = self.KB.chunked_prefill(self.model, ids, "cuda", self.chunk)
        gen, past = self._greedy(past, logits, len(ids), max_new)
        return ids, gen, past

    def start(self, prompt: str, max_new: int):
        ids, gen, self.past = self.scratch(prompt, max_new)
        self.cached = ids + gen
        return ids, gen, {"reuse": False, "prefix_ok": True}

    def extend(self, prompt: str, max_new: int):
        import torch
        ids = self.tok(prompt).input_ids
        n = len(self.cached)
        if ids[:n] != self.cached:
            return ids, None, {"reuse": False, "prefix_ok": False}
        new = ids[n:]
        with torch.no_grad():
            o = self.model(input_ids=torch.tensor([new], device="cuda"),
                           position_ids=torch.tensor([list(range(n, n + len(new)))],
                                                     device="cuda"),
                           past_key_values=self.past, use_cache=True)
        gen, self.past = self._greedy(o.past_key_values, o.logits[0, -1],
                                      len(ids), max_new)
        self.cached = ids + gen
        return ids, gen, {"reuse": True, "prefix_ok": True}

    def end(self):
        self.past, self.cached = None, []


class DKVArm:
    """DKVHFWrapper as the serving path runs it (apply_best_decode_defaults)."""

    def __init__(self, model_id: str, quant: str, preset: str):
        os.environ.setdefault("DKV_RSVD_SEED", "1234")
        os.environ.setdefault("DKV_SVD_SEED", "1234")
        cwd = os.getcwd()
        os.chdir(ACTIVE)
        sys.path.insert(0, ACTIVE)
        from serving.decode_config import apply_best_decode_defaults
        apply_best_decode_defaults()
        from serving.hf_dkv_wrapper import DKVHFWrapper
        self.w = DKVHFWrapper(model_id=model_id,
                              config={"preset": preset, "quantization": quant or None})
        self.w.ensure_loaded()
        os.chdir(cwd)
        self.tok = self.w.tokenizer
        self.sid = None
        self._n = 0

    def _gen(self, sid: str, prompt: str, max_new: int):
        self.w.active_session = sid
        cap = io.StringIO()
        with contextlib.redirect_stdout(cap):
            self.w.generate(prompt, max_new_tokens=max_new, temperature=0.0,
                            top_p=1.0, repetition_penalty=1.0)
        log = cap.getvalue()
        ids = self.tok(prompt).input_ids
        stored = list(self.w._session_token_ids.get(sid, []))
        gen = stored[len(ids):] if stored[:len(ids)] == ids else None
        return ids, gen, log

    def scratch(self, prompt: str, max_new: int):
        self._n += 1
        sid = f"mt-scratch-{self._n}-{time.time_ns()}"
        try:
            ids, gen, _ = self._gen(sid, prompt, max_new)
        finally:
            try:
                self.w.clear_session(sid)
            except Exception:                                    # noqa: BLE001
                pass
        return ids, gen, None

    def start(self, prompt: str, max_new: int):
        self.sid = f"mt-{time.time_ns()}"
        ids, gen, _ = self._gen(self.sid, prompt, max_new)
        return ids, gen, {"reuse": False, "prefix_ok": gen is not None}

    def extend(self, prompt: str, max_new: int):
        stored = list(self.w._session_token_ids.get(self.sid, []))
        ids_new = self.tok(prompt).input_ids
        prefix_ok = ids_new[:len(stored)] == stored
        ids, gen, log = self._gen(self.sid, prompt, max_new)
        return ids, gen, {"reuse": "Reusing KV cache" in log, "prefix_ok": prefix_ok}

    def end(self):
        if self.sid:
            try:
                self.w.clear_session(self.sid)
            except Exception:                                    # noqa: BLE001
                pass
        self.sid = None


# ── one conversation ───────────────────────────────────────────────────────

def answer_text(tok, gen: Optional[List[int]], stop: set) -> str:
    """The generated answer as text, end-of-turn tokens removed (the chat
    joiner supplies them), special tokens otherwise kept so the transcript
    re-tokenizes to the ids the session holds."""
    if not gen:
        return ""
    g = list(gen)
    while g and g[-1] in stop:
        g.pop()
    return tok.decode(g, skip_special_tokens=False)


def run_conversation(arm, tok, chat: Chat, item: Dict[str, Any], gen_tokens: int,
                     stop: set) -> List[Dict[str, Any]]:
    import torch
    rows = []
    user1 = ("Read the document below. I will ask you several questions about it.\n\n"
             "<document>\n" + item["doc"] + "\n</document>\n\n" + item["turns"][0]["question"])
    prompt = chat.first(user1)
    for k, t in enumerate(item["turns"]):
        if k > 0:
            prompt = chat.follow(prompt, prev_answer, t["question"])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if k == 0:
            ids, gen, info = arm.start(prompt, gen_tokens)
        else:
            ids, gen, info = arm.extend(prompt, gen_tokens)
        torch.cuda.synchronize()
        inc_s = time.perf_counter() - t0
        inc = tok.decode(gen or [], skip_special_tokens=True).strip()
        row = {"turn": k + 1, "gold": t["gold"], "depth": t["depth"],
               "prompt_tokens": len(ids), "inc_text": inc[:200],
               "inc_ok": first_code(inc) == t["gold"], "inc_s": round(inc_s, 3),
               **info}
        if k > 0:
            t0 = time.perf_counter()
            _, sgen, _ = arm.scratch(prompt, gen_tokens)
            torch.cuda.synchronize()
            scr = tok.decode(sgen or [], skip_special_tokens=True).strip()
            row.update({"scr_text": scr[:200], "scr_ok": first_code(scr) == t["gold"],
                        "scr_s": round(time.perf_counter() - t0, 3),
                        "same_text": scr == inc})
        rows.append(row)
        print(f"    turn {k + 1}: gold {t['gold']} depth {t['depth']:.2f} | "
              f"inc {first_code(inc)} {'OK ' if row['inc_ok'] else 'BAD'}"
              + (f" | scratch {first_code(row['scr_text'])} "
                 f"{'OK ' if row['scr_ok'] else 'BAD'} same={row['same_text']}"
                 if k > 0 else "")
              + f" | reuse={row['reuse']} prefix_ok={row['prefix_ok']}", flush=True)
        if gen is None:
            break                          # cannot continue a conversation we lost
        prev_answer = answer_text(tok, gen, stop)
    arm.end()
    return rows


# ── report ─────────────────────────────────────────────────────────────────

def _boot_ci(xs: List[float], iters: int = 10000, seed: int = 1234):
    if not xs:
        return None, None, None
    rng = random.Random(seed)
    n = len(xs)
    means = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return sum(xs) / n, means[int(0.025 * iters)], means[int(0.975 * iters) - 1]


def report(paths: List[str]) -> None:
    from checkpoint import ResumableJSONL
    for p in paths:
        st = ResumableJSONL(p, config=None, strict_config=False, read_only=True)
        recs = [r for r in st.load_records() if r.get("turns")]
        if not recs:
            continue
        label = recs[0].get("label") or recs[0].get("arm")
        turns = [t for r in recs for t in r["turns"]]
        first = [t for t in turns if t["turn"] == 1]
        fol = [t for t in turns if t["turn"] > 1]
        valid = [t for t in fol if t.get("reuse") and "scr_ok" in t]
        print(f"\n== {os.path.basename(p)}  [{label}]  {len(recs)} conversations")
        acc = lambda ts, k: (sum(t[k] for t in ts) / len(ts) * 100) if ts else float("nan")  # noqa: E731
        print(f"  turn 1 correct            {acc(first, 'inc_ok'):6.1f}%  (n={len(first)})")
        print(f"  follow-ups, as served     {acc(fol, 'inc_ok'):6.1f}%  (n={len(fol)})")
        print(f"  follow-ups, from scratch  {acc(valid, 'scr_ok'):6.1f}%  (n={len(valid)} with reuse)")
        d = [float(t["inc_ok"]) - float(t["scr_ok"]) for t in valid]
        m, lo, hi = _boot_ci(d)
        if m is not None:
            print(f"  served - scratch          {m * 100:+6.1f} pts [{lo * 100:+.1f}, {hi * 100:+.1f}]")
        same = [t["same_text"] for t in valid]
        if same:
            print(f"  identical answer text     {sum(same)}/{len(same)}")
        miss = [t for t in fol if not t.get("reuse")]
        if miss:
            print(f"  turns without reuse       {len(miss)} (excluded; prefix_ok="
                  f"{[t.get('prefix_ok') for t in miss]})")
        by_turn: Dict[int, List[bool]] = {}
        for t in turns:
            by_turn.setdefault(t["turn"], []).append(t["inc_ok"])
        print("  by turn (served)          " + "  ".join(
            f"t{k}:{sum(v)}/{len(v)}" for k, v in sorted(by_turn.items())))


# ── main ───────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--arm", choices=["dense", "dkv"])
    ap.add_argument("--label", default="", help="row label, e.g. dkv_lowrank")
    ap.add_argument("--preset", default="mid")
    ap.add_argument("--quant", default="nf4")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--items", type=int, default=4)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--facts", type=int, default=20)
    ap.add_argument("--asked", type=int, default=5)
    ap.add_argument("--gen", type=int, default=24)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--out", default="")
    ap.add_argument("--report", nargs="*", default=None)
    args = ap.parse_args()

    if args.report is not None:
        import glob
        paths = []
        for pat in (args.report or ["paper/results/multiturn/*.jsonl"]):
            paths += sorted(glob.glob(pat))
        if not paths:
            raise SystemExit("no multiturn files matched")
        return report(paths)
    if not args.arm:
        raise SystemExit("--arm is required")

    from msvc_env import ensure_msvc
    ensure_msvc()
    from checkpoint import ResumableJSONL
    from code_fingerprint import decode_fingerprint
    label = args.label or args.arm
    tag = args.model.split("/")[-1]
    out = args.out or os.path.join(REPO, "paper", "results", "multiturn",
                                   f"{tag}_{label}_{args.ctx // 1024}k.jsonl")
    import torch
    if args.arm == "dkv":
        arm = DKVArm(args.model, args.quant, args.preset)
        from run_ruler_cuda import _resolved_store
        store_name = _resolved_store()
    else:
        arm = DenseArm(args.model, args.quant, args.chunk)
        store_name = None
    tok = arm.tok
    from run_longbench_cuda import derive_stop_ids
    stop = derive_stop_ids(tok)
    cfg = {"model": args.model, "arm": args.arm, "label": label, "preset": args.preset,
           "quant": args.quant, "ctx": args.ctx, "facts": args.facts, "asked": args.asked,
           "gen": args.gen, "dkv_store": store_name,
           "dkv_env": {k: v for k, v in os.environ.items() if k.startswith("DKV_")},
           "dkv_decode_rev": decode_fingerprint(), "protocol": "multiturn-v1"}
    store = ResumableJSONL(out, config=cfg)
    done = store.load_done()
    chat = Chat(tok)
    print(f"[multiturn] {label} on {args.model} @ {args.ctx}, store={store_name}, out={out}")
    for i in range(args.items):
        seed = args.seed0 + i
        key = f"{args.ctx}#{seed}"
        if key in done:
            print(f"  skip {key}")
            continue
        item = build_item(tok, args.ctx, seed, args.facts, args.asked)
        print(f"  conversation {key}: {len(item['turns'])} turns", flush=True)
        torch.cuda.reset_peak_memory_stats()
        rows = run_conversation(arm, tok, chat, item, args.gen, stop)
        peak = torch.cuda.max_memory_allocated() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        store.append(key, arm=args.arm, label=label, ctx=args.ctx, seed=seed,
                     turns=rows, peak_gb=peak, spilled=bool(peak > 0.94 * total))
    store.close()
    report([out])


if __name__ == "__main__":
    main()
