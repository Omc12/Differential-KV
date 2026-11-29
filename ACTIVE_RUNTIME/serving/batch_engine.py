import asyncio
import gc
import os
import re
import sys
import time
import threading
import torch
from collections import Counter
from typing import Dict, List, Optional, Any
from transformers import AutoTokenizer

class BatchRequest:
    def __init__(self, session_id: str, prompt: str, max_tokens: int, temperature: float, top_p: float, repetition_penalty: float):
        self.session_id = session_id
        self.prompt = prompt
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty

        self.prompt_ids: List[int] = []
        self.generated_ids: List[int] = []
        self.is_prefilled = False
        self.is_finished = False
        self.chunks_queue = asyncio.Queue()
        self.buffer = []
        self.first_token_time = None
        self.start_time = time.time()
        self.cancelled = False
        self.decoded_text = ""
        self.prefill_offset = 0
        # ── Repetition-loop detection state ──────────────────────────────
        # Tracks whether a token n-gram repetition loop has been detected.
        # When True, _sample switches to a wider penalty window (256 tokens)
        # and _emit_token terminates generation early.
        self.repetition_loop_detected: bool = False
        self._ngram_window: List[int] = []  # rolling window for n-gram counts
        # THIS REQUEST'S OWN KV CACHE.
        #
        # The engine used to pass no past_key_values at all, which left DKV's
        # session interception as the only thing supplying a cache -- and DKV
        # declines below its engage threshold, so a short prompt decoded with NO
        # history and degenerated after the first token. Forcing engagement is
        # not the fix either: at the ranks these paths use it returns the history
        # compressed hard enough to wreck the text ('Sure, we apologizeative
        # severas Noorder.c...'), which is the same failure wearing a suit.
        #
        # Threading a real cache lets DKV bypass exactly as it is designed to at
        # short context, and the model gets EXACT history.
        self.past_kv = None

    @property
    def total_seq_len(self) -> int:
        """Total tokens seen so far = prompt + all generated tokens."""
        return len(self.prompt_ids) + len(self.generated_ids)

# ---------------------------------------------------------------------------
# Reference-list normalizer (Fix 1)
# ---------------------------------------------------------------------------

def _normalize_references(text: str) -> str:
    """Normalise citation-list formatting inconsistencies produced by the model.

    The model occasionally mixes styles in a single reference list:
      * [1] Author ...         <- bullet prefix
      [2] Author ...           <- clean
      In [3], Author ...       <- "In [N]," prefix

    This function rewrites every entry in the reference block to the clean
    "[N] Author ..." style, removing leading bullets and "In [N]," prefixes
    so the list is visually consistent.  The body text outside the reference
    section is left completely untouched.
    """
    lines = text.split('\n')
    
    # 1. Search for a reference header line
    header_re = re.compile(r'\b(references?|bibliography|works\s+cited|reference\s+list|sources|citations)\b', re.IGNORECASE)
    header_idx = None
    for i, line in enumerate(lines):
        if len(line) <= 100 and header_re.search(line):
            header_idx = i
            # Keep searching to find the last/most relevant header
    
    # 2. Find matching reference entries
    ref_entry_re = re.compile(r'^(?:[iI]n\s+)?(?:[*\-•]\s*)?\[\d+\]')
    unambiguous_re = re.compile(r'^(?:[*\-•]\s*)?\[\d+\]')
    
    matching_indices = []
    unambiguous_indices = []
    for i, line in enumerate(lines):
        # If header found, only look after the header
        if header_idx is not None and i <= header_idx:
            continue
        stripped = line.strip()
        if ref_entry_re.match(stripped):
            matching_indices.append(i)
            if unambiguous_re.match(stripped):
                unambiguous_indices.append(i)
                
    # If a header was found but no matching entries after it, check the whole text
    if header_idx is not None and not matching_indices:
        matching_indices = []
        unambiguous_indices = []
        for i, line in enumerate(lines):
            stripped = line.strip()
            if ref_entry_re.match(stripped):
                matching_indices.append(i)
                if unambiguous_re.match(stripped):
                    unambiguous_indices.append(i)
        header_idx = None

    if not matching_indices:
        return text
        
    # Determine the start of the reference block.
    if header_idx is not None:
        ref_start_idx = header_idx + 1
    elif unambiguous_indices:
        # Start at the first unambiguous entry
        ref_start_idx = unambiguous_indices[0]
    else:
        # If no header and no unambiguous entries, do not normalize
        return text
                
    body = '\n'.join(lines[:ref_start_idx])
    ref_block = '\n'.join(lines[ref_start_idx:])
    
    pattern = re.compile(
        r'^\s*'                   # leading spaces
        r'(?:[iI]n\s+)?'          # optional "In" or "in"
        r'(?:[*\-•]\s*)?'         # optional bullet
        r'(\[\d+\])'              # captured citation [N]
        r'(?:,\s*|\.\s*|\s+)?',   # optional comma, period, spaces after the citation
        re.MULTILINE
    )
    normalized_ref_block = pattern.sub(r'\1 ', ref_block)
    
    if body:
        return body + '\n' + normalized_ref_block
    return normalized_ref_block



# ---------------------------------------------------------------------------
# Repetition-loop detector (Fix 2)
# ---------------------------------------------------------------------------

# Minimum number of generated tokens before we bother checking for loops.
_LOOP_CHECK_MIN_TOKENS = 30
# N-gram size used for loop detection.
_LOOP_NGRAM_N = 5
# If the most-common n-gram occupies more than this fraction of the window,
# we declare a repetition loop.
_LOOP_NGRAM_THRESHOLD = 0.35
# How many of the most recent tokens we inspect for the n-gram analysis.
_LOOP_NGRAM_WINDOW = 80


def _detect_repetition_loop(generated_ids: List[int]) -> bool:
    """Return True if the recent token stream shows a repetition loop.

    Robust against:
      - exact token-level loops (e.g. ero ero ero ...)
      - long exact repeats (e.g. duplicate markdown table rows of period 10-120)
      - near-repeating patterns with slight variation (e.g. incrementing indices)
    """
    n = len(generated_ids)
    if n < 30:
        return False
    
    # 1. Exact match check for period K (10 to 120)
    # Catches exact structural repetitions (like identical rows) instantly
    for K in range(10, min(120, n // 2)):
        if generated_ids[-K:] == generated_ids[-2*K:-K]:
            return True
            
    # 2. Unique N-gram ratio check over a wider window (up to 256 tokens)
    # Catches near-repeats (like rows with changing counts/index numbers)
    window_size = min(256, n)
    window = generated_ids[-window_size:]
    ng = 5
    if len(window) >= ng + 1:
        ngrams = [tuple(window[i:i + ng]) for i in range(len(window) - ng + 1)]
        counts = Counter(ngrams)
        unique_ratio = len(counts) / len(ngrams)
        if unique_ratio < 0.40:
            return True
            
    return False



_REP_EXEMPT_CACHE = {}
_REP_DECODE_CACHE = {}


def _in_table_line(generated_ids, tokenizer, max_walk=64):
    """True when the CURRENT output line (plus the previous line — row STARTS
    must count, or row-key tokens stay penalized and the model derails at
    every new row: '| KxK: | 78.6 ...' with the other table's values pouring
    in) looks like structured numeric output: >= 2 standalone '|'/'&'
    separators, or >= 3 exempt-class tokens (digit-bearing or separator)
    across the two-line window — the latter covers PDF-style and 'key: value'
    record output with no pipes at all (measured 2026-07-13: the
    aligned-table probe collapsed to ONE record reused for every row).
    While this holds the caller suspends the repetition penalty entirely —
    reproducing a table row is VERBATIM output, and any penalized token
    (digit, space, cell word) slides the argmax to the nearest unpenalized
    neighbor (measured: header + EMPTY '| | | |' rows with digits exempted
    but glue still penalized; full rows only at penalty 1.0). Generation-side
    mirror of the capture-side _detect_table_rows rules; loop recovery is
    unaffected (caller checks loop_detected first)."""
    seps = 0
    numerics = 0
    n = 0
    lines_seen = 0
    cache = _REP_DECODE_CACHE
    for tid in reversed(generated_ids):
        n += 1
        if n > max_walk:
            break
        s = cache.get(tid)
        if s is None:
            try:
                s = tokenizer.decode([tid])
            except Exception:
                s = ""
            cache[tid] = s
        if "\n" in s:
            lines_seen += 1
            if lines_seen >= 2:
                break
            continue
        sc = s.strip()
        if sc in ("|", "&"):
            seps += 1
            numerics += 1
        elif any(c.isdigit() for c in sc):
            numerics += 1
        if seps >= 2 or numerics >= 3:
            return True
    return False


def _filter_penalty_ids(ids, tokenizer):
    """Drop digit-bearing and table-separator tokens from a penalty id list.

    Repetition penalty exists to stop word-loop disfluency; over digits it
    actively corrupts faithful reproduction of numeric content — reproducing
    a table penalizes every pipe/digit after the first row and the argmax
    flips to a wrong-but-unpenalized number (measured 2026-07-13: CLI 12k
    table reproduction 0/6 rows at the default 1.15 vs 6/6 through the
    raw-argmax probe on the identical compressed state; values migrated
    across tables exactly as in the user-reported NAT-paper failure).
    Digits carry semantics, not fluency. Loop recovery is unaffected: the
    caller skips this filter while repetition_loop_detected is set, so the
    escalated 1.3/256 penalty still breaks digit loops ("7741-7741-").
    DKV_REP_PENALTY_PROTECT_NUMERIC=0 restores the old behavior."""
    keep = []
    cache = _REP_EXEMPT_CACHE
    for tid in ids:
        ex = cache.get(tid)
        if ex is None:
            try:
                s = tokenizer.decode([tid])
            except Exception:
                s = ""
            ex = any(c.isdigit() for c in s) or s.strip() in ("|", "&")
            cache[tid] = ex
        if not ex:
            keep.append(tid)
    return keep


@torch.jit.script
def _sample_gpu_jit(
    logits: torch.Tensor,                # [1, vocab_size]
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    generated_ids: torch.Tensor,        # [N_gen]
    prompt_ids: torch.Tensor,           # [N_prompt] — last 512 unique prompt tokens
) -> torch.Tensor:
    # 1. Repetition penalty — applied over BOTH generated tokens AND prompt tokens.
    # Without penalizing prompt tokens, the first generated token after a long prefill
    # has no diversity pressure and will freely pick the most frequent token in the
    # 6000-token context (which is always a word from the paper → recitation).
    if repetition_penalty != 1.0:
        vocab_size = logits.shape[-1]
        # Merge generated + prompt penalty sets. Generated IDs take priority.
        parts = []
        if generated_ids.numel() > 0:
            parts.append(generated_ids)
        if prompt_ids.numel() > 0:
            parts.append(prompt_ids)
        if parts:
            combined = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
            penalty_ids = torch.unique(combined)
            penalty_ids = penalty_ids[penalty_ids < vocab_size]
            if penalty_ids.numel() > 0:
                scores = logits[0, penalty_ids]
                # Standard repetition-penalty formula
                scores = torch.where(scores > 0.0, scores / repetition_penalty, scores * repetition_penalty)
                logits[0].scatter_(0, penalty_ids, scores)

    # SANITISE BEFORE THE GREEDY RETURN, not after it.
    #
    # This used to argmax the raw logits and only nan_to_num on the SAMPLED
    # path below, so greedy decoding -- the one mode that is supposed to be
    # reproducible -- was the one mode with no NaN guard. torch.argmax over a
    # tensor containing NaN returns an implementation-defined index, and which
    # index that is can move with reduction order, so the same NaN logits chose
    # different tokens run to run.
    #
    # That is measurable here: DKV_ENGINE_LOGIT_TRACE=1 on test_formatting shows
    # 'max=nan sum=nan' on the prefill logits in one run and a finite
    # 'max=3.412109' in another, with completely different continuations
    # following. It also explains why DKV_DETERMINISTIC=1 did not fix that test
    # and broke another: the flag pins the SDPA backend, but the NaN is in the
    # logits and argmax over NaN varies independently of it.
    #
    # Sanitising first does not hide the NaN -- whatever produces it upstream is
    # still wrong and still worth finding -- but it makes greedy decode a
    # FUNCTION of the logits again, which is what callers assume.
    logits = torch.nan_to_num(logits, nan=-100.0, posinf=100.0, neginf=-100.0)

    if temperature <= 0.01:
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits = logits / temperature
    
    probs = torch.softmax(logits, dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    
    probs_sum = probs.sum(dim=-1, keepdim=True)
    if (probs_sum == 0.0).any():
        probs = torch.ones_like(probs) / float(probs.shape[-1])
    else:
        probs = probs / probs_sum

    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        mask = (cumulative - sorted_probs) > top_p
        sorted_probs = torch.where(mask, torch.zeros_like(sorted_probs), sorted_probs)
        psum = sorted_probs.sum(dim=-1, keepdim=True)
        sorted_probs = sorted_probs / torch.where(psum == 0.0, torch.ones_like(psum), psum)
        sampled = torch.multinomial(sorted_probs, num_samples=1)
        return sorted_indices.gather(-1, sampled)

    return torch.multinomial(probs, num_samples=1)


class CUDAStreamManager:
    """
    Manages CUDA streams for concurrent execution of prefill and decode tasks.
    Uses high-priority stream for decode to minimize latency, and low-priority for prefill.
    """
    def __init__(self):
        self.device_has_cuda = torch.cuda.is_available()
        if self.device_has_cuda:
            try:
                self.decode_stream = torch.cuda.Stream(priority=-1)
                self.prefill_stream = torch.cuda.Stream(priority=0)
            except Exception:
                self.decode_stream = torch.cuda.Stream()
                self.prefill_stream = torch.cuda.Stream()
        else:
            self.decode_stream = None
            self.prefill_stream = None

    def get_decode_stream(self):
        return self.decode_stream if self.device_has_cuda else None

    def get_prefill_stream(self):
        return self.prefill_stream if self.device_has_cuda else None


def _eng_logit_trace(tag, req, logits):
    """DKV_ENGINE_LOGIT_TRACE=1 -- fingerprint the engine's own logits.

    The wrapper's DKV_LOGIT_TRACE never fires on this path: the engine calls
    model() directly rather than going through the wrapper's decode loop. This
    is the same instrument at the engine's two sampling sites, so a passing run
    and a failing one can be diffed token by token.
    """
    import os as _o, sys as _s
    if _o.environ.get("DKV_ENGINE_LOGIT_TRACE") != "1":
        return
    try:
        _l = logits.float()
        print(f"[ENGLOGIT] {tag} sess={getattr(req, 'session_id', '?')} "
              f"n={len(getattr(req, 'generated_ids', []))} "
              f"argmax={int(_l.argmax())} max={float(_l.max()):.6f} "
              f"sum={float(_l.sum()):.3f}", file=_s.stderr, flush=True)
    except Exception:                                            # noqa: BLE001
        pass


class ContinuousBatchEngine:
    def __init__(self, wrapper, max_batch_size=8, draft_wrapper=None):
        self.wrapper = wrapper
        self.cuda_stream_manager = CUDAStreamManager()
        self.max_batch_size = max_batch_size
        self.draft_wrapper = draft_wrapper
        self.active_requests: List[BatchRequest] = []
        self.incoming_queue = asyncio.Queue()
        self.is_running = False
        self._loop_task = None

        if self.draft_wrapper is not None:
            from plugins.speculative import SpeculativeDecodingPlugin
            from plugins.dkv_as_draft import DKVAsDraftPlugin
            draft_plugin = DKVAsDraftPlugin(self.draft_wrapper)
            self.speculative_decoder = SpeculativeDecodingPlugin(self.wrapper, draft_plugin)

        if torch.backends.mps.is_available():
            try:
                import os
                cfg = getattr(self.wrapper.manager, "config", None)
                watermark = cfg.mps_watermark if cfg is not None else 0.0
                if cfg is not None:
                    approx = "1" if cfg.approximate_attn else "0"
                    os.environ["DKV_MPS_APPROXIMATE_ATTN"] = approx
                else:
                    if os.environ.get("DKV_MPS_APPROXIMATE_ATTN") is None:
                        os.environ["DKV_MPS_APPROXIMATE_ATTN"] = "1"
                os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = str(watermark)
                if watermark > 0:
                    torch.mps.set_per_process_memory_fraction(watermark)
            except Exception as e:
                print(f"[DKV] WARNING: Failed to set MPS memory fraction: {e}")

        self.tokenizer = self.wrapper.tokenizer
        self.pad_token_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        self._alphanumeric_tokens = {}
        self.session_token_ids = {}
        
        # Universal stop tokens inherited from wrapper
        self.stop_token_ids = getattr(self.wrapper, "stop_token_ids", {self.tokenizer.eos_token_id})
        
        # Track decode steps for periodic memory sweeps
        self.decode_steps_since_gc = 0
        self._prefill_input_buf = None
        self._prefill_pos_buf   = None

        # Track activity and idle timeouts (similar to Ollama)
        self.last_active_time = time.time()
        try:
            self.idle_timeout_seconds = float(os.environ.get("DKV_MODEL_IDLE_TIMEOUT", "300"))
        except Exception:
            self.idle_timeout_seconds = 300.0
        print(f"[DKV] Idle model unloading configured for {self.idle_timeout_seconds} seconds of inactivity.")

    # ── VRAM instrumentation ────────────────────────────────────────────

    def _log_vram(self, tag: str):
        """Log VRAM stats (allocated and reserved) under a human-readable tag.
        Only active when DKV_TELEMETRY=1 to avoid overhead in production."""
        if os.environ.get("DKV_TELEMETRY", "0") != "1":
            return
        if not torch.cuda.is_available():
            return
        alloc_gb = torch.cuda.memory_allocated() / 1024 ** 3
        resv_gb  = torch.cuda.memory_reserved()   / 1024 ** 3
        print(f"[DKV VRAM] [{tag}] allocated={alloc_gb:.3f} GB  reserved={resv_gb:.3f} GB")

    def _post_prefill_cleanup(self):
        """
        Run once after prefill + GPU SVD compression completes.
        Releases any allocator-held staging buffers.
        """
        import gc
        gc.collect()
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        else:
            # Safe Apple Silicon / MPS fallback
            _mps = getattr(torch, "mps", None)
            if _mps is not None:
                _empty = getattr(_mps, "empty_cache", None)
                _sync = getattr(_mps, "synchronize", None)
                if _empty is not None:
                    _empty()
                if _sync is not None:
                    _sync()
        
        if os.environ.get("DKV_TELEMETRY", "0") == "1":
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / 1024**3
                reserved  = torch.cuda.memory_reserved()  / 1024**3
                print(f"[DKV] Post-prefill: {allocated:.2f}GB allocated, "
                      f"{reserved:.2f}GB reserved")
            else:
                print(f"[DKV] Post-prefill cleanup completed (non-CUDA platform).")

    # ── Compression barrier ─────────────────────────────────────────────

    async def _wait_for_compression(self, session_id: str, timeout_s: float = 30.0):
        """
        Non-blocking async wait until every block for *session_id* has left
        the SUBMITTED state (async SVD compressor is done), OR timeout elapses.

        CRITICAL: uses `await asyncio.sleep()` so the event loop is NEVER
        blocked. A sync `time.sleep()` here would freeze the entire server,
        causing SSE streams to idle-timeout and responses to appear truncated.
        """
        is_draft = session_id.endswith("_draft")
        wrapper = self.draft_wrapper if (is_draft and self.draft_wrapper is not None) else self.wrapper
        mgr = wrapper.manager
        streaming_mgr = getattr(mgr, "_streaming_mgr", None)
        if streaming_mgr is None:
            return

        session_blocks = streaming_mgr.session_blocks.get(session_id, {})
        if not session_blocks:
            return

        deadline = time.monotonic() + timeout_s
        check_interval = 0.005  # 5 ms async yield — event loop stays live

        while time.monotonic() < deadline:
            if hasattr(mgr, "finalize_compressed_blocks"):
                mgr.finalize_compressed_blocks()

            found_submitted = False
            for layer_idx, blocks in session_blocks.items():
                for block in blocks:
                    if getattr(block, "state", None) in ("SUBMITTED", "CPU_COMPRESSED"):
                        found_submitted = True
                        break
                if found_submitted:
                    break
            if not found_submitted:
                return  # All blocks compressed — safe to start decode
            await asyncio.sleep(check_interval)  # yield to event loop, stream chunks etc.

        # Timeout — warn but don’t block decode indefinitely
        if os.environ.get("DKV_TELEMETRY", "0") == "1":
            print(f"[DKV BatchEngine] WARNING: compression barrier timed out after {timeout_s}s "
                  f"for session {session_id}. Some blocks may still be SUBMITTED.")

    # ── SVD thread priority helpers ──────────────────────────────────────

    def _boost_compressor_priority(self):
        """Temporarily raise SVD worker thread priority during prefill burst.
        On Windows uses SetThreadPriority. On POSIX uses os.nice()."""
        compressor = getattr(self.wrapper.manager, "_compressor", None)
        if compressor is None:
            return
        workers = getattr(compressor, "_workers", [])
        if not workers:
            return
        try:
            import sys
            if sys.platform == "win32":
                import ctypes
                THREAD_PRIORITY_ABOVE_NORMAL = 1
                for t in workers:
                    handle = ctypes.windll.kernel32.OpenThread(0x0060, False, t.ident)  # THREAD_SET_INFORMATION | THREAD_QUERY_INFORMATION
                    if handle:
                        ctypes.windll.kernel32.SetThreadPriority(handle, THREAD_PRIORITY_ABOVE_NORMAL)
                        ctypes.windll.kernel32.CloseHandle(handle)
            else:
                # POSIX: renice to -5 (higher priority), clamped by OS permission
                for t in workers:
                    try:
                        os.setpriority(os.PRIO_PROCESS, t.ident, -5)
                    except PermissionError:
                        pass
        except Exception:
            pass  # Priority boost is best-effort

    def _restore_compressor_priority(self):
        """Restore SVD worker threads back to normal priority."""
        compressor = getattr(self.wrapper.manager, "_compressor", None)
        if compressor is None:
            return
        workers = getattr(compressor, "_workers", [])
        if not workers:
            return
        try:
            import sys
            if sys.platform == "win32":
                import ctypes
                THREAD_PRIORITY_NORMAL = 0
                for t in workers:
                    handle = ctypes.windll.kernel32.OpenThread(0x0060, False, t.ident)
                    if handle:
                        ctypes.windll.kernel32.SetThreadPriority(handle, THREAD_PRIORITY_NORMAL)
                        ctypes.windll.kernel32.CloseHandle(handle)
            else:
                for t in workers:
                    try:
                        os.setpriority(os.PRIO_PROCESS, t.ident, 0)
                    except PermissionError:
                        pass
        except Exception:
            pass

    def start(self):
        if not self.is_running:
            self.is_running = True
            self._loop_task = asyncio.create_task(self._batch_loop())

    async def stop(self):
        self.is_running = False
        if self._loop_task:
            self._loop_task.cancel()
        
        # Cleanly stop wrapper background threads
        if hasattr(self, 'wrapper') and self.wrapper is not None:
            if hasattr(self.wrapper, 'stop'):
                self.wrapper.stop()
                
        # Purge class-level TritonDKV reconstruction buffers
        try:
            from native_core.sparse_decode.triton_fused_decode import TritonDKV
            if hasattr(TritonDKV, '_recon_buffers'):
                TritonDKV._recon_buffers.clear()
        except Exception as e:
            print(f"[DKV] Warning: failed to clear TritonDKV reconstruction buffers: {e}")

    async def submit(self, session_id: str, payload: Dict) -> asyncio.Queue:
        # Ensure model is loaded on demand when a request arrives
        if hasattr(self.wrapper, "ensure_loaded"):
            self.wrapper.ensure_loaded()
        if self.draft_wrapper is not None and hasattr(self.draft_wrapper, "ensure_loaded"):
            self.draft_wrapper.ensure_loaded()
        self.last_active_time = time.time()

        req = BatchRequest(
            session_id=session_id,
            prompt=payload["prompt"],
            max_tokens=payload.get("max_tokens", 16384),
            temperature=payload.get("temperature", 0.7),
            top_p=payload.get("top_p", 0.9),
            repetition_penalty=payload.get("repetition_penalty", 1.15)
        )

        encoded = self.tokenizer(req.prompt, return_tensors="pt", add_special_tokens=False)
        req.prompt_ids = encoded.input_ids[0].tolist()

        # ---------------------------------------------------------------------------
        # Input token limit guard
        # Default hard limit is 32,768 tokens. Raise it with DKV_MAX_INPUT_TOKENS.
        # Inputs above the WARN threshold (75% of limit) get a yellow warning.
        # Inputs above the limit get truncated to the limit with a clear message
        # instead of crashing Python with an MPS OOM.
        # ---------------------------------------------------------------------------
        _max_input_tokens = int(os.environ.get("DKV_MAX_INPUT_TOKENS", "32768"))
        _warn_threshold   = int(_max_input_tokens * 0.75)
        n_prompt_tokens   = len(req.prompt_ids)

        if n_prompt_tokens > _max_input_tokens:
            truncated_to = _max_input_tokens
            print(
                f"\n[DKV] ⚠️  INPUT TOO LARGE: {n_prompt_tokens:,} tokens (limit {_max_input_tokens:,}).\n"
                f"[DKV] Truncating to {truncated_to:,} tokens to prevent OOM crash.\n"
                f"[DKV] Tip: raise the limit with  DKV_MAX_INPUT_TOKENS=65536  "
                f"(ensure your Mac has enough unified memory).\n",
                file=sys.stderr
            )
            req.prompt_ids = req.prompt_ids[:truncated_to]
            # Re-decode truncated ids so prompt string stays in sync
            req.prompt = self.tokenizer.decode(req.prompt_ids, skip_special_tokens=False)
        elif n_prompt_tokens > _warn_threshold:
            print(
                f"[DKV] ⚠️  Large input: {n_prompt_tokens:,} tokens "
                f"({n_prompt_tokens / _max_input_tokens * 100:.0f}% of {_max_input_tokens:,} limit). "
                f"Prefill may take {n_prompt_tokens // 50:.0f}–{n_prompt_tokens // 30:.0f}s on MPS.",
                file=sys.stderr
            )

        # O(1) Smart Prefix Check: check if the session already has resident KV cache.
        # If so, mark the cached length so prefill is incremental (avoiding O(N) re-prefill of history).
        #
        # IMPORTANT: session_token_ids[session_id] stores the FULL prompt token IDs from the
        # previous turn (chat-template-rendered), NOT prompt_ids + generated_ids concatenated.
        # This is because the chat template wraps assistant responses in special tokens
        # (<|im_start|>assistant\n...\n<|im_end|>), so raw concat does NOT match the new prompt.
        # The registry is updated at the end of each turn via update_session_token_prefix().
        req.cached_len = 0
        # Diagnostic/safety dial: DKV_PREFIX_SHARING=0 forces a fresh
        # prefill every turn (frees the stale session KV first), bypassing
        # cache reuse, rollback, and cross-session cloning below.
        if os.environ.get("DKV_PREFIX_SHARING", "1") == "0":
            self._free_session_kv(session_id)
            if self.draft_wrapper is not None:
                self._free_session_kv(session_id + "_draft", is_draft=True)
        elif self._model_keeps_layer_state():
            # Hybrid models (Qwen3.5's gated delta-net layers) keep recurrent
            # state in the transformers cache, not in DKV's pool. Each request
            # here starts with req.past_kv = None, so a reused or cloned DKV
            # history would be read by layers that have forgotten it: measured
            # in hf_dkv_wrapper as follow-ups at 41.7% against 87.5% re-prefilled.
            # The wrapper now carries that state across turns; this engine does
            # not yet, so it re-prefills every turn on such models (correct,
            # slower). Batched decode on them is a separate open issue: the
            # batched forward passes no cache at all.
            self._free_session_kv(session_id)
            if self.draft_wrapper is not None:
                self._free_session_kv(session_id + "_draft", is_draft=True)
        elif hasattr(self.wrapper.manager, "get_session_sequence_length"):
            cached_len = self.wrapper.manager.get_session_sequence_length(session_id)
            if cached_len > 0 and cached_len < len(req.prompt_ids):
                stored_ids = self.session_token_ids.get(session_id, [])
                # Compare the STORED prefix (which is the re-tokenized full context from the
                # previous turn) against the beginning of the current prompt.
                # We only need to verify up to cached_len tokens match.
                compare_len = min(cached_len, len(stored_ids))
                if compare_len > 0 and req.prompt_ids[:compare_len] == stored_ids[:compare_len]:
                    req.cached_len = cached_len
                    print(f"[DKV BatchEngine] Found cached history for session {session_id}: "
                          f"length {cached_len} tokens (verified {compare_len} token prefix). Reusing KV cache!")
                else:
                    mismatch_idx = -1
                    if compare_len > 0:
                        for idx in range(compare_len):
                            if idx >= len(req.prompt_ids) or idx >= len(stored_ids) or req.prompt_ids[idx] != stored_ids[idx]:
                                mismatch_idx = idx
                                break
                    print(f"[DKV BatchEngine] Prefix mismatch at token index {mismatch_idx}: "
                          f"new_prompt_token={req.prompt_ids[mismatch_idx] if mismatch_idx >= 0 else None}, "
                          f"stored_token={stored_ids[mismatch_idx] if mismatch_idx >= 0 else None}")
                    print(f"[DKV BatchEngine] Prefix mismatch details for session {session_id}: "
                          f"cached_len={cached_len}, stored={len(stored_ids)}, new_prompt={len(req.prompt_ids)}.")
                    
                    if mismatch_idx > 32:
                        print(f"[DKV BatchEngine] Partially rolling back session {session_id} to token index {mismatch_idx} instead of fully clearing.")
                        self.wrapper.rollback_session(session_id, mismatch_idx, clear_srl=True)
                        if self.draft_wrapper is not None:
                            self.draft_wrapper.rollback_session(session_id + "_draft", mismatch_idx, clear_srl=True)
                        req.cached_len = mismatch_idx
                        self.session_token_ids[session_id] = stored_ids[:mismatch_idx]
                    else:
                        print(f"[DKV BatchEngine] Clearing stale KV cache and re-prefilling from scratch.")
                        # The stored context diverged — clear so we get a fresh prefill
                        self._free_session_kv(session_id)
                        if self.draft_wrapper is not None:
                            self._free_session_kv(session_id + "_draft", is_draft=True)

            # Token-level prefix search fallback: if no match in the current session, search other active sessions
            if req.cached_len == 0:
                longest_match_len = 0
                best_sid = None
                for sid, stored_ids in self.session_token_ids.items():
                    if sid == session_id:
                        continue
                    
                    session_seq_len = self.wrapper.manager.get_session_sequence_length(sid)
                    limit = min(len(stored_ids), len(req.prompt_ids) - 1)
                    limit = min(limit, session_seq_len)
                    
                    if limit > 0:
                        match_len = 0
                        if req.prompt_ids[:limit] == stored_ids[:limit]:
                            match_len = limit
                        else:
                            for idx in range(limit):
                                if req.prompt_ids[idx] != stored_ids[idx]:
                                    break
                                match_len = idx + 1
                        
                        if match_len >= 32 and match_len > longest_match_len:
                            longest_match_len = match_len
                            best_sid = sid
                
                if best_sid is not None:
                    # Clear any existing KV blocks allocated for the destination session_id before cloning
                    self._free_session_kv(session_id)
                    if self.draft_wrapper is not None:
                        self._free_session_kv(session_id + "_draft", is_draft=True)
                    
                    # Clone the matching session's KV cache (zero-copy metadata cloning)
                    self.wrapper.clone_session(best_sid, session_id)
                    if self.draft_wrapper is not None:
                        self.draft_wrapper.clone_session(best_sid + "_draft", session_id + "_draft")
                    
                    # If the cloned session's KV cache is longer than the matched prefix length,
                    # roll it back to match length (e.g. if the matching session was stopped mid-generation).
                    cloned_len = self.wrapper.manager.get_session_sequence_length(session_id)
                    if cloned_len > longest_match_len:
                        print(f"[DKV BatchEngine] Cloned session {session_id} has length {cloned_len} tokens, "
                              f"but matched prefix is {longest_match_len} tokens. Rolling back cloned cache to match length.")
                        self.wrapper.rollback_session(session_id, longest_match_len, clear_srl=True)
                        if self.draft_wrapper is not None:
                            self.draft_wrapper.rollback_session(session_id + "_draft", longest_match_len, clear_srl=True)
                    
                    # Update local token registry
                    self.session_token_ids[session_id] = self.session_token_ids[best_sid][:longest_match_len]
                    req.cached_len = longest_match_len
                    print(f"[DKV BatchEngine] Auto-matched sharing prefix from session {best_sid}: matched length {longest_match_len} tokens. Cloned KV cache successfully!")

        await self.incoming_queue.put(req)
        return req.chunks_queue

    def _model_keeps_layer_state(self) -> bool:
        """True if some layer keeps its history in the transformers cache.

        DKV owns every attention layer's history; a transformers cache built
        for the model whose layers are all plain `DynamicLayer`s therefore
        carries nothing across turns. Any other layer type (a hybrid's
        linear-attention layer) does, and reusing DKV's history without it is
        wrong. Unknown layouts count as stateful.
        """
        cached = getattr(self, "_keeps_layer_state", None)
        if cached is not None:
            return cached
        state = True
        try:
            from transformers.cache_utils import DynamicCache
            layers = getattr(DynamicCache(config=self.wrapper.model.config), "layers", None)
            if layers:      # no layers pre-built = layout unknown = stateful
                state = any(type(l).__name__ != "DynamicLayer" for l in layers)
        except Exception:                                        # noqa: BLE001
            state = True
        self._keeps_layer_state = state
        if state:
            print("[DKV BatchEngine] model keeps layer state outside DKV (hybrid): "
                  "every turn is prefilled in full.", flush=True)
        return state

    def cancel(self, session_id: str, free_kv: bool = True):
        """Mark requests for this session_id as cancelled and free their KV cache immediately."""
        cancelled_count = 0
        # Cancel active requests
        for req in self.active_requests:
            if req.session_id == session_id:
                req.cancelled = True
                cancelled_count += 1

        # Cancel queued requests
        try:
            for req in list(self.incoming_queue._queue):
                if req.session_id == session_id:
                    req.cancelled = True
                    cancelled_count += 1
        except Exception as e:
            print(f"[DKV] Warning: failed to scan incoming queue for cancellation: {e}")

        if cancelled_count > 0:
            print(f"[DKV] Cancelled {cancelled_count} request(s) for session: {session_id}")
            if free_kv:
                self._free_session_kv(session_id)

    async def _batch_loop(self):
        while self.is_running:
            # 1. Drain incoming queue into active requests
            while not self.incoming_queue.empty() and len(self.active_requests) < self.max_batch_size:
                req = await self.incoming_queue.get()
                self.active_requests.append(req)

            if not self.active_requests:
                # Sleep briefly while idle — longer sleep here since we have no work
                try:
                    req = await asyncio.wait_for(self.incoming_queue.get(), timeout=0.05)
                    self.active_requests.append(req)
                except asyncio.TimeoutError:
                    # Check if the model has been idle too long and should be unloaded to free VRAM
                    if self.wrapper.model is not None:
                        idle_time = time.time() - self.last_active_time
                        if idle_time > self.idle_timeout_seconds:
                            print(f"\n[DKV] Server has been idle for {idle_time:.1f} seconds. "
                                  f"Unloading model weights from VRAM to free resources...")
                            if hasattr(self.wrapper, "close"):
                                self.wrapper.close()
                            if self.draft_wrapper is not None and hasattr(self.draft_wrapper, "close"):
                                self.draft_wrapper.close()
                    continue

            # 2. Filter out cancelled requests, freeing their KV cache.
            # Finished requests are NOT cleared; their KV cache is kept resident
            # and managed cleanly by ProductionSessionManager!
            for req in self.active_requests:
                if req.cancelled:
                    self._free_session_kv(req.session_id)
            self.active_requests = [r for r in self.active_requests if not r.cancelled and not r.is_finished]

            if not self.active_requests:
                continue

            # Update activity timestamp during processing
            self.last_active_time = time.time()

            try:
                await self._step()
            except RuntimeError as e:
                error_msg = str(e)
                print(f"Error in batch step: {error_msg}")
                
                # Provide helpful guidance for MPS out of memory errors
                if "MPS backend out of memory" in error_msg:
                    print("\n" + "="*80)
                    print("[DKV] MPS OUT OF MEMORY ERROR")
                    print("="*80)
                    print("Your Apple Silicon GPU has exceeded its 4GB memory limit.")
                    print("\nQuick fixes:")
                    print("  1. Restart with --preset low (enables aggressive memory reduction)")
                    print("  2. Use --serving-mode lightweight (reduces pool allocation)")
                    print("  3. Reduce --rank to 16 or 8 (smaller compression footprint)")
                    print("  4. Add --load-in-4bit (reduces model weights by 70%)")
                    print("\nRecommended command:")
                    print("  python serving/openai_compatible_api_gateway.py \\")
                    print("    --model Qwen/Qwen2.5-0.5B-Instruct \\")
                    print("    --preset low \\")
                    print("    --serving-mode lightweight \\")
                    print("    --rank 16")
                    print("="*80 + "\n")
                
                import traceback
                traceback.print_exc()
                for req in self.active_requests:
                    req.chunks_queue.put_nowait({"error": error_msg, "is_final": True})
                    req.is_finished = True
                    self._free_session_kv(req.session_id)
                self.active_requests.clear()
            except Exception as e:
                print(f"Error in batch step: {e}")
                import traceback
                traceback.print_exc()
                for req in self.active_requests:
                    req.chunks_queue.put_nowait({"error": str(e), "is_final": True})
                    req.is_finished = True
                    self._free_session_kv(req.session_id)
                self.active_requests.clear()

            # Minimal yield to event loop — use 0 so we yield without an artificial delay
            await asyncio.sleep(0)

    def _free_session_kv(self, session_id: str, is_draft: bool = False):
        """Release the KV manager blocks for a completed session to free VRAM."""
        try:
            if session_id in self.session_token_ids:
                del self.session_token_ids[session_id]
            wrapper = self.draft_wrapper if is_draft else self.wrapper
            if hasattr(wrapper, 'clear_session'):
                wrapper.clear_session(session_id)
            elif hasattr(wrapper, 'manager') and hasattr(wrapper.manager, 'clear_session'):
                wrapper.manager.clear_session(session_id)
        except Exception as e:
            print(f"[DKV] WARNING: could not free KV for session {session_id}: {e}")

    def update_session_token_prefix(self, session_id: str, full_prompt: str) -> None:
        """
        Called by the gateway after each response completes.

        Stores the token IDs as the prefix reference for the NEXT turn's prefix
        match in submit().

        The primary source of truth is _emit_token(), which sets
        session_token_ids[session_id] = req.prompt_ids + req.generated_ids
        immediately when the EOS token is generated. Those are the exact decode-time
        token IDs that match the KV block contents with 100% accuracy.

        This function provides a fallback retokenization for sessions that did not
        go through _emit_token (e.g. prefill-only or speculative decoder paths), and
        also updates kv_manager._session_token_ids for SRL index consistency.
        """
        try:
            # ── Primary: trust _emit_token's direct token ID store ──
            existing = self.session_token_ids.get(session_id)
            if existing:
                # _emit_token already stored exact prefix_ids — keep it.
                # Also update kv_manager._session_token_ids for SRL consistency.
                kv_mgr = getattr(self.wrapper, "manager", None)
                if kv_mgr is not None:
                    import torch as _torch
                    _sid_dict = getattr(kv_mgr, "_session_token_ids", None)
                    if _sid_dict is not None:
                        _sid_dict[session_id] = _torch.tensor(existing, dtype=_torch.long)
                print(f"[DKV BatchEngine] Prefix registry confirmed for session {session_id}: "
                      f"{len(existing)} tokens (from exact decode-time token IDs).")
                return

            # ── Fallback: retokenize (e.g. for sessions without decode phase) ──
            encoded = self.tokenizer(full_prompt, return_tensors="pt", add_special_tokens=False)
            token_ids = encoded.input_ids[0].tolist()
            self.session_token_ids[session_id] = token_ids

            kv_mgr = getattr(self.wrapper, "manager", None)
            if kv_mgr is not None:
                import torch as _torch
                _sid_dict = getattr(kv_mgr, "_session_token_ids", None)
                if _sid_dict is not None:
                    _sid_dict[session_id] = _torch.tensor(token_ids, dtype=_torch.long)

            print(f"[DKV BatchEngine] Updated prefix registry for session {session_id}: "
                  f"{len(token_ids)} tokens (fallback retokenization — no exact decode IDs found).")
        except Exception as e:
            print(f"[DKV BatchEngine] WARNING: failed to update prefix registry for {session_id}: {e}")


    async def _step(self):
        step_start = time.time()

        # Partition into PREFILL and DECODE
        prefill_reqs = [r for r in self.active_requests if not r.is_prefilled]
        decode_reqs  = [r for r in self.active_requests if r.is_prefilled]

        if os.environ.get("DKV_TELEMETRY", "0") == "1":
            if prefill_reqs:
                req0 = prefill_reqs[0]
                offset = getattr(req0, "prefill_offset", 0)
                cached = getattr(req0, "cached_len", 0)
                print(f"[DKV Step] PREFILL session={req0.session_id[:8]}... "
                      f"cached_len={cached} offset={offset}/{len(req0.prompt_ids)} "
                      f"({'Turn2+' if cached > 0 else 'Turn1'})")
        # ─────────────────────────────────────────────────────────────────
        # 1. CHUNKED PREFILL — process exactly one chunk of the first prefill request
        # ─────────────────────────────────────────────────────────────────
        if prefill_reqs:
            req = prefill_reqs[0]
            t0_pref = time.perf_counter()
            
            cached_len = getattr(req, "cached_len", 0)
            if not hasattr(req, "prefill_offset") or req.prefill_offset == 0:
                req.prefill_offset = cached_len
                # Fresh prefill from scratch — clear stale KV
                if cached_len == 0:
                    self._free_session_kv(req.session_id)
                    if self.draft_wrapper is not None:
                        self._free_session_kv(req.session_id + "_draft", is_draft=True)
            
            # Ensure session is registered and metadata initialized at the start of prefill
            if req.prefill_offset == cached_len:
                max_expected = len(req.prompt_ids) + req.max_tokens + 512
                try:
                    if hasattr(self.wrapper.manager, "init_session"):
                        self.wrapper.manager.init_session(req.session_id, prefill_len=len(req.prompt_ids), max_tokens_hint=max_expected)
                    if self.draft_wrapper is not None:
                        self.draft_wrapper.manager.init_session(req.session_id + "_draft", prefill_len=len(req.prompt_ids), max_tokens_hint=max_expected)
                except RuntimeError as _oom_err:
                    _msg = str(_oom_err)
                    if "out of memory" in _msg.lower() or "mps" in _msg.lower():
                        oom_hint = (
                            f"MPS out of memory while allocating KV cache for "
                            f"{len(req.prompt_ids):,} tokens. "
                            f"Try a shorter input, or set DKV_MAX_INPUT_TOKENS to a lower value "
                            f"(currently {os.environ.get('DKV_MAX_INPUT_TOKENS', '32768')}). "
                            f"You can also free memory with --preset low or --serving-mode lightweight."
                        )
                        req.chunks_queue.put_nowait({"error": oom_hint, "is_final": True})
                        req.is_finished = True
                        self._free_session_kv(req.session_id)
                        self.active_requests = [r for r in self.active_requests if r is not req]
                        return
                    raise

            # Inject session ID so the attention patch stores KV under the right key
            self.wrapper.model._dkv_session_ids = [req.session_id]

            # Chunk size strategy:
            # • First turn (cached_len == 0): process the ENTIRE prompt in one forward pass.
            #   Cross-chunk LSE combination has a causal-masking inconsistency — lse_local is
            #   computed over unmasked scores while out_local uses causal-masked SDPA. For any
            #   multi-chunk first-turn prefill this produces garbage output. One big chunk has
            #   perfect standard causal attention with no LSE combination needed.
            #   Cap at 16384 to avoid OOM on extremely long inputs.
            # • Subsequent turns (cached_len > 0): only the NEW delta tokens are prefilled
            #   (always << 2048), so chunking is never triggered anyway.
            remaining = len(req.prompt_ids) - req.prefill_offset
            if cached_len == 0:
                # First turn: process the prompt in chunks.
                # Cap at 2048 on MPS to prevent prefill memory spikes, otherwise 16384.
                is_mps = (self.wrapper.device == "mps" or 
                          (isinstance(self.wrapper.device, torch.device) and self.wrapper.device.type == "mps"))
                
                # Check if DKV is bypassed for this session (length < engage threshold)
                from runtime.dkv_attention import _get_engage_threshold
                is_bypassed = len(req.prompt_ids) < _get_engage_threshold()
                
                if is_bypassed:
                    max_chunk = 16384
                else:
                    env_chunk = os.environ.get("DKV_PREFILL_CHUNK_SIZE")
                    if env_chunk is not None:
                        max_chunk = int(env_chunk)
                    else:
                        cfg = getattr(self.wrapper.manager, "config", None)
                        if cfg is not None:
                            max_chunk = cfg.prefill_chunk_size
                        elif is_mps:
                            max_chunk = 512
                        else:
                            max_chunk = 2048

                # ── Metal GPU timeout guard ──────────────────────────────────────────
                # Apple's Metal driver has a hard ~60s per-command-buffer watchdog.
                # When it fires it throws a C++ std::runtime_error that bypasses ALL
                # Python try/except and kills the process with:
                #   libc++abi: terminating due to uncaught exception … GPU Timeout Error
                #
                # For large MPS inputs, auto-reduce max_chunk so each individual
                # forward pass completes well within 1–2s, regardless of prompt length.
                # The user can override with DKV_PREFILL_CHUNK_SIZE if they know
                # their hardware can handle larger chunks without triggering the watchdog.
                # ────────────────────────────────────────────────────────────────────
                if is_mps and not os.environ.get("DKV_PREFILL_CHUNK_SIZE"):
                    # With chunk-level flushes (mx.eval() and SVD flushes) active,
                    # we keep the command buffers small and prevent timeouts naturally.
                    # We can use a standard chunk size of 512. Going smaller (e.g. 128)
                    # causes a massive quadratic overhead in SVD history-reconstruction
                    # inside the attention loops, slowing down prefill by 15x.
                    max_chunk = min(max_chunk, 512)
                    if req.prefill_offset == 0 and len(req.prompt_ids) > 4000:
                        print(
                            f"[DKV] Auto-configured prefill chunk size to 512 tokens to balance "
                            f"Metal GPU dispatch rate and attention reconstruction overhead.",
                            file=sys.stderr
                        )

                # Align CUDA chunks to complete streaming blocks.  This keeps
                # only the final prompt tail partial, matching the MLX manager
                # and avoiding one partial rSVD group on every chunk.
                _is_cuda = (self.wrapper.device == "cuda" or
                            (isinstance(self.wrapper.device, torch.device) and self.wrapper.device.type == "cuda"))
                if _is_cuda and hasattr(self.wrapper.manager, "get_session_micro_block_size"):
                    _mbs = self.wrapper.manager.get_session_micro_block_size(req.session_id)
                    _block_capacity = max(2, int(_mbs) + 1)
                    max_chunk = ((max_chunk + _block_capacity - 1) // _block_capacity) * _block_capacity

                chunk_size = min(remaining, max_chunk)
            else:
                cfg = getattr(self.wrapper.manager, "config", None)
                if cfg is not None:
                    chunk_size = min(remaining, cfg.prefill_chunk_size)
                elif self.wrapper.device == "mps" or (isinstance(self.wrapper.device, torch.device) and self.wrapper.device.type == "mps"):
                    chunk_size = min(remaining, 512)
                else:
                    chunk_size = 2048
                _is_cuda = (self.wrapper.device == "cuda" or
                            (isinstance(self.wrapper.device, torch.device) and self.wrapper.device.type == "cuda"))
                if _is_cuda and hasattr(self.wrapper.manager, "get_session_micro_block_size"):
                    _mbs = self.wrapper.manager.get_session_micro_block_size(req.session_id)
                    _block_capacity = max(2, int(_mbs) + 1)
                    chunk_size = min(remaining, ((chunk_size + _block_capacity - 1) // _block_capacity) * _block_capacity)
            offset = req.prefill_offset
            chunk_ids = req.prompt_ids[offset : offset + chunk_size]
            actual_len = len(chunk_ids)
            is_last_chunk = (offset + actual_len >= len(req.prompt_ids))
            # Track chunk index for periodic MPS flush (prevents Metal cmd buffer accumulation)
            _prefill_chunk_idx = offset // chunk_size if chunk_size > 0 else 0


            # Lazy pre-allocation of reusable input + position buffers (one allocation for entire prefill)
            _use_pinned = (self.wrapper.device == "cuda" or
                           (isinstance(self.wrapper.device, torch.device) and self.wrapper.device.type == "cuda"))
            if self._prefill_input_buf is None or self._prefill_input_buf.shape[1] < chunk_size:
                if _use_pinned:
                    self._prefill_input_buf = torch.zeros((1, chunk_size), dtype=torch.long).pin_memory()
                else:
                    self._prefill_input_buf = torch.zeros((1, chunk_size), dtype=torch.long)
            if not hasattr(self, '_prefill_pos_buf') or self._prefill_pos_buf is None or self._prefill_pos_buf.shape[1] < chunk_size:
                self._prefill_pos_buf = torch.zeros((1, chunk_size), dtype=torch.long)

            # In-place fill of reusable buffers — zero new Python objects per chunk
            self._prefill_input_buf[0, :actual_len] = torch.as_tensor(chunk_ids, dtype=torch.long)
            input_ids = self._prefill_input_buf[:, :actual_len].to(self.wrapper.device, non_blocking=True)

            # Re-use position buffer in-place instead of torch.arange() per chunk
            self._prefill_pos_buf[0, :actual_len] = torch.arange(offset, offset + actual_len, dtype=torch.long)
            position_ids = self._prefill_pos_buf[:, :actual_len].to(self.wrapper.device, non_blocking=True)

            # Fix 3: Only flush completed CPU compressions on the LAST chunk.
            # Previously this was called every chunk, blocking each chunk against the
            # background SVD thread and adding latency proportional to N_chunks.
            # On intermediate chunks the compressed blocks are not needed yet (the
            # incremental prefill path also reads uncompressed dense blocks fine).
            if is_last_chunk and hasattr(self.wrapper.manager, "finalize_compressed_blocks"):
                self.wrapper.manager.finalize_compressed_blocks()

            # ── SRL: register token IDs for this chunk before forward pass ────
            if hasattr(self.wrapper.manager, "register_prefill_tokens"):
                # Re-use the already-filled _prefill_input_buf slice (CPU) — no extra allocation
                chunk_tensor_cpu = self._prefill_input_buf[0, :actual_len]
                self.wrapper.manager.register_prefill_tokens(
                    req.session_id, chunk_tensor_cpu
                )
                if self.draft_wrapper is not None:
                    self.draft_wrapper.manager.register_prefill_tokens(
                        req.session_id + "_draft", chunk_tensor_cpu
                    )

            prefill_stream = self.cuda_stream_manager.get_prefill_stream()
            if prefill_stream is not None:
                with torch.cuda.stream(prefill_stream):
                    if self.draft_wrapper is not None:
                        draft_session_id = req.session_id + "_draft"
                        draft_input_ids = input_ids.to(self.draft_wrapper.device)
                        draft_position_ids = position_ids.to(self.draft_wrapper.device)
                        self.draft_wrapper.model._dkv_session_ids = [draft_session_id]
                        with torch.no_grad():
                            self.draft_wrapper.model(
                                input_ids=draft_input_ids,
                                position_ids=draft_position_ids,
                                use_cache=True
                            )
                        if hasattr(self.draft_wrapper.manager, "compress_prefill_kv"):
                            self.draft_wrapper.manager.compress_prefill_kv(draft_session_id)
                    with torch.no_grad():
                        out = self.wrapper.model(
                            input_ids=input_ids,
                            position_ids=position_ids,
                            use_cache=True
                        )
            else:
                if self.draft_wrapper is not None:
                    draft_session_id = req.session_id + "_draft"
                    draft_input_ids = input_ids.to(self.draft_wrapper.device)
                    draft_position_ids = position_ids.to(self.draft_wrapper.device)
                    self.draft_wrapper.model._dkv_session_ids = [draft_session_id]
                    with torch.no_grad():
                        self.draft_wrapper.model(
                            input_ids=draft_input_ids,
                            position_ids=draft_position_ids,
                            use_cache=True
                        )
                    if hasattr(self.draft_wrapper.manager, "compress_prefill_kv"):
                        self.draft_wrapper.manager.compress_prefill_kv(draft_session_id)
                    if torch.backends.mps.is_available():
                        torch.mps.synchronize()
                        torch.mps.empty_cache()

                with torch.no_grad():
                    out = self.wrapper.model(
                        input_ids=input_ids,
                        position_ids=position_ids,
                        past_key_values=req.past_kv,
                        use_cache=True
                    )
                    req.past_kv = getattr(out, "past_key_values", None)

            # ORDER THE DEFAULT STREAM BEHIND THE PREFILL STREAM.
            #
            # The SAME race the decode path had. The prefill forward is enqueued
            # inside `with torch.cuda.stream(prefill_stream)` and everything
            # afterwards -- out.logits for the first token, the KV the session
            # keeps -- is touched on the default stream, which has no dependency
            # on it. Nothing synchronised the two.
            #
            # The decode fix alone left this behind, and the suite showed it: with
            # decode ordered, the prefill logits were finite but still wrong,
            # max=3.408203 sum=-259.834 against a standalone max=17.093750
            # sum=-303740.188. A thousand-fold magnitude difference is a
            # different computation, which is what reading half-written memory
            # looks like once it is no longer producing outright NaN.
            if torch.cuda.is_available():
                _ps_sync = self.cuda_stream_manager.get_prefill_stream()
                if _ps_sync is not None:
                    torch.cuda.current_stream().wait_stream(_ps_sync)

            req.prefill_offset += actual_len

            if torch.backends.mps.is_available():
                torch.mps.synchronize()
                # Flush Metal command buffers every chunk to prevent accumulation.
                # IMPORTANT: We must also call mx.eval() here. PyTorch MPS and MLX
                # share the same Metal command queue on Apple Silicon. Without an
                # explicit mx.eval() after each chunk, MLX lazy ops from DKV's
                # attention hooks (KV capture, routing, compression) keep piling up
                # in an un-evaluated graph. When torch.mps.synchronize() finally
                # forces a Metal flush, ALL accumulated MLX ops execute in one
                # command buffer submission, which takes 60s+ and triggers Apple's
                # Metal GPU watchdog — killing the process with:
                #   libc++abi: terminating … GPU Timeout Error
                # Flushing both runtimes together after every chunk keeps each
                # individual Metal dispatch well under 1s regardless of prompt length.
                is_mlx = getattr(self.wrapper, "is_mlx", False)
                _mx = sys.modules.get("mlx.core")
                if _mx is not None:
                    try:
                        # CRITICAL: Since MLX is lazy, if we don't evaluate the model's outputs
                        # (out/out.logits), the entire sequence of 226 chunk forward passes builds
                        # up in a single monster graph. When we finally try to evaluate the first
                        # decode token's logits, the engine gets stuck compiling a 6,300+ layer graph.
                        # Evaluating out.logits forces immediate GPU computation of each chunk.
                        if is_mlx and out is not None:
                            if hasattr(out, "logits"):
                                _mx.eval(out.logits)
                            else:
                                _mx.eval(out)
                        else:
                            _mx.eval()   # force-evaluate other pending MLX lazy operations
                    except Exception:
                        pass
                if is_last_chunk or (_prefill_chunk_idx % 4 == 3):
                    torch.mps.empty_cache()
                    import gc as _gc; _gc.collect()  # return freed malloc arenas to the OS
                await asyncio.sleep(0)

            # position_ids was filled from a reusable buffer; only need to drop the device view
            del input_ids, position_ids

            # ── Per-chunk KV compression flush ──────────────────────────────────────
            # MLX can safely publish compressed blocks here because its compiled
            # prefill attention keeps the raw dense tail as explicit array state.
            # The CUDA attention hook reads the same StreamingKVBlock objects as
            # history; publishing SVD blocks before the final prefill chunk would
            # feed reconstructed KV back into causal attention and change logits.
            # Keep CUDA exact and let the final-boundary call below submit SVD.
            _is_mlx_wrapper = bool(getattr(self.wrapper, "is_mlx", False))
            if _is_mlx_wrapper:
                if hasattr(self.wrapper.manager, "compress_deferred_prefill_blocks"):
                    self.wrapper.manager.compress_deferred_prefill_blocks(req.session_id)
            elif hasattr(self.wrapper.manager, "compress_prefill_kv"):
                # Compatibility hook; the CUDA implementation only performs
                # bookkeeping and does not publish compression during prefill.
                self.wrapper.manager.compress_prefill_kv(req.session_id)

            if req.prefill_offset >= len(req.prompt_ids):
                req.is_prefilled = True
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                
                # Fix 3: Trigger compression of all deferred prefill blocks now that prefill is complete.
                # This applies to ALL turns (Turn 1 AND Turn 2+), ensuring newly ingested blocks
                # from continuation turns get compressed promptly rather than accumulating as dense
                # blocks that grow the O(n) attention window with each turn.
                if hasattr(self.wrapper.manager, "compress_deferred_prefill_blocks"):
                    self.wrapper.manager.compress_deferred_prefill_blocks(req.session_id)
                if self.draft_wrapper is not None and hasattr(self.draft_wrapper.manager, "compress_deferred_prefill_blocks"):
                    self.draft_wrapper.manager.compress_deferred_prefill_blocks(req.session_id + "_draft")
                    
                logits = out.logits[:, -1, :]  # last token logits — first generated token
                _eng_logit_trace("prefill", req, logits)
                next_id = self._sample(logits, req)
                req.generated_ids.append(next_id)
                self._emit_token(req, next_id, step_start)

                # Step 2: Release allocator-held staging buffers
                self._post_prefill_cleanup()
                self._log_vram(f"post-prefill session={req.session_id}")

                if os.environ.get("DKV_TELEMETRY", "0") == "1":
                    dur_pref = (time.perf_counter() - t0_pref) * 1000
                    print(f"[DKV Telemetry] Prefill session={req.session_id} tokens={len(req.prompt_ids)} duration={dur_pref:.2f}ms", file=sys.stderr)
                    if hasattr(self.wrapper.manager, "log_block_states"):
                        self.wrapper.manager.log_block_states(req.session_id)

                # Fix 4: Fire-and-forget compression + SRL index build.
                # The first token is already streamed above via _emit_token.
                # Compression and SRL index are built in background so they
                # don't block the decode loop.
                #
                # CRITICAL: finalize_srl_index is CPU-heavy sync code. Running it
                # directly inside an asyncio coroutine freezes the event loop and
                # prevents queue.get() from ever unblocking (causing 120s timeouts).
                # We use loop.run_in_executor (ThreadPoolExecutor) to offload it.
                _sid = req.session_id
                _mgr = self.wrapper.manager
                _draft_mgr = self.draft_wrapper.manager if self.draft_wrapper is not None else None
                _cached_len = getattr(req, "cached_len", 0)
                _loop = asyncio.get_event_loop()
                _is_first_turn = (_cached_len == 0)

                async def _build_srl_index_async():
                    _t_srl_start = time.perf_counter()

                    # ── Fix 2: Adaptive Turn 2+ SRL rebuild threshold ──────────
                    # When cached_len > 0, this is a continuation turn. The new delta
                    # tokens generate new ACCUMULATING blocks per layer. We skip the
                    # expensive compression barrier+rebuild by default, but we DO rebuild
                    # when the block count has grown by >20% since the last build —
                    # otherwise the SRL router permanently routes to stale Turn-1 blocks
                    # and quality degrades badly in long sessions (observed in telemetry:
                    # session grew from 6→12 blocks but router kept returning Turn-1 slots).
                    if not _is_first_turn:
                        srl_state_existing = _mgr.get_srl_state(_sid)
                        if srl_state_existing is not None:
                            n_current = srl_state_existing.n_active_blocks()
                            # n_blocks_at_build is set whenever we finish building the index
                            n_at_build = getattr(srl_state_existing, "n_blocks_at_build", n_current)
                            growth_ratio = (n_current - n_at_build) / max(1, n_at_build)
                            if growth_ratio < 0.20:
                                # < 20% growth — fast path, skip rebuild
                                print(f"[DKV BatchEngine] Turn 2+: SRL index already valid for session {_sid} "
                                      f"({n_current} blocks, built at {n_at_build}, growth={growth_ratio:.0%}). "
                                      f"Skipping compression barrier and SRL rebuild. "
                                      f"(saved ~{n_current * 28 // 1000:.1f}k SVD ops)", file=sys.stderr)
                                return  # ← decode starts immediately, no wait
                            else:
                                # ≥ 20% growth — rebuild needed for accurate routing
                                print(f"[DKV BatchEngine] Turn 2+: SRL index stale for session {_sid} "
                                      f"({n_current} blocks vs {n_at_build} at build, growth={growth_ratio:.0%}). "
                                      f"Triggering incremental SRL rebuild.", file=sys.stderr)

                    # ── First turn: wait for compression then build SRL ──────────────
                    print(f"[DKV BatchEngine] First-turn SRL build: waiting for compression barrier...", file=sys.stderr)
                    _t_barrier_start = time.perf_counter()
                    # 1. Wait for SVD compression to finish (async — yields to event loop)
                    await self._wait_for_compression(_sid)
                    if _draft_mgr is not None:
                        await self._wait_for_compression(_sid + "_draft")
                    _t_barrier_end = time.perf_counter()
                    print(f"[DKV BatchEngine] Compression barrier done in {(_t_barrier_end - _t_barrier_start)*1000:.1f}ms", file=sys.stderr)

                    # 2. Build SRL index in a thread so the event loop stays live
                    def _do_finalize():
                        if hasattr(_mgr, "finalize_srl_index"):
                            _mgr.finalize_srl_index(_sid, cached_len=_cached_len)
                        if _draft_mgr is not None and hasattr(_draft_mgr, "finalize_srl_index"):
                            _draft_mgr.finalize_srl_index(_sid + "_draft", cached_len=_cached_len)
                    try:
                        _t_finalize_start = time.perf_counter()
                        is_mps = False
                        if hasattr(_mgr, "device"):
                            is_mps = (_mgr.device == "mps" or (isinstance(_mgr.device, torch.device) and _mgr.device.type == "mps") or "mps" in str(_mgr.device))
                        if is_mps:
                            _do_finalize()
                        else:
                            await _loop.run_in_executor(None, _do_finalize)
                        _t_finalize_end = time.perf_counter()
                        print(f"[DKV BatchEngine] SRL index built in {(_t_finalize_end - _t_finalize_start)*1000:.1f}ms "
                              f"| total={(_t_finalize_end - _t_srl_start)*1000:.1f}ms", file=sys.stderr)

                        # ── Pre-warm SRL routing for the first decode step ──
                        srl_state = _mgr.get_srl_state(_sid)
                        if srl_state is not None:
                            # Stamp the block count at build time so the Turn 2+ growth
                            # threshold check (Fix 2) knows when a rebuild is warranted.
                            srl_state.n_blocks_at_build = srl_state.n_active_blocks()
                        if srl_state is not None and getattr(srl_state, "last_prefill_q", None) is not None:
                            pool = getattr(_mgr, "native_pool", None)
                            if pool is not None:
                                from native_core.srl.query_router import route_query_fixed_k
                                import math
                                q_for_routing = srl_state.last_prefill_q
                                head_dim = q_for_routing.shape[-1]
                                _scale = 1.0 / math.sqrt(head_dim)
                                selected_slots = route_query_fixed_k(
                                    Q         = q_for_routing,
                                    srl_state = srl_state,
                                    pool      = pool,
                                    scale     = _scale,
                                    layer_idx = 0,
                                )
                                srl_state.current_step_slots = selected_slots
                                srl_state.current_step_count = 0
                                if os.environ.get("DKV_SRL_VERBOSE", "0") == "1" or os.environ.get("DKV_TELEMETRY", "0") == "1":
                                    print(f"[SRL Pre-warm] Pre-warmed routing for session {_sid}: "
                                          f"selected {selected_slots.numel()}/{srl_state.n_active_blocks()} blocks", file=sys.stderr)

                    except Exception as _e:
                        print(f"[DKV BatchEngine] WARNING: SRL index build/pre-warm failed: {_e}", file=sys.stderr)
                        import traceback
                        traceback.print_exc()
                        pass  # SRL index failure is non-fatal; decode continues without routing

                asyncio.ensure_future(_build_srl_index_async())

        # ─────────────────────────────────────────────────────────────────
        # 2. BATCHED DECODE (B >= 1)
        # CUDA: uses CUDAGraphDecodeRunner for ~2µs graph replay overhead.
        # MPS:  runs eager — fused_decode_attention_mps fires automatically
        #       inside the DKV attention patch (triton_sparse_attn.py).
        # ─────────────────────────────────────────────────────────────────
        if decode_reqs:
            # Finalize any completed async compressions before decode
            if hasattr(self.wrapper.manager, "finalize_compressed_blocks"):
                self.wrapper.manager.finalize_compressed_blocks()

            if self.draft_wrapper is not None and len(decode_reqs) == 1:
                # ── Speculative Decoding Fast Path (Single request) ─────────────
                req = decode_reqs[0]
                t0_dec = time.perf_counter()
                new_tokens = self.speculative_decoder.run_step(
                    req, step_start, self._sample, self._emit_token
                )
                self.session_token_ids[req.session_id] = req.prompt_ids + req.generated_ids
                
                if os.environ.get("DKV_TELEMETRY", "0") == "1":
                    dur_dec = (time.perf_counter() - t0_dec) * 1000
                    print(f"[DKV Telemetry] Speculative Decode Step candidates={self.speculative_decoder.num_candidates} "
                          f"accepted={len(new_tokens) - 1} dur={dur_dec:.2f}ms")
                
                # Check for periodic memory sweeps
                self.decode_steps_since_gc += 1
                if self.decode_steps_since_gc >= 100:
                    self.decode_steps_since_gc = 0
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    else:
                        _mps = getattr(torch, "mps", None)
                        if _mps is not None:
                            _empty = getattr(_mps, "empty_cache", None)
                            if _empty is not None:
                                _empty()
                return

            t0_dec = time.perf_counter()
            input_ids_list = []
            position_ids_list = []
            session_ids = []

            for req in decode_reqs:
                cur_pos = req.total_seq_len - 1
                input_ids_list.append([req.generated_ids[-1]])
                position_ids_list.append([cur_pos])
                session_ids.append(req.session_id)

            actual_batch_size = len(decode_reqs)

            # Power-of-2 bucket for shape stability (required for CUDA graph replay)
            bucket_size = 1
            while bucket_size < actual_batch_size:
                bucket_size *= 2

            # Pad to bucket with dummy rows if needed
            if actual_batch_size < bucket_size:
                dummy_req = decode_reqs[-1]
                for _ in range(bucket_size - actual_batch_size):
                    input_ids_list.append([dummy_req.generated_ids[-1]])
                    position_ids_list.append([dummy_req.total_seq_len - 1])
                    session_ids.append("dummy_session")

            input_ids  = torch.tensor(input_ids_list,  dtype=torch.long, device=self.wrapper.device)
            position_ids = torch.tensor(position_ids_list, dtype=torch.long, device=self.wrapper.device)

            # Inject session IDs into the model so the attention patch routes correctly
            self.wrapper.model._dkv_session_ids = session_ids

            is_cuda = (self.wrapper.device == "cuda" or
                       (isinstance(self.wrapper.device, torch.device) and
                        self.wrapper.device.type == "cuda"))

            with torch.no_grad():
                # ── CUDA path: try CUDA graph runner first ──────────────────
                _ran_graph = False
                if is_cuda:
                    decode_stream = self.cuda_stream_manager.get_decode_stream()
                    if decode_stream is not None:
                        with torch.cuda.stream(decode_stream):
                            runner = getattr(self.wrapper, "_cuda_graph_runner", None)
                            # THE GRAPH DOES NOT CARRY OUR CACHE, so it must not
                            # run on the path that owns one.
                            #
                            # capture() is handed only (model, input_ids,
                            # position_ids) -- no past_key_values -- so a replay
                            # reproduces a forward that had NO history, while the
                            # eager branch below threads req.past_kv. Whether a
                            # graph happened to be captured yet therefore decided
                            # whether this request had history at all, and that
                            # varies with warmup and timing. It is why
                            # test_formatting stayed intermittent (3 of 4 green)
                            # even at temperature 0.0, where greedy decode should
                            # be perfectly reproducible -- the nondeterminism was
                            # never the model's.
                            _own_cache = (len(decode_reqs) == 1)
                            if (runner is not None and runner.is_captured()
                                    and not _own_cache):
                                try:
                                    out = runner.run(input_ids, position_ids)
                                    _ran_graph = True
                                except Exception as _ge:
                                    runner.invalidate()
                            if not _ran_graph:
                                # SINGLE-REQUEST DECODE OWNS ITS CACHE.
                                #
                                # Only when the bucket holds one real request:
                                # with several, each row is at a different
                                # sequence length and one shared past_key_values
                                # cannot describe them -- that needs a batched
                                # cache with per-row lengths, which is a redesign
                                # this component does not justify. Batched decode
                                # therefore keeps relying on DKV exactly as
                                # before, which is correct wherever DKV engages.
                                #
                                # The single-request case is the one that was
                                # broken (a short prompt decoding with no history
                                # at all) and it is also the only one where the
                                # cache is unambiguous, so it is the whole fix.
                                _solo = (actual_batch_size == 1
                                         and bucket_size == 1)
                                _req0 = decode_reqs[0] if _solo else None
                                out = self.wrapper.model(
                                    input_ids=input_ids,
                                    position_ids=position_ids,
                                    past_key_values=(_req0.past_kv if _solo else None),
                                    use_cache=True,
                                )
                                if _solo:
                                    _req0.past_kv = getattr(
                                        out, "past_key_values", None)
                                if (runner is not None and not runner.is_captured()
                                        and not _own_cache):
                                    try:
                                        runner.capture(self.wrapper.model, input_ids, position_ids)
                                    except Exception:
                                        pass
                    else:
                        runner = getattr(self.wrapper, "_cuda_graph_runner", None)
                        if runner is not None and runner.is_captured():
                            try:
                                out = runner.run(input_ids, position_ids)
                                _ran_graph = True
                            except Exception as _ge:
                                runner.invalidate()
                        if not _ran_graph:
                            out = self.wrapper.model(
                                input_ids=input_ids,
                                position_ids=position_ids,
                                use_cache=True,
                            )
                            if runner is not None and not runner.is_captured():
                                try:
                                    runner.capture(self.wrapper.model, input_ids, position_ids)
                                except Exception:
                                    pass
                else:
                    # ── MPS / CPU path: run normally ────────────────────────
                    # fused_decode_attention_mps() fires automatically inside
                    # dkv_attention.py when the session has compressed blocks
                    # and device == mps. Wrap in capture_to_graph to cache execution graph.
                    is_mps = (self.wrapper.device == "mps" or
                              (isinstance(self.wrapper.device, torch.device) and
                               self.wrapper.device.type == "mps"))
                    is_mlx = getattr(self.wrapper, "is_mlx", False)
                    if is_mps and not is_mlx and hasattr(torch, "mps") and hasattr(torch.mps, "capture_to_graph"):
                        with torch.mps.capture_to_graph():
                            out = self.wrapper.model(
                                input_ids=input_ids,
                                position_ids=position_ids,
                                use_cache=True,
                            )
                    else:
                        out = self.wrapper.model(
                            input_ids=input_ids,
                            position_ids=position_ids,
                            use_cache=True,
                        )

            # ORDER THE DEFAULT STREAM BEHIND THE DECODE STREAM.
            #
            # The forward above is enqueued inside `with
            # torch.cuda.stream(decode_stream)`, but `out.logits` is read HERE,
            # on the default stream, which has no dependency on it. Nothing
            # synchronised the two: no synchronize(), no wait_stream(), no
            # event. So the read could observe memory the decode had not
            # finished writing -- a plain data race, and the reason the engine's
            # logits came back NaN nondeterministically.
            #
            # It explains every symptom that survived the other explanations:
            # timing-dependent (so it differs between a bare script and pytest,
            # and gets likelier as more runs before it), immune to
            # DKV_DETERMINISTIC / pool budget / decode path / the KV cache
            # because none of those touch stream ordering, and confined to this
            # engine because the wrapper's own generate() never uses a side
            # stream.
            #
            # wait_stream, not synchronize: it makes the default stream wait on
            # the decode stream's work without blocking the HOST, which is the
            # cheap primitive for exactly this dependency.
            if is_cuda:
                _ds_sync = self.cuda_stream_manager.get_decode_stream()
                if _ds_sync is not None:
                    torch.cuda.current_stream().wait_stream(_ds_sync)

            logits = out.logits[:, -1, :]  # [bucket_size, vocab_size]

            # Extract and sample outputs ONLY for actual active requests
            for idx in range(actual_batch_size):
                req = decode_reqs[idx]
                req_logits = logits[idx : idx + 1]
                _eng_logit_trace("decode", req, req_logits)
                next_id = self._sample(req_logits, req)
                req.generated_ids.append(next_id)
                self._emit_token(req, next_id, step_start)
                # Store only prompt_ids as the prefix reference if the request is not finished.
                # If the request has finished, _emit_token() has already stored the exact full
                # prefix (prompt_ids + generated_ids). Overwriting it here would cause prefix mismatch.
                if not req.is_finished:
                    self.session_token_ids[req.session_id] = req.prompt_ids

            if os.environ.get("DKV_TELEMETRY", "0") == "1":
                dur_dec = (time.perf_counter() - t0_dec) * 1000
                graph_tag = " [graph]" if _ran_graph else " [eager]"
                print(f"[DKV Telemetry] Decode Step batch={actual_batch_size} "
                      f"bucket={bucket_size} dur={dur_dec:.2f}ms{graph_tag}", file=sys.stderr)



            self.decode_steps_since_gc += 1
            # On CUDA, calling empty_cache() every 100 steps causes ~0.3-1ms latency
            # spikes as the allocator scans and consolidates.  500 steps amortizes the
            # cost while still preventing unbounded fragmentation growth.
            # On MPS the memory model differs, so we keep the tighter 100-step cadence.
            # Override with DKV_GC_INTERVAL=N for tuning without a code change.
            _default_gc_interval = 500 if torch.cuda.is_available() else 100
            _gc_interval = int(os.environ.get("DKV_GC_INTERVAL", str(_default_gc_interval)))
            if self.decode_steps_since_gc >= _gc_interval:
                self.decode_steps_since_gc = 0
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                else:
                    _mps = getattr(torch, "mps", None)
                    if _mps is not None:
                        _empty = getattr(_mps, "empty_cache", None)
                        if _empty is not None:
                            _empty()

    def _sample(self, logits: torch.Tensor, req: BatchRequest) -> int:
        srl_state = self.wrapper.manager.get_srl_state(req.session_id)
        if len(req.generated_ids) == 0:
            req.sfa_active = False
            if srl_state is not None:
                srl_state.vsl_active_candidates = []
                srl_state.vsl_consecutive_helpers = 0
                # Reset the query anchor so each new response anchors to its own
                # first decode step, not the previous response's Q-vector.
                srl_state.factual_anchor_q = None
                # Reset entity context: each new response starts with no entity
                # commitment so the model can freely choose which entity to
                # address first based on factual boost alone.
                srl_state.current_entity_id = -1
                srl_state.dual_entity_mode = False
                srl_state.dual_entity_ids = []
                # RC5: clear comparison sequencing so each response re-segments.
                srl_state.comparison_entities = []
                srl_state.comparison_active_idx = 0
                srl_state.comparison_covered = set()

        # ── Repetition-loop recovery (Fix 2) ────────────────────────────────
        # When a loop has been detected we widen the penalty window from 64 to
        # 256 tokens and boost the penalty strength to break the loop faster.
        if req.repetition_loop_detected:
            penalty_window = 256
            penalty_val = max(req.repetition_penalty, 1.3)
        else:
            penalty_window = 64
            # Prompt anti-copy guard for the first 8 generated tokens.
            if req.prompt_ids and len(req.generated_ids) < 8:
                penalty_val = max(req.repetition_penalty, 1.15)
            else:
                penalty_val = req.repetition_penalty

        # Numeric/separator exemption (see _filter_penalty_ids). Skipped during
        # loop recovery so the escalated penalty can still break digit loops.
        _protect_numeric = (not req.repetition_loop_detected and
                            os.environ.get("DKV_REP_PENALTY_PROTECT_NUMERIC", "1") == "1")
        # Table-line suspension (see _in_table_line): verbatim table rows get
        # no repetition penalty at all while the current line is table-like.
        if (_protect_numeric and req.generated_ids and
                _in_table_line(req.generated_ids, self.tokenizer)):
            penalty_val = 1.0

        gen_ids_for_penalty = req.generated_ids[-penalty_window:] if req.generated_ids else []
        if _protect_numeric and gen_ids_for_penalty:
            gen_ids_for_penalty = _filter_penalty_ids(gen_ids_for_penalty, self.tokenizer)
        if gen_ids_for_penalty:
            gen_tensor = torch.tensor(
                gen_ids_for_penalty, dtype=torch.long, device=logits.device
            )
        else:
            gen_tensor = torch.empty((0,), dtype=torch.long, device=logits.device)

        # Prompt anti-copy guard: apply a prompt-token penalty on the first 8 generated
        # tokens. This guides the tiny model to start with its own words (e.g. "This paper...")
        # instead of immediately reciting the prompt. We use the last 512 prompt tokens
        # to cover the local context, and enforce an anti-copy penalty of at least 1.15
        # even if the request's repetition penalty is unset (1.0).
        if not req.repetition_loop_detected and req.prompt_ids and len(req.generated_ids) < 8:
            prompt_ids_for_penalty = req.prompt_ids[-512:]
            if _protect_numeric:
                prompt_ids_for_penalty = _filter_penalty_ids(prompt_ids_for_penalty, self.tokenizer)
            prompt_tensor = torch.tensor(
                prompt_ids_for_penalty, dtype=torch.long, device=logits.device
            )
        else:
            prompt_tensor = torch.empty((0,), dtype=torch.long, device=logits.device)

        # Apply Factual Logit Bias
        if srl_state is not None:
            # Helper token set (needed for penalty and VSL masking below)
            from native_core.srl.factual_alignment import get_helper_token_ids
            helper_ids = get_helper_token_ids(self.tokenizer)

            # +7.0 factual token bias (raised from +3)
            if getattr(srl_state, "current_step_factual_tokens", None):
                current_entity = getattr(srl_state, "current_entity_id", -1)
                entity_ids = getattr(srl_state, "current_step_sequence_entity_ids", [])
                is_prime_list = getattr(srl_state, "current_step_sequence_is_prime", [])
                
                if current_entity != -1:
                    entity_factual_tokens = set()
                    for i, seq in enumerate(srl_state.current_step_factual_sequences):
                        seq_eid = entity_ids[i] if i < len(entity_ids) else -1
                        seq_is_prime = is_prime_list[i] if i < len(is_prime_list) else False
                        if seq_eid == -1 or seq_eid == current_entity or seq_is_prime:
                            entity_factual_tokens.update(seq)
                    for tok_id in entity_factual_tokens:
                        if tok_id < logits.shape[-1]:
                            logits[0, tok_id] += 7.0
                else:
                    for tok_id in srl_state.current_step_factual_tokens:
                        if tok_id < logits.shape[-1]:
                            logits[0, tok_id] += 7.0

            # RC8 — generation-time binding validator (upgrades DX2).
            # While locked to an entity, tokens that belong EXCLUSIVELY to other
            # entities (their property/triple spans) are penalised so the model
            # cannot emit "EP2 has codimension 3" — the relationship-inversion at
            # the heart of failures 2, 8, 12.  Unlike the old DX2 this ALSO fires
            # in comparison mode, because RC5 now locks one entity per block, and
            # it escalates to a near-hard penalty once retrieval is confident.
            #
            # DKV_RC8_LICENSE gate (default OFF) UNIFIES this with the native
            # path (main.cpp), where RC8 was dead-commented while it ran here —
            # the cross-runtime divergence found in the 2026-07-12 audit. Default
            # OFF is safe here: this block only ever fired when the (default-OFF,
            # net-negative) factual store populated current_step_factual_sequences,
            # so the standard config was already a no-op. The measured evidence
            # for keeping it opt-in lives in the native comment + the binding
            # report: RC8's targets are already handled by the capture-layer
            # fixes, and the remaining REV swaps are a base-model limit (identical
            # in dense). Set DKV_RC8_LICENSE=1 to A/B on comparison workloads.
            import os as _os
            _rc8_on = _os.environ.get("DKV_RC8_LICENSE", "0") == "1"
            current_entity_dx2 = getattr(srl_state, "current_entity_id", -1)
            if (_rc8_on and current_entity_dx2 != -1
                    and getattr(srl_state, "current_step_factual_sequences", None)):
                from native_core.srl.factual_alignment import compute_entity_token_license
                _licensed, _foreign = compute_entity_token_license(
                    srl_state.current_step_factual_sequences,
                    getattr(srl_state, "current_step_sequence_entity_ids", []),
                    getattr(srl_state, "current_step_sequence_is_prime", []),
                    current_entity_dx2,
                )
                # Confident retrieval → strong suppression (dominates the +7
                # factual / +10 transition boosts); otherwise soft and escapable.
                _pen = 12.0 if getattr(srl_state, "current_step_max_similarity", 0.0) >= 0.70 else 4.0
                for _tok in _foreign:
                    if 0 <= _tok < logits.shape[-1]:
                        logits[0, _tok] -= _pen

            # +7.0 VSL active-candidate boost
            active_candidates = getattr(srl_state, "vsl_active_candidates", [])
            if active_candidates:
                for suffix in active_candidates:
                    if suffix and suffix[0] < logits.shape[-1]:
                        logits[0, suffix[0]] += 7.0

            # -3.5 anti-hallucination penalty — only fires at sim ≥ 0.55 to avoid
            # penalising all domain vocabulary when a weak/wrong match passes the
            # lower factual-query threshold. At 0.3 almost every entry in a focused
            # document matches, so the "excluded" token set was nearly the full vocab
            # which makes the penalty useless and the factual set the only option.
            # Raising to 0.55 means we only penalise when we're genuinely confident.
            # Disabled in dual-entity mode to avoid suppressing the other entity.
            if (getattr(srl_state, "current_step_max_similarity", 0.0) >= 0.55
                    and not getattr(srl_state, "dual_entity_mode", False)
                    and getattr(srl_state, "current_step_factual_tokens", None)):
                factual_set = srl_state.current_step_factual_tokens
                _vocab = logits.shape[-1]
                _excl = [t for t in list(factual_set) + list(helper_ids) if 0 <= t < _vocab]
                if _excl:
                    _excl_t = torch.tensor(_excl, dtype=torch.long, device=logits.device)
                    _penalty_mask = torch.ones(_vocab, dtype=torch.bool, device=logits.device)
                    _penalty_mask.scatter_(0, _excl_t, False)
                    logits[0, _penalty_mask] -= 3.5

            # +10.0 transition bias — only fire when the last token is a CONTENT word
            # (not in helper_ids). Helper words (the, is, of, a, ...) appear at random
            # positions across many sequences; boosting their successors adds noise not
            # signal and drives the model into wrong sequence continuations.
            last_token = req.generated_ids[-1] if req.generated_ids else None
            if (last_token is not None
                    and last_token not in helper_ids
                    and getattr(srl_state, "current_step_factual_sequences", None)):
                transition_candidates = set()
                current_entity = getattr(srl_state, "current_entity_id", -1)
                entity_ids = getattr(srl_state, "current_step_sequence_entity_ids", [])
                for i, seq in enumerate(srl_state.current_step_factual_sequences):
                    seq_entity = entity_ids[i] if i < len(entity_ids) else -1
                    if current_entity != -1 and seq_entity != -1 and seq_entity != current_entity:
                        continue  # skip cross-entity transitions
                    for idx, tok in enumerate(seq[:-1]):
                        if tok == last_token:
                            transition_candidates.add(seq[idx + 1])
                for tok_id in transition_candidates:
                    if tok_id < logits.shape[-1]:
                        logits[0, tok_id] += 10.0

        # Apply Dynamic Temperature Scaling — threshold raised 0.3→0.55 to match
        # the tighter retrieval confidence bar.
        effective_temperature = req.temperature
        if srl_state is not None and getattr(srl_state, "current_step_max_similarity", 0.0) >= 0.55:
            max_sim = srl_state.current_step_max_similarity
            effective_temperature = req.temperature * (1.0 - max_sim * 0.95)

        # SFA threshold raised 0.3→0.55: at 0.3 almost every topical entry matches,
        # activating the VSL and forcing generation from a mixed-category token set.
        # At 0.55 only high-confidence, specific retrieval triggers the constraint.
        req.sfa_active = (
            srl_state is not None
            and getattr(srl_state, "current_step_max_similarity", 0.0) >= 0.55
            and bool(getattr(srl_state, "current_step_factual_sequences", None))
        )

        # LM-VSL (Logit Masking) — graduated by retrieval confidence:
        #
        #  sim 0.55–0.69 → soft penalty (-7): model can escape if its LM distribution
        #    is very strong; prevents total lock-in on weak retrievals.
        #  sim ≥ 0.70    → hard mask (-1e10): high-confidence retrieval forces verbatim
        #    extraction. With the new sequence-start-only fallback in get_allowed_tokens_vsl,
        #    the model must enter a factual sequence from its first token and advance
        #    through it in order — this is the fix for entity binding and relationship
        #    inversion (the model was picking correct keywords in wrong sentence structures).
        #
        # The VSL now uses sequence-start-only fallback when unlocked (only seq[0] of each
        # sequence is allowed when no lock is active), and the lock persists through 12
        # consecutive helpers instead of 4, so normal bridge phrases don't break it.
        if req.sfa_active:
            from native_core.srl.factual_alignment import (
                get_allowed_tokens_vsl, get_structural_helper_token_ids)
            structural_helper_ids = get_structural_helper_token_ids(self.tokenizer)
            allowed_ids = get_allowed_tokens_vsl(
                srl_state, helper_ids,
                structural_helper_ids=structural_helper_ids,
                sfa_active=True,
            )
            mask = torch.ones(logits.shape[-1], dtype=torch.bool, device=logits.device)
            mask[list(allowed_ids)] = False
            factual_toks = getattr(srl_state, "current_step_factual_tokens", None)
            if factual_toks:
                valid_factual_toks = [t for t in factual_toks if 0 <= t < logits.shape[-1]]
                mask[valid_factual_toks] = False
            max_sim = getattr(srl_state, "current_step_max_similarity", 0.0)
            if max_sim >= 0.70:
                logits[0, mask] = -1e10   # hard: verbatim extraction mode
            else:
                logits[0, mask] -= 7.0    # soft: guided but escapable

        sampled_tensor = _sample_gpu_jit(
            logits,
            effective_temperature,
            req.top_p,
            penalty_val,
            gen_tensor,
            prompt_tensor,
        )
        return sampled_tensor.item()

    def _emit_token(self, req: BatchRequest, token_id: int, step_start: float):
        if req.first_token_time is None:
            req.first_token_time = time.time()

        is_eos = (token_id in self.stop_token_ids)

        # Strict Factual Alignment (SFA) State Update and Loop Check
        srl_state = self.wrapper.manager.get_srl_state(req.session_id)
        if srl_state is not None:
            from native_core.srl.factual_alignment import update_vsl_state, get_helper_token_ids
            helper_ids = get_helper_token_ids(self.tokenizer)
            update_vsl_state(token_id, srl_state, helper_ids)
            
            if getattr(req, "sfa_active", False) and getattr(srl_state, "vsl_consecutive_helpers", 0) >= 16:
                if req.generated_ids:
                    req.generated_ids.pop()
                uncertainty_suffix = " [uncertain: details missing in source]"
                uncertainty_tokens = self.tokenizer.encode(uncertainty_suffix, add_special_tokens=False)
                req.generated_ids.extend(uncertainty_tokens)
                is_eos = True

        # Factual Early Stopping (Option 2 Extension)
        if not is_eos and req.max_tokens < 64 and srl_state is not None and getattr(srl_state, "current_step_max_similarity", 0.0) >= 0.5:
            if getattr(srl_state, "current_step_factual_sequences", None):
                for seq in srl_state.current_step_factual_sequences:
                    if len(seq) >= 5 and len(req.generated_ids) >= len(seq):
                        if req.generated_ids[-len(seq):] == list(seq):
                            is_eos = True
                            break

        is_max = (len(req.generated_ids) >= req.max_tokens)

        # ── Repetition-loop detection (Fix 2) ────────────────────────────────
        # Check for n-gram loops every 10 tokens after the minimum warm-up period.
        # We only escalate once (flip the flag) to avoid spamming the check.
        if (not req.repetition_loop_detected
                and not is_eos
                and not is_max
                and len(req.generated_ids) % 10 == 0):
            if _detect_repetition_loop(req.generated_ids):
                req.repetition_loop_detected = True
                print(
                    f"[DKV] WARNING: repetition loop detected for session "
                    f"{req.session_id} at token {len(req.generated_ids)}. "
                    "Escalating penalty window to 256 tokens and strength to 1.3x.",
                    file=sys.stderr
                )

        # If a loop persists for more than 40 tokens after detection, terminate early.
        if req.repetition_loop_detected and not is_eos and not is_max:
            # Count how many tokens were generated after loop detection began.
            # We store the detection index lazily on the request object.
            detection_idx = getattr(req, "_loop_detection_idx", None)
            if detection_idx is None:
                req._loop_detection_idx = len(req.generated_ids)
            elif len(req.generated_ids) - req._loop_detection_idx >= 40:
                # Force stop: the loop has not resolved in 40 tokens.
                print(
                    f"[DKV] WARNING: repetition loop for session {req.session_id} "
                    f"persisted for 40 tokens after detection — forcing EOS.",
                    file=sys.stderr
                )
                is_eos = True

        if os.environ.get("DKV_TELEMETRY", "0") == "1":
            print(f"[DKV Debug] Emitting token={token_id} (is_eos={is_eos}, is_max={is_max}) generated_len={len(req.generated_ids)}")

        # Update SRL recent generated tokens to keep query routing in sync with output
        srl_state = self.wrapper.manager.get_srl_state(req.session_id)
        if srl_state is not None:
            srl_state.update_generated_tokens(token_id)
            srl_state.update_query_segment(token_id)
            curr_slot_id = srl_state.ordered_slot_ids[-1] if srl_state.ordered_slot_ids else 0
            srl_state.generated_token_slots.append(curr_slot_id)
            srl_state.update_dynamic_anchors(self.wrapper.manager._stop_token_ids)
            if hasattr(srl_state, "save_step_state"):
                srl_state.save_step_state(len(req.prompt_ids) + len(req.generated_ids))

        # Standard robust incremental decode: decodes the full generated sequence and computes the delta text.
        # This is 100% correct, handles token boundaries perfectly, and completely eliminates spacing corruption.
        all_text = self.tokenizer.decode(req.generated_ids, skip_special_tokens=True)
        delta_text = all_text[len(req.decoded_text):]
        req.decoded_text = all_text

        if is_eos or is_max:
            req.is_finished = True
            # ── Prefix Registry Update ─────────────────────────────────────────
            # Store the exact token IDs that were processed: prompt_ids + generated_ids.
            # These are the EXACT tokens at KV block positions 0..cached_len-1, so
            # Turn 2's prompt_ids[:cached_len] == stored_ids[:cached_len] is guaranteed.
            #
            # Why NOT retokenize the response text?
            #   The response text (e.g. "Four.") retokenizes to DIFFERENT tokens than
            #   what was generated one-by-one during decode due to BPE context effects.
            #   req.generated_ids contains the exact decode-time tokens.
            #
            # Why NOT just use kv_manager._session_token_ids (prompt-only)?
            #   That only has 42 tokens but cached_len=46 (42 prompt + 4 decode).
            #   The comparison would use compare_len=42, miss the decode tokens, and
            #   set req.cached_len=46 — which would try to skip 46 tokens including
            #   positions 42-45 that were never compared!
            prefix_ids = req.prompt_ids + req.generated_ids
            self.session_token_ids[req.session_id] = prefix_ids
            # Also update kv_manager._session_token_ids for SRL index consistency
            try:
                import torch as _torch
                _sid_dict = getattr(self.wrapper.manager, "_session_token_ids", None)
                if _sid_dict is not None:
                    _sid_dict[req.session_id] = _torch.tensor(prefix_ids, dtype=_torch.long)
            except Exception:
                pass  # Non-fatal

            # Call commit_turn to prune low-salience blocks and consolidate the SRL index
            try:
                srl_state = getattr(self.wrapper.manager, "_session_srl", {}).get(req.session_id)
                if srl_state is not None and hasattr(srl_state, "commit_turn"):
                    srl_state.commit_turn(self.wrapper.manager, req.session_id)
            except Exception as e:
                print(f"[DKV] Error in commit_turn on turn boundary: {e}")

            # ── Reference-formatting normalisation (Fix 1) ───────────────────
            # The model sometimes generates inconsistent citation styles within
            # the same reference list (e.g. "* [1] ...", "[2] ...", "In [3] ...").
            # We normalise the completed text to a uniform "[N] ..." style.
            final_buffer_text = delta_text
            candidate = "".join(req.buffer) + final_buffer_text
            normalized = _normalize_references(candidate)
            req.chunks_queue.put_nowait({
                "text": normalized,
                "is_final": True
            })
            req.buffer.clear()
            return

        req.buffer.append(delta_text)

        # Flush immediately for smooth, token-by-token real-time streaming
        req.chunks_queue.put_nowait({
            "text": "".join(req.buffer),
            "is_final": False
        })
        req.buffer.clear()
