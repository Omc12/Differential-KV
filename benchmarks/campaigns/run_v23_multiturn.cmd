@echo off
rem V23 -- scored multi-turn conversations (benchmarks/bench_multiturn_cuda.py).
rem Each follow-up turn is answered as served (session extended in place) and
rem from scratch (same transcript, fresh session); the paired difference is the
rem multi-turn effect. Dense runs the same two modes as the control that must
rem read zero. Qwen3.5-4B, 20 facts per document, 5 asked one per turn.
rem 8k: every record is read (<=16 blocks), so routing is not involved.
rem 32k: 32 blocks, the router picks 16+.
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
cd /d "%~dp0..\.."
set PY=C:\Users\USER\AppData\Local\Programs\Python\Python313\python.exe
set DKV_TRITON_STRICT=1

for %%C in (8192 32768) do (
  echo === V23 dense %%C ===
  "%PY%" benchmarks\bench_multiturn_cuda.py --arm dense --ctx %%C --items 6
  echo === V23 dkv codes %%C ===
  "%PY%" benchmarks\bench_multiturn_cuda.py --arm dkv --ctx %%C --items 6
)
echo V23 COMPLETE
