@echo off
rem V24 -- overnight after the multi-turn fix (28505c35) and the fused codes
rem decode kernel (native_core/sparse_decode/codes_attend.py). Current build,
rem current defaults unless a part says otherwise. Parts run in priority order;
rem `run_v24_overnight.cmd <part>` runs one part.
rem   p1  decode speed: Qwen3.5-4B codes store streaming at 131k/262k (V5's
rem       protocol), fused kernel on vs off; granite codes exact at 16k/24k
rem   p2  multi-turn (V23 protocol) on the current build: Qwen3.5-4B 8k/32k,
rem       Qwen2.5-7B 32k dense + dkv
rem   p3  decode fidelity, six models at 32k (V22b's prompts), DKV codes only
rem       (KIVI-4 rows are V22b's; the prompts and harness are unchanged)
rem   p4  RULER with answer prefix at 131k, Qwen3.5-4B, codes store (V10P's
rem       protocol, 130 items): the current build at the length the paper quotes
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
cd /d "%~dp0..\.."
set PY=C:\Users\USER\AppData\Local\Programs\Python\Python313\python.exe
set R=paper\results
set QW=Qwen/Qwen3.5-4B
set GR=ibm-granite/granite-4.2-8b
set DKV_TRITON_STRICT=1

if not "%1"=="" goto %1

:p1
echo === V24 P1 speed ===
setlocal
set DKV_STORE=codes
set DKV_QUANT_BITS=4
set DKV_PREFILL_SDPA=1
set DKV_STREAM_ELASTIC=1
set DKV_STREAMING_COMPRESS=auto
set DKV_STREAM_AUTO_TOKENS=98304
"%PY%" benchmarks\context_ladder.py --model %QW% --arms dkv --gen 128 --contexts 131072 262144 --timeout 7200 --out %R%\ladder\V24_Qwen3.5-4B_codes4_auto_fused.jsonl
set DKV_CODES_FUSED=0
"%PY%" benchmarks\context_ladder.py --model %QW% --arms dkv --gen 128 --contexts 131072 --timeout 7200 --out %R%\ladder\V24_Qwen3.5-4B_codes4_auto_rebuild.jsonl
endlocal
setlocal
set DKV_STORE=codes
"%PY%" benchmarks\context_ladder.py --model %GR% --arms dkv --gen 128 --contexts 16384 24576 --timeout 7200 --out %R%\ladder\V24_granite_codes4_exact_fused.jsonl
set DKV_CODES_FUSED=0
"%PY%" benchmarks\context_ladder.py --model %GR% --arms dkv --gen 128 --contexts 16384 24576 --timeout 7200 --out %R%\ladder\V24_granite_codes4_exact_rebuild.jsonl
endlocal
echo === V24 P1 DONE ===
if not "%1"=="" goto :eof

:p2
echo === V24 P2 multi-turn ===
for %%C in (8192 32768) do (
  "%PY%" benchmarks\bench_multiturn_cuda.py --arm dkv --label dkv_v24 --ctx %%C --items 6
)
"%PY%" benchmarks\bench_multiturn_cuda.py --model Qwen/Qwen2.5-7B-Instruct --arm dense --ctx 32768 --items 4
"%PY%" benchmarks\bench_multiturn_cuda.py --model Qwen/Qwen2.5-7B-Instruct --arm dkv --label dkv_v24 --ctx 32768 --items 4
echo === V24 P2 DONE ===
if not "%1"=="" goto :eof

:p3
echo === V24 P3 fidelity ===
for %%M in (HuggingFaceTB/SmolLM3-3B microsoft/Phi-4-mini-reasoning Qwen/Qwen3.5-2B mistralai/Ministral-3-8B-Instruct-2512-BF16 Qwen/Qwen2.5-7B-Instruct ibm-granite/granite-4.2-8b) do (
  echo === V24 fidelity %%M ===
  "%PY%" benchmarks\decode_fidelity.py --model %%M --gen 32 --lb --ruler 32768/niah_multikey_2:0-0 32768/niah_multivalue:0-0 32768/vt:0-0 32768/qa_1:0-0 --out %R%\diag\v16 --arms codes_v24:DKV_STORE=codes
  echo === V24 fidelity %%M DONE ===
)
echo === V24 P3 DONE ===
if not "%1"=="" goto :eof

:p4
echo === V24 P4 RULER 131k ===
setlocal
set RULER_ANSWER_PREFIX=1
set DKV_STORE=codes
set DKV_QUANT_BITS=4
set DKV_PREFILL_SDPA=1
set DKV_STREAM_ELASTIC=1
set DKV_STREAMING_COMPRESS=auto
set DKV_STREAM_AUTO_TOKENS=98304
"%PY%" benchmarks\run_ruler_cuda.py --model %QW% --arm dkv --preset mid --min-length 131072 --max-length 131072 --per-task 10 --data "%CD%\%R%\ruler_data\Qwen3.5-4B" --out %R%\ruler\V24_Qwen3.5-4B_codes4_auto_131k.jsonl
endlocal
echo === V24 P4 DONE ===
echo V24 COMPLETE
