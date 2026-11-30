# Differential-KV documentation

Start with these:

- [IMPROVEMENTS_LOG.md](IMPROVEMENTS_LOG.md): every change to the store, decode
  and prefill, the switch that controls it, and what each test measured. Newest
  first. This is the current record.
- [BUILD.md](BUILD.md): build and install.
- [vllm_integration.md](vllm_integration.md): the vLLM attention backend
  (`integrations/vllm/`).
- [CLOUD_CAMPAIGN.md](CLOUD_CAMPAIGN.md): the multi-GPU benchmark campaign
  (`benchmarks/cloud/`).
- [RESULTS_AUDIT_2026-10-21.md](RESULTS_AUDIT_2026-10-21.md): which stored
  results are valid and which were superseded.
- [upstream/torch-sdpa-expanded-kv.md](upstream/torch-sdpa-expanded-kv.md): a
  PyTorch SDPA bug found during this work.

## Historical records

The documents below describe earlier states of the runtime. Several cover the
MLX and native C++ paths, which have not been kept up to date with the CUDA
runtime. Where they disagree with the improvements log, the log is current.

Architecture (`architecture/`):

- [SRL_ROUTER_ARCHITECTURE_REFERENCE.md](architecture/SRL_ROUTER_ARCHITECTURE_REFERENCE.md): two-level gating, chunk descriptors and query routing.
- [CUDA_DECODE_NEEDLE_FIDELITY_HANDOFF.md](architecture/CUDA_DECODE_NEEDLE_FIDELITY_HANDOFF.md): needle-recall fidelity and CUDA parity.
- [NATIVE_LEGO_PORT_PLAN.md](architecture/NATIVE_LEGO_PORT_PLAN.md): native C++ port plan.

Audits and reports (`audits_and_reports/`):

- [CUDA_TRITON_AUDIT.md](audits_and_reports/CUDA_TRITON_AUDIT.md): CUDA/Triton kernel audit.
- [CUDA_VRAM_PERF_FINDINGS_2026-07-17.md](audits_and_reports/CUDA_VRAM_PERF_FINDINGS_2026-07-17.md): July VRAM findings; its items are landed or superseded.
- [CUDA_VS_MLX_PERFORMANCE_AUDIT_2026-07-15.md](audits_and_reports/CUDA_VS_MLX_PERFORMANCE_AUDIT_2026-07-15.md): MLX vs CUDA performance, July.
- [CUDA_VS_MLX_TRACE_DIFF.md](audits_and_reports/CUDA_VS_MLX_TRACE_DIFF.md): MLX vs CUDA trace differences.
- [RELATIONAL_BINDING_REPORT.md](audits_and_reports/RELATIONAL_BINDING_REPORT.md): relational binding and multi-needle recall.
- The remaining files in `audits_and_reports/` are dated investigation notes.
