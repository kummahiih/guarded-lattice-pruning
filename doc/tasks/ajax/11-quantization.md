# AJAX-11 · Benchmark pruning plus quantization

[Ordered queue](../README.md#ajax-9b) · [Ajax contract](README.md) · [Tests and handoff](README.md#tests-and-handoff)

**Prerequisites** — AJAX-10. Use generated fixtures for unit tests. Completion also requires the authorized real run described below.

## Assignment

Pick one locally supported quantizer and runtime after reviewing their artifacts, native components and licenses. Check Qwen3.5 support, reduced-width alignment, group size, mixed-precision exceptions and adapter handling before conversion. Reuse the AJAX-10 policy. Start from the unquantized teacher and the verified narrowed export with the same adapter semantics. Never treat packed integer data as dense floating weights.

Compare original, pruning alone, quantization alone and pruning followed by quantization. Use matching fresh quantization settings, calibration split, precision exceptions and runtime for the two quantized arms. Refit and validate before packing. Document any necessary evaluation differences. The published [GPTQ](https://huggingface.co/pewdsiepie/Ajax-9B-GPTQ-Int4) and [GGUF](https://huggingface.co/pewdsiepie/Ajax-9B-GGUF) variants are optional deployment references with their own adapter requirements.

Use the frozen untouched evaluation data from AJAX-10. Include real end-to-end runs on the target desktop. If there is no supported and authorized conversion route, record the exact blocker and leave the task open.

## Acceptance checks

- Test compatibility checks with synthetic metadata for group alignment, unsupported kernels, a changed precision exception, accidental double quantization, a missing or duplicated adapter, mismatched evaluation settings and a failed reload.
- Verify actual dimensions and successful offline inference after conversion. Confirm which tensors stayed at higher precision and report total deployed bytes including any required adapter.
- Report all four arms with measured or explicitly unavailable values. Require matched real quantized runs with and without pruning. Include peak RAM and VRAM, context length, prefill and decode rates, latency, held-out quality, uncertainty, conversion time and whether pruning helped. A lack of improvement is a valid conclusion.

## Verify and hand off

Add `tests_optional/ajax/test_ajax_quantization.py` and run the focused check.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/ajax -p 'test_ajax_quantization.py' -v
```

Run the [applicable full suites](README.md#tests-and-handoff). Record the experiment in `doc/results/ajax-11/README.md` and link it from the queue. Follow [AGENTS.md](../../../AGENTS.md), record evidence under AJAX-11 and stop after this assignment.
