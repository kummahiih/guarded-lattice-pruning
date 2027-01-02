# AJAX-03 · Gated MLP workspace estimates

The [planner](../../../src/guarded_lattice_pruning/ajax_memory.py) estimates **8.25 GiB peak GPU memory** during conditional windows and **2.33 GiB peak host memory** during refitting. The example fits the 10 GiB process limit with 1,789.4 MiB to spare. With only 8 GiB free on the GPU and 1 GiB reserved, windows and curves exceed available space even at their minimum tiles. The window phase falls short by 129.5 MiB.

These are integer byte estimates for generated shapes. This worker has no CUDA device or bounded Ajax benchmark. [AJAX-06](../../tasks/ajax/06-calibration.md) must compare the first measured peaks with the plan. No model was loaded or memory reserved.

## One active block

Use 4,096 hidden and 12,288 intermediate channels. Deleting 48 of 384 groups of 32 removes 12.5% and leaves 10,752 channels. Across gate, up and down this saves 18,874,368 base weights per block, or 36 MiB in BF16. The three BF16 matrices shrink from 288 to 252 MiB. The FP64 down matrix shrinks from 384 to 336 MiB.

Assume 11 GiB free on a 12 GiB device after 512 MiB each of resident layers and context. Charge these residents to the process once. Compare additional allocations with free space minus a 1 GiB device reserve. Include 1 GiB of allocator workspace, 512 MiB for the solver and 2 GiB of host overhead. The adapter rank bound of 16 for three FP32 factor pairs is a synthetic example. The real rank and targets remain unverified.

| Phase | Selected tile | Process GPU MiB | Host MiB |
|---|---|---:|---:|
| Shard transfer | One block | 2,851.0 | 2,339.0 |
| Fold adapter | One projection | 4,389.0 | 2,048.0 |
| Gated calibration | 256 rows | 4,968.0 | 2,056.0 |
| Static scores | 256 columns | 7,233.0 | 2,048.1 |
| Conditional windows | 256 matrices, four groups per window | 8,450.6 | 2,048.2 |
| Loss curve | 256 output rows | 8,368.9 | 2,048.1 |
| Refit | 256 output rows | 7,576.9 | 2,384.1 |
| Convert to BF16 | One variant | 4,588.1 | 2,384.1 |
| Stage export | One variant | 3,916.0 | 2,300.0 |

Stage the input block and adapter on host and device, then release the host copy. Fold updates sequentially using a widened factor pair and one FP64 delta. Release source storage before calibration. Transfer residual rows and masks in chunks. The two branches, gated product and collector buffer share the same row limit.

The three FP64 projections remain live through refit. Each square FP64 matrix costs 1,152 MiB. The window peak includes the raw moment, a separate shifted moment, a gathered matrix and a factor. Release the shifted copy before refit, which shifts its gathered matrix in place. Without a separate shift the estimated peak moves to refit at 7,576.9 MiB. Use the returned tile sizes for each phase, including producer chunks. A rejected plan reports the minimum tile for each stage that cannot fit.

## Disk and streaming

The example stages each FP64 down fit on disk until the corresponding block's BF16 exports are complete. Each block releases all moments and fit workspace before the next block. Earlier exports remain on disk. Host and GPU peaks therefore stay constant for 32 identical blocks.

| Blocks | BF16 exports (MiB) | Peak temporary space (MiB) | Cumulative writes (MiB) |
|---:|---:|---:|---:|
| 1 | 252 | 588 | 588 |
| 32 | 8,064 | 8,400 | 18,816 |

With multiple budgets, retaining fits holds every distinct FP64 fit on the device for the current block. Streaming holds only the largest fit on the device and host and stages all distinct fits for that block. The 100 GiB temporary limit applies to peak occupied space. These figures cover the gated matrices only. Include pass-through tensors and headers across variants in `other_export_bytes`, existing temporary files in `temp_workspace_bytes` and unrelated live buffers in the policy before assessing a complete model.

## Reproduce

From the repository root, the following prints per-phase tile sizes and GPU, host and temporary MiB, then signed headroom in bytes and the export and write totals in MiB.

```sh
PYTHONPATH=src python3 -B -S - <<'PY'
from guarded_lattice_pruning.ajax_memory import estimate_ajax_workspace
from guarded_lattice_pruning.gpu_memory import MemoryPolicy

MiB, GiB = 1 << 20, 1 << 30
desktop = MemoryPolicy(
    free_gpu_bytes=11 * GiB, device_reserve_bytes=GiB,
    other_model_bytes=512 * MiB, context_bytes=512 * MiB,
    allocator_bytes=GiB, solver_bytes=512 * MiB, host_workspace_bytes=2 * GiB,
)
for blocks, free in ((1, 11), (32, 11), (32, 8)):
    plan = estimate_ajax_workspace(
        12288, 4096, policy=desktop._replace(free_gpu_bytes=free * GiB),
        blocks=blocks, adapter_rank=16, shifted=True,
    )
    print(blocks, free, plan.accepted, plan.limiting_resource, plan.limiting_phase)
    for name, phase in plan.phases.items():
        print(name, phase.chunk_rows or phase.rhs_width,
              phase.total_gpu_bytes / MiB, phase.host_bytes / MiB, phase.temp_bytes / MiB)
    print(plan.headroom, plan.reasons)
    print(plan.export_bytes / MiB, plan.disk_written_bytes / MiB)
PY
```
