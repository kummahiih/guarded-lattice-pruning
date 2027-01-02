# Guarded Lattice Pruning (GLP)

GLP removes hidden channels from small neural networks and refits the remaining weights by least squares. It compares a **static sensitivity** order with a **lattice** order or an order you supply. The guard chooses a sequence of deletions whose refitted loss is no higher than the static baseline at every budget on the same calibration data.

The current Python library is an exact-arithmetic research tool. You can run a physically narrower two-layer ReLU network, plan several budgets for a linear layer, or compare pruning orders. Pretrained model loading and Hugging Face export are [planned work](doc/tasks/after-mvp.md).

## Getting started

Use **Python 3.10 or newer** for the exact library and its standard-library tests. Run them directly from the checkout. For numerical, GPU or model work, see [Python dependencies](#python-dependencies).

```sh
git clone https://github.com/kummahiih/guarded-lattice-pruning.git
cd guarded-lattice-pruning
```

From the repository root, start Python with `src` on its import path.

**Linux or macOS**

```sh
PYTHONPATH=src python3
```

**Windows PowerShell**

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
py -3
```

Paste either example below into the Python session. If you prefer a script, save the first example as `demo.py` in the repository root and run `PYTHONPATH=src python3 demo.py` on Linux or macOS, or `py -3 demo.py` in the PowerShell session above.

## Compress a network

This network has three inputs, three hidden channels and one output. The first layer copies the inputs, ReLU clips negative values to zero, and the second layer sums the activations and adds 5. The seven calibration rows tell GLP which activations tend to occur together.

```python
from guarded_lattice_pruning import compact_network

rows = [
    (1, 0, 2), (1, 0, 2), (1, 0, 1), (1, 0, 0),
    (0, 1, 0), (0, 1, 0), (0, 1, 0),
]

model, result = compact_network(
    producer_weights=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    producer_bias=(0, 0, 0),
    consumer_weights=((1, 1, 1),),
    consumer_bias=(5,),
    calibration_rows=rows,
    budget=2,
)

kept, weights, loss = result.fits[2]
print("Kept channel IDs", kept)
print("Refitted weight", weights[0][0])
print("Static loss", result.static_losses[2])
print("Guarded loss", loss)
print("Prediction", model((0, 0, 9))[0])
```

Expected output

```text
Kept channel IDs (2,)
Refitted weight 14/9
Static loss 23/7
Guarded loss 38/63
Prediction 19
```

**A budget counts deletions.** With `budget=2`, the model keeps one hidden channel. The producer shrinks from 3 × 3 to 1 × 3 and the consumer from 1 × 3 to 1 × 1. That leaves four weights out of twelve, excluding biases. The returned model accepts the original three-input rows.

You can pass a generator as `calibration_rows`. Both `compact_network` and `Network.calibration_moment` read the rows once. For hidden width *h*, calibration keeps the current row and its activations, a count and an *h* × *h* accumulator. The number of entries stays fixed, though the exact fractions and the count can need more bits as rows arrive.

The loss here is the mean squared difference from the original output on the seven calibration rows. Try `model((0, 2, 0))[0]` on a new input. The compact model gives 5 while the original gives 7. A lower calibration loss does not guarantee better predictions on unseen data.

## Compare several pruning budgets

Use `plan` when you already have a consumer weight matrix `W` and an input second moment `H`. Each row of `W` corresponds to one output. For calibration inputs x, use the mean of the outer products x xᵀ without subtracting the mean. For a hidden layer, collect x **after** the activation.

This [five-channel example](doc/tasks/fixtures.md#e--a-budget-where-the-lattice-beats-greedy) uses a sum of outer products, so the losses are sums of squared errors. Compare greedy and lattice orders in two calls to `plan`. Each call guards one order against the same static baseline.

```python
from guarded_lattice_pruning import greedy_order, plan

W = ((1, 1, -1, 1, 1),)
H = (
    (6, 5, 2, 0, 0),
    (5, 16, 12, 0, 0),
    (2, 12, 16, 0, 0),
    (0, 0, 0, 24, 24),
    (0, 0, 0, 24, 32),
)
groups = ((0,), (1,), (2,), (3,), (4,))
greedy, _ = greedy_order(W, H, groups)
greedy_plan = plan(W, H, groups, budgets=[2, 3], candidate=greedy)
result = plan(W, H, groups, budgets=[2, 3], candidate="exact")

print("Deleted groups | Static | Guarded greedy | Guarded lattice")
for r in (2, 3):
    print(r, result.static_losses[r], greedy_plan.losses[r], result.losses[r], sep=" | ")

kept, weights, loss = result.fits[3]
print("Kept column IDs", kept)
```

```text
Deleted groups | Static | Guarded greedy | Guarded lattice
2 | 79/4 | 10 | 79/4
3 | 103/4 | 335/16 | 20
Kept column IDs (3, 4)
```

Greedy recomputes the cheapest next deletion at each step. Here the guarded greedy order wins at two deletions and the guarded lattice order wins at three. Inspect `greedy_plan.candidate_losses` for the raw greedy curve and `greedy_plan.losses` for the guard’s selections.

To supply your own order, pass `candidate` a sequence containing each group ID exactly once. For `compact_network`, use hidden channel IDs. The planner copies the order and recomputes every loss on its own inputs. This skips lattice enumeration even above eight groups or with zero-weight columns. The plan has `exposed_masks == ()` and `fallback_reason is None`.

### Compare a conditional window order

You can search disjoint windows of the static order even when the layer has more than eight groups. Try this with the same five groups as above.

```python
from guarded_lattice_pruning import window_order

order, fallback_windows = window_order(W, H, groups, window_size=2)
window_plan = plan(W, H, groups, budgets=[2, 3], candidate=order)
print(window_plan.static_losses[3], window_plan.losses[3])  # 103/4 20
```

Choose a `window_size` of 1–8 whole groups. Here the second window changes from `(3, 2)` to `(2, 3)` after conditioning on deletions `(0, 1)`. The final group stays in place. The search is exact within each window only. The guard compares both orders on the full layer.

Ties follow original group IDs. A zero-weight column keeps its window in static order. `fallback_windows` lists those window indices starting at zero.

### Reading a plan

- `result.order[:r]` gives the first r deleted group IDs. Larger budgets keep all earlier deletions. The weights can be refitted separately at each budget.
- `result.losses[r]` gives the selected loss at every rank from zero to complete deletion. `result.fits[r]` is available only for requested budgets and contains retained column IDs, compact weight rows and loss. Supply inputs in the retained column order and keep the original output bias.
- `candidate=None` requests static refitting alone. `guard="segment"` compares whole spans between shared deletion sets. The default `guard="two_pass"` can switch between the two orders inside a span while preserving nested deletions.
- `shared_static_order(W, H, groups)` returns the deletion order and each group's score in group ID order. It factors `H` once. For comparison, `static_order` refits the layer separately for each group.
- `sweep_losses(W, H, groups, order)` scores every prefix of an order without constructing fitted weights. Use `refit(W, H, deleted)` for a single mask, where `deleted` contains original column IDs.

### Input rules and limits

| Input | Requirement |
|---|---|
| Numbers | Use Python integers or `fractions.Fraction` for weights, biases, rows and moments. Floats and booleans are rejected. |
| Groups | Partition all input columns into equal-sized, nonempty groups. IDs start at zero. For four inputs, `((0, 2), (1, 3))` deletes columns in pairs. |
| Calibration | The moment must be symmetric positive definite. Dead or linearly dependent activation columns can make it singular. Check the calibration rows if this raises an error. |
| Budgets | `plan` permits zero through all groups deleted. `compact_network` uses one group per hidden channel and must retain at least one channel. |
| Exact lattice search | With more than eight groups or a zero weight column, the default planner falls back to static sensitivity. Inspect `result.fallback_reason`. Exact rational computation can be expensive even with few wide groups. |

## Plan with NumPy on CPU

The [optional FP64 backend](#optional-fp64-tests) can generate a conditional window order and check it against the static baseline at every rank. This example exports the two-deletion fit in FP32.

```python
import numpy as np
from guarded_lattice_pruning import numpy_backend as fp64

W = [[1, 1, 1]]
H = [[4, 0, 5], [0, 3, 0], [5, 0, 9]]
groups = ((0,), (1,), (2,))
result = fp64.plan(W, H, groups, [2], window_size=3, export_dtype=np.float32)
print(result.order, result.fits[2].retained)  # (0, 1, 2) (2,)
print(result.audit.stored_comparisons[2])   # static 23, selected about 4.22
```

Choose windows of 1–8 whole groups, pass a group permutation as `candidate`, or use `candidate=None` for static only. Pass the raw moment and set `damping` explicitly. The [numerical guard results](doc/results/glp-21/README.md) explain the FP64 curves, stored losses, uncertainty and fallback records.

## Plan with PyTorch on CPU or CUDA

Use the optional backend in a [reviewed environment](doc/results/gpu-02/README.md). This example compares one supplied order with static sensitivity at every rank and exports only the two-deletion fit.

```python
import torch
from guarded_lattice_pruning import torch_backend as backend
from guarded_lattice_pruning.gpu_memory import MemoryPolicy

def example(device):
    memory = MemoryPolicy(free_gpu_bytes=1 << 30, host_cap_bytes=1 << 30)
    policy = backend.TorchPolicy(device, memory)
    W = torch.tensor([[1, 1, 1]], device=device, dtype=torch.float64)
    H = torch.tensor([[4, 0, 5], [0, 3, 0], [5, 0, 9]], device=device, dtype=torch.float64)
    return backend.plan(
        W, H, ((0,), (1,), (2,)), budgets=[2], candidate=(1, 0, 2),
        policy=policy, numerical=backend.NumericalPolicy(), guard="two_pass",
    )

cpu = example("cpu")
print(cpu.order, cpu.fits[2].retained, cpu.fits[2].optimized_loss)
```

On a reviewed CUDA device, run the same example with an explicit target.

```python
gpu = example("cuda:0")
```

Expect order `(0, 1, 2)`, retained column `(2,)` and loss near `38/9`. With `guard="segment"` the loss is 23. Omit both `candidate` and `window_size` for static scoring alone. A CUDA request fails if its device is unavailable.

To generate a restricted challenger, replace `candidate=(1, 0, 2)` with `window_size=3` in the example. The planner splits the static order into consecutive windows of 1–8 whole groups. Earlier deletions condition each window, and the original weight columns determine its scales. The guard scores the resulting order on the full layer. A local refinement makes no global optimality claim.

`TorchPolicy.window_batch` limits the number of subset matrices factored together. The memory planner may reduce it further. Inspect `result.audit.windows` for the batch limit used, the number of subsets including empty sets, and `fallbacks`, a mapping from zero-based window numbers to reasons. A zero scale, failed subset factor or unresolved comparison keeps that window in static order. Equal minima use original group IDs.

Pass the raw moment and set `damping` explicitly. Each distinct order needs one sweep per precision. Shared masks use the static loss. Close FP64 comparisons get two direct fits and unresolved ranks veto the challenger. `audit.numerical` records the effective relative and absolute tolerances, including the conditioning allowance. These comparisons concern calibration on this layer only.

The planner releases sweep factors, then refits requested masks from the original weights in input ID order. By default `losses` reports the FP64 curve. With `export_dtype=torch.float32`, inspect `fits[r].optimized_loss` for the stored weights. The planner checks a competing export against a static fit in the same dtype. A reversed or unresolved gain restores the entire static path. Check `fallback_reason`, `audit.sources`, `audit.vetoed_ranks` and `audit.stored_comparisons` for the decisions. A failed baseline raises an error.

Set `profile=True` to collect exclusive wall times in `audit.stage_seconds`. The breakdown separates host guard decisions, scoring, sweeps, validation, exports and transfers of indices and summaries. Stages include Python overhead. Profiling synchronizes the selected CUDA device at stage boundaries. Reserve memory for backend scratch, other resident tensors and Python containers in the [memory policy](src/guarded_lattice_pruning/gpu_memory.py).

### Audit FP32 planning

Inside `example`, keep the original FP64 teacher and raw moment. To request FP32 scores and loss curves, use the following call. Weight storage is a separate choice.

```python
result = backend.plan(
    W, H, ((0,), (1,), (2,)), budgets=[2], candidate=(1, 0, 2),
    policy=policy._replace(dtype=torch.float32), export_dtype=torch.float32,
)
print(result.audit.dtype, result.audit.fp32.replay_reason)
print(result.fits[2].audit.dtype, result.fits[2].weights.dtype)
```

| Stage | Precision on the requested device |
|---|---|
| Calibration, input validation, damping and conditional windows | FP64 |
| Group scores, triangular sweeps and energy accumulation | FP32 on the first attempt, FP64 on replay |
| Refits and loss checks on stored coefficients | FP64 |
| Exported weights | `export_dtype`, FP64 by default |

Use the FP64 policy for calibration and standalone operations, including greedy generation. Supply an independently computed FP64 moment. Widening a rounded FP32 moment cannot restore the original values. The planner checks the raw moment and applies any damping before making FP32 copies.

An uncertain score order, zero or subnormal score, close loss comparison, conflicting shared mask or failed FP32 stage triggers one complete FP64 replay. The planner releases FP32 buffers first and checks the memory limits again. It uses the same teacher, effective moment and device. An unreliable FP64 baseline stops the call. A persistent challenger failure keeps the static path.

Inspect `audit.fp32` for the initial order, score and curve diagnostics, `uncertain_ranks`, `conflicting_ranks` and `replays`. The final `audit.dtype` identifies the precision used for the decision. `audit.rechecked_ranks` lists direct FP64 comparisons. Every competing export is compared with a freshly fitted baseline in the same storage dtype. These checks provide numerical evidence for this layer.

The opt-in path disables autocast and sets IEEE matmul during the call. It uses the [designated desktop build](doc/results/gpu-02/desktop.md) to save inherited precision settings and restores them on exit. Avoid concurrent changes to process-wide precision settings.

### Compare recomputed greedy pruning with static scoring

Inside `example`, use the same weights, moment and policy to generate an unguarded order. Pass that order to the planner for a separate guarded comparison.

```python
groups = ((0,), (1,), (2,))
raw = backend.greedy_order(W, H, groups, policy=policy)
guarded = backend.plan(W, H, groups, [2], candidate=raw.order, policy=policy)
print(raw.order, raw.losses, guarded.losses)
```

Each decision scores all remaining groups in batches. The generator updates the dense precision and refitted weights after each deletion, rebuilding from the original layer every 32 deletions by default. Set `rebase_interval=1` to use fresh solves at every step. A failed update gets one fresh attempt. A failed fresh solve, insufficient memory or more groups than `max_steps` (default 256) stops generation without returning a prefix.

`raw.losses` comes from a new sweep of the original layer. `raw.audit.max_relative_drift` compares the accumulated increments against that sweep at every rank. `rebases` and `uncertain_ranks` use one-based decision numbers. Near minima after an update get a fresh comparison. Remaining ties within the static score tolerance use the smallest original group ID.

For damping, supply the effective moment to `greedy_order` and the raw moment with the same explicit `damping` to `plan`. The planner scores the supplied order independently before applying the guard.

## Match widths and score retrieval

Use the [seven deletion targets](doc/10-experiments.md#matched-comparisons-and-data) to compare methods at the same physical widths. Each group size describes a separate uniform partition of the layer. The retained width must be a multiple of every group size and the alignment. Ties keep more channels.

```python
from guarded_lattice_pruning.evaluation import matched_budgets, rank_documents, score_retrieval

budgets = matched_budgets(1536, group_sizes=(1,), alignment=8)
print([row.retained_width for row in budgets.rows])
# [1384, 1232, 1072, 920, 768, 616, 384]
print(budgets.deleted_groups(1))  # (152, 304, 464, 616, 768, 920, 1152)

ranking = rank_documents([("b", 5), ("a", 5)])
metrics = score_retrieval({"q": ranking}, {"q": [("b", 1)]})
print(metrics.ndcg_at_10, metrics.recall_at_10)  # 0.6309297535714575 1
```

Measure the original once at `budgets.original_width`. Each compressed row collects all requests for that width and its actual deletion fraction. `budgets.assignments` preserves the input order, including repeats. Pass `budgets.deleted_groups(group_size)` to `plan` for the corresponding partition. A layer with no legal reduction raises `ValueError`.

Score held-out rankings separately from calibration. Supply ranked string IDs directly or sort integer or `Fraction` scores with `rank_documents`, which breaks ties by ascending ID. Supply one list of (document ID, nonnegative integer grade) pairs for each query. Repeated IDs within a list are invalid. Unjudged hits use a rank and earn zero. nDCG@10 uses linear grades and recall@10 counts hits among all positive judgments. Both metrics average queries equally, including zero scores for queries with no positives.

## Verify a local artifact inventory

Use a separate staging directory, manifest and license review for each model or dataset. Obtain the manifest’s SHA-256 from an independent review of the exact source revision and allowed files. Computing a digest from the staged download cannot establish approval.

```python
from guarded_lattice_pruning.artifact_manifest import verify_artifact_manifest

snapshot = verify_artifact_manifest(
    staging_directory, reviewed_manifest_path, kind="model", trusted_sha256=reviewed_pin,
)
print(snapshot.source, snapshot.revision, snapshot.manifest_sha256, snapshot.total_bytes)
```

Keep the manifest outside the staging directory. Both paths need trusted parents. Keep the staging tree immutable throughout verification and subsequent use. Concurrent changes can invalidate the checks. The validator raises `ValueError` on any mismatch and returns the complete, path-sorted inventory only on success.

The pin covers the exact UTF-8 JSON bytes (at most 64 KiB, three levels, unique keys). The object has these fields.

| Field | Required value |
|---|---|
| `kind`, `source`, `revision` | `model` or `dataset` matching the caller, `owner/repository`, and the full 40-digit lowercase hexadecimal commit ID |
| `license`, `license_review` | License and a reference to the review authorizing this particular use |
| `limits` | Positive integers `max_files` (up to 64), `max_file_bytes` and `max_total_bytes` (each up to 512 MiB). Each model metadata file is also limited to 16 MiB. |
| `files` | Nonempty array of objects with `path`, `role`, `size_bytes` and lowercase hexadecimal `sha256` |

Use relative paths of up to 240 ASCII characters and eight components separated by `/`. Directory names use letters, digits, underscores and hyphens. The inventory includes only regular files and their parent directories. Links, case aliases and extra entries fail verification.

Model roles allow stock `weights` (`model.safetensors` or numbered shards), `index`, `config` and `tokenizer` files. Dataset roles allow `corpus`, `queries` and `qrels` in JSONL or TSV files. The [filename rules](src/guarded_lattice_pruning/artifact_manifest.py) apply before any payload is read.

This verifies inventory and bytes only. Before loading anything, separately review rights and validate metadata, tokenizer contents, tensor headers, keys, shapes, dtypes and offsets against the [admission policy](doc/11-threat-model.md#hugging-face-model-admission-policy).

## Run the tests

From the repository root on Linux or macOS, run the standard-library suite.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_*.py' -v
```

On Windows, set `$env:PYTHONPATH` as above and run `py -3 -B -S -m unittest discover -s tests -p 'test_*.py' -v`.

The manifest tests need permission to create hard links and symbolic links in a temporary directory.

### Python dependencies

For NumPy, PyTorch, Ajax, BERT and SciFact, install [requirements.txt](requirements.txt) once from the repository root in the approved virtual environment.

```sh
python3 -m pip install -r requirements.txt
```

The file pins binary wheels for standard CPython 3.12–3.14 on Linux x86-64 with glibc 2.28 or newer. [NetworkX](https://pypi.org/project/networkx/3.7/) excludes Python 3.14.1. For offline installation, configure pip to use the approved wheelhouse.

The full installation includes the desktop PyTorch build's CUDA dependencies and additional packages beyond the [GPU-02 inventory](doc/results/gpu-02/desktop.md). Wheel hashes alone do not satisfy the [CPU](doc/results/glp-18/README.md) or [model](doc/results/glp-22/README.md) reviews.

### Optional FP64 tests

The [FP64 scoring and curve example](doc/results/glp-20/README.md) shows how to rank groups, score a supplied order and return weights at selected budgets.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/numerical -p 'test_*.py' -v
```

### Local BERT development test

The [five GLP-23 tests](tests_optional/models/test_bert_adapter.py) build a tiny two-block BERT on CPU with generated weights. They narrow both feed-forward layers from 12 to 6 channels and reload the temporary Safetensors export in a fresh process. No pretrained inputs are accepted.

Run the tests offline in the same environment.

```sh
GLP23_LOCAL_DEV=1 PYTHONPATH=src python3 -B -m unittest discover \
  -s tests_optional/models -p 'test_bert_adapter.py' -v
```

`GLP23_LOCAL_DEV=1` applies only to this generated fixture. It keeps the offline and file checks active. A development run leaves [GLP-22](doc/results/glp-22/README.md) and formal GLP-23 acceptance open. Omit the flag for the reviewed run. Supplying the flag together with a review profile or inventory is an error.

## Research and development

- [Validation report](doc/results/reference-mvp/README.md) and [reproduction instructions](doc/results/reference-mvp/diagnostics/README.md) cover the small executable networks, archived MNIST replay and CPU measurements.
- [Algorithms and assumptions](doc/03-published-algorithms.md) and [verification scope](doc/01-evidence.md) connect the library to Pauli Rikula’s paper [*Can a lattice filtration improve channel pruning?*](https://certxiv.org/abs/certxiv:2701.00007v1). The Lean verification covers the mapped mathematical declarations. Python behavior is checked separately by tests.
- [Design plans](doc/README.md), [task queue](doc/tasks/README.md) and [contributor instructions](AGENTS.md) describe ongoing work.
- For planned [Ajax-9B experiments](doc/tasks/ajax/README.md), use **“Implement the next Ajax task.”** in a repository thread. The [Ajax queue](doc/tasks/README.md#ajax-9b) tracks one testable assignment per thread.

**Author** Pauli Rikula · [Apache License 2.0](LICENSE)
