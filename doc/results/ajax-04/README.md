# AJAX-04 · Rank-deficient calibration

The contributor ran [commit `d09d580`](https://github.com/kummahiih/guarded-lattice-pruning/commit/d09d580891d197f32966cdf8280976a97fb95ece) from [PR #51](https://github.com/kummahiih/guarded-lattice-pruning/pull/51) on the [designated desktop](../gpu-02/desktop.md) using Python 3.14.4, PyTorch `2.16.0+cu132` and CUDA 13.2. All four runs passed with no reported skips.

| Device | [Focused tests](../../../tests_optional/torch/test_ajax_damping.py) | Full PyTorch suite |
|---|---:|---:|
| CPU | 10 in 0.245 s | 135 in 0.697 s |
| CUDA 0 · GeForce RTX 4070 Ti | 10 in 0.785 s | 135 in 2.416 s |

Full discovery includes the focused tests. The full CUDA run emitted a warning about Triton's future change to the default for floating-point fusion. The worker passed all 389 standard-library tests with site packages disabled.

## What the fixtures establish

For one row and teacher weights both equal to (1, 1), retaining ID 0 with η = 1 gave a coefficient of 3/2, raw loss of 1/4 and shifted loss of 3/2. All 16 masks of the four-channel fixture matched independent exact refits. Both guards matched planning on the already shifted moment with zero additional damping.

The guard compares shifted loss. In the FP32 storage regression, rounding raised the candidate's shifted loss from 22/5 to 147/5. The planner restored the static path with stored shifted loss 27 and raw loss 25. These checks use generated inputs and establish no held-out quality or speed result.

## Coverage and reproduction

The desktop ran the [Ajax checks at the tested revision](https://github.com/kummahiih/guarded-lattice-pruning/blob/d09d580891d197f32966cdf8280976a97fb95ece/doc/tasks/ajax/README.md#tests-and-handoff). [PR #52](https://github.com/kummahiih/guarded-lattice-pruning/pull/52) subsequently extended the optimizer handoff to include separate CUDA discovery. The desktop log does not include that suite. On the worker the six portable benchmark-reporting tests passed, but `test_cuda_optimizer.py` could not import PyTorch. There is no separate kernel trace for this revision.

From a checkout of `kummahiih/guarded-lattice-pruning` with the desktop interpreter in `env`, the following commands reproduce the tensor tests and include the additional CUDA check. They leave the current worktree unchanged.

```bash
(
  set -e
  root=$(git rev-parse --show-toplevel)
  py="$root/env/bin/python"
  rev=d09d580891d197f32966cdf8280976a97fb95ece
  git -C "$root" fetch origin main
  tmp=$(mktemp -d)
  git -C "$root" worktree add --detach "$tmp/run" "$rev"
  trap 'git -C "$root" worktree remove "$tmp/run" && rmdir "$tmp"' EXIT
  cd "$tmp/run"
  git rev-parse HEAD
  export PYTHONPATH="$PWD/src"
  "$py" -B -P -c 'import platform, torch; print(platform.python_version(), torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
  for device in cuda:0 cpu; do
    for pattern in test_ajax_damping.py 'test_*.py'; do
      echo "=== $device $pattern ==="
      GLP_TEST_DEVICE="$device" "$py" -B -P -m unittest discover -s tests_optional/torch -p "$pattern" -q
    done
  done
  "$py" -B -P -m unittest discover -s tests_optional/cuda -p 'test_*.py' -v
)
```
