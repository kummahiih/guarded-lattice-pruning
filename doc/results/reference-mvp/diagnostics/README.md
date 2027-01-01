# GLP validation and profiling kit

These are standalone test programs for [Guarded Lattice Pruning](https://github.com/kummahiih/guarded-lattice-pruning/tree/157f03c07fd108d4f7208d06c747198c5fbcf032). The tested commit is 157f03c07fd108d4f7208d06c747198c5fbcf032. The [validation report](../README.md) explains the results, limitations and proposed follow-up. The [logs](logs/) preserve the original measurements.

## Rerun

Use a reviewed checkout and an unprivileged shell. The tested interpreter was CPython 3.12.16 on Linux. No additional packages are needed. Leave assertions enabled. Run the following commands from the repository root. The diagnostic scripts are separate from routine unit-test discovery. For a historical comparison use the source and tests from the pinned revision while keeping this diagnostics directory available.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_*.py' -v
PYTHONPATH=src python3 -B -S - <<'PY'
import doctest
from guarded_lattice_pruning import network, planner
for module in (network, planner):
    print(module.__name__, doctest.testmod(module, raise_on_error=True))
PY
PYTHONPATH=src python3 -B -S doc/results/reference-mvp/diagnostics/glp_patterns.py
PYTHONPATH=src python3 -B -S doc/results/reference-mvp/diagnostics/glp_oracle.py
PYTHONPATH=src python3 -B -S doc/results/reference-mvp/diagnostics/glp_measure.py
PYTHONPATH=src python3 -B -S doc/results/reference-mvp/diagnostics/glp_scaling.py
```

- [glp_patterns.py](glp_patterns.py) compares each guard to enumeration of candidate output permutations. Expect 7,199 patterns.
- [glp_oracle.py](glp_oracle.py) checks fitted predictions and losses with exact sample-space projections and verifies determinant minima against all chord inequalities. Expect 348 mask–fixture cases and 120 relabelings of the five-channel example.
- [glp_measure.py](glp_measure.py) measures complete plans, component calls, traced Python allocations and cProfile counts. It can take several minutes. Numerical magnitudes and integer sizes differ from those in pretrained networks.
- [glp_scaling.py](glp_scaling.py) rotates model call order across all six permutations three times. It reports per-row time and paired ratios for 250 loops over seven inputs per block. It also measures the guards with supplied rational comparisons and counts refit calls. The final count assertions document the tested revision's implementation. Update those expectations when deliberately changing the implementation. They are separate from mathematical correctness checks.

Measure timings on an idle machine when possible. The checked-in suite uses exact arithmetic. Only wall time, profiles and traced memory are machine-dependent. The report uses the interleaved timing runs from scaling.log for its network comparison. The additional separate timing pass in measure.log is retained for transparency.

## Optional archival replay

The diagnostic kit excludes third-party experimental inputs. For replay, place reviewed, local copies of [results.json](https://github.com/kummahiih/python-lattice-filtration-equations/blob/96629a2814bd37a6c89badbc0f76d4f5658d8205/paper/neural-pruning/results.json) and [scalar.json](https://github.com/kummahiih/python-lattice-filtration-equations/blob/96629a2814bd37a6c89badbc0f76d4f5658d8205/paper/neural-pruning/scalar.json) alongside a copy of the replay script in a separate local directory. Use raw bytes from kummahiih/python-lattice-filtration-equations revision 96629a2814bd37a6c89badbc0f76d4f5658d8205. The script checks the following SHA-256 digests before JSON parsing. Neither upstream code nor a dataset loader is needed.

```text
86a7707604877a4a42fac333d955d9dfeb4f24d24ba879ef55455abf668af030  results.json
e6fadb2e85937079467d286d3c8733df2aface1b7875d82c9c7090375650b06c  scalar.json
```

```sh
# Set replay_dir to the directory holding only the two reviewed JSON inputs.
replay_dir=../glp-replay
cp doc/results/reference-mvp/diagnostics/check_mnist.py "$replay_dir/check_mnist.py"
PYTHONPATH=src python3 -B -S -P "$replay_dir/check_mnist.py"
```

The script uses recorded calibration curves to select masks and looks up historical test measurements. It does not infer a trained model's outputs. The single-budget and other challenger comparisons are exploratory. Each guard invocation compares two orders. No claim is made for optimality with more families.

## Contents and provenance

The [input manifest](glp-blobs.txt) records Git blob IDs at the tested commit, including the task descriptions used for the fixtures. The [SHA-256 manifest](SHA256SUMS) covers the diagnostics, logs and rerun instructions. It detects accidental changes. It provides no signature or independent authentication.

From the repository root on a system with sha256sum, verify the recorded files with the following command.

```sh
(cd doc/results/reference-mvp/diagnostics && sha256sum --check SHA256SUMS)
```

| Evidence | Original output |
|---|---|
| Unit tests and documentation examples | [Unit suite](logs/suite.log) · [Examples](logs/examples.log) |
| Exhaustive guard comparisons | [Patterns](logs/patterns.log) |
| Exact projections, physical narrowing and relabeling | [Oracle](logs/oracle.log) |
| MNIST replay by fold and budget | [MNIST](logs/mnist.log) |
| Planner profiles and peak traced allocations | [Measurements](logs/measure.log) |
| Paired inference, guard scaling and refit calls | [Scaling](logs/scaling.log) |
