"""Desktop GLP-25 experiments. Import only in the isolated offline worker."""

from base64 import b64decode
from collections import defaultdict
from fractions import Fraction
from importlib.metadata import version
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ._minilm_bert import _moment, assemble_bert, prepare_bert
from ._minilm_offline import environment
from ._minilm_retrieval import paired_summary, retrieve
from ._minilm_site import site_fits
from ._minilm_timing import TimingRun, paired_order
from ._scifact import read_scifact
from .bert_adapter import save_bert
from .evaluation import matched_budgets
from .minilm_preflight import DATA, MODEL, QRELS, Measurement, _MAX_RSS, trial_plan
from .minilm_trial import Case, Observation, calibration_draw, cases, check_measurements


def _write(path, report):
    # A stopped run must never present itself as a complete comparison.
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _peak():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if peak > _MAX_RSS:
        raise MemoryError("worker peak RSS exceeded 6 GiB")
    return peak


def _export(model, child, validation, *, timed=False, extra=()):
    """Evaluate only stock-reloaded weights. Discard each export before the next."""
    from ._minilm_local import encode

    with TemporaryDirectory() as tmp:
        home = Path(tmp)
        root = home / "export"
        start = perf_counter()
        files = save_bert(model, root)
        elapsed = perf_counter() - start
        pins = {f.path: f.sha256 for f in files}
        for name in pins:
            (root / name).chmod(0o400)
        request = dict(pins=pins, example=validation[0], length=256, time=timed,
                       sequences=(*validation, *extra))
        if extra:
            print(f"  Computing {len(validation)} reference embeddings", flush=True)
        expected = np.stack([encode(model, ids) for ids in validation])
        limit = Measurement().timeout_seconds
        if extra:
            print(f"  Reloading and timing on CPU ({limit} s limit including encoding)", flush=True)
        try:
            proc = subprocess.run([sys.executable, "-I", "-B", str(child), str(root)],
                                  input=json.dumps(request, separators=(",", ":")).encode(),
                                  stdout=subprocess.PIPE, cwd=home, env=environment(home),
                                  timeout=limit, check=True)
        except subprocess.TimeoutExpired:
            raise TimeoutError(f"Stock reload and encoding exceeded {limit} s. "
                               "The trial is incomplete.") from None
        result = json.loads(proc.stdout)
        vectors = np.frombuffer(b64decode(result["vectors_b64"], validate=True), dtype="<f4")
        vectors = vectors.reshape(len(validation) + len(extra), expected.shape[1])
        np.testing.assert_allclose(vectors[:len(validation)], expected, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(result["embedding"], expected[0], atol=1e-5, rtol=1e-5)
        if result["parameters"] != sum(p.numel() for p in model.parameters()):
            raise ValueError("stock reload parameter count changed")
        if result["peak_rss_bytes"] > _MAX_RSS:
            raise MemoryError("stock process exceeded 6 GiB")
        trace = TimingRun(result["cold_seconds"], tuple(result["latencies"]), result["peak_rss_bytes"])
        sizes = {f.path: f.size_bytes for f in files}
        return result["parameters"], sizes, elapsed, trace, vectors[len(validation):]


def _smoke(teacher, tokenize, child, report):
    """A two-export development test with no use of SciFact or the final queries."""
    calibration = tuple(map(tokenize, (
        "A cyclist rode home before the rain started.",
        "The printer needs a new cartridge.",
        "The hikers crossed a stream below the ridge.",
        "Snow reflects more sunlight than bare soil.",
        "The library opens an hour later on Saturdays.",
        "A delivery truck turned left after the bridge.",
        "Distant stars appear to move across the night sky.",
        "Three children practiced the same passage on a piano.",
    )))
    validation = tuple(map(tokenize, ("The train arrived early.", "A small bird flew over the lake.")))
    plan = trial_plan()._replace(budgets=matched_budgets(1536, requests=(Fraction(1, 2),)))
    rows = []
    for case, count in ((Case("original", 1536), 22713216), (Case("static", 768), 19169664)):
        print(f"Testing {case.arm}, width {case.width}", flush=True)
        model, fits = prepare_bert(teacher, plan, case, calibration, validation)
        n, sizes, _, trace, _ = _export(model, child, validation)
        if n != count or (rows and sum(sizes.values()) >= sum(rows[0]["bytes"].values())):
            raise ValueError("unexpected physical model size")
        rows.append(dict(arm=case.arm, width=case.width, parameters=n, bytes=sizes,
                         reload_peak_bytes=trace.peak_rss_bytes,
                         held_out_loss_by_layer=[f.validation_loss for f in fits]))
        print(f"Reloaded {n:,} parameters, {sum(sizes.values()):,} bytes", flush=True)
    report.update(exports=rows, worker_peak_bytes=_peak())


def _fit_layers(teacher, plan, draw, validation):
    """Collect two moments per site once, then release them before the next site."""
    fits, elapsed = defaultdict(list), defaultdict(float)
    start = perf_counter()
    for i, layer in enumerate(teacher.encoder.layer):
        print(f"Calibrating teacher block {i + 1}", flush=True)
        t = perf_counter()
        h = _moment(teacher, i, draw.examples, 256)
        v = _moment(teacher, i, validation, 256)
        elapsed["moments"] += perf_counter() - t
        for arm in plan.arms:
            print(f"  Fitting {arm} at seven widths", flush=True)
            t = perf_counter()
            results = site_fits(layer.output.dense.weight.detach().numpy(), h, v, plan, arm)
            elapsed[arm] += perf_counter() - t
            for width, fit in results.items():
                fits[Case(arm, width)].append(fit)
            _peak()
        del h, v
    elapsed["total"] = perf_counter() - start
    return fits, elapsed


def _details(fit):
    return dict(calibration_loss=fit.calibration_loss, validation_loss=fit.validation_loss,
                optimized_loss=fit.optimized_loss, selection=fit.selection._asdict() if fit.selection else None,
                fallback=fit.fallback_reason, export_veto_rank=fit.export_veto_rank,
                rechecks=len(fit.rechecked_ranks), window_fallbacks=fit.window_fallbacks,
                stored_residual=fit.stored_residual, audit=fit.audit._asdict())


def _observation(case, fits, result, params, sizes, seconds):
    def losses(key):
        return sum(getattr(f, key) for f in fits)

    def counts(key):
        return sum(getattr(f.selection, key) for f in fits if f.selection)

    # Q/K/V + attention output, two attention products, FFN, pooler.
    h, length = 384, 256
    macs = 6 * (4 * length * h*h + 2 * length*length * h + 2 * length * h * case.width) + h*h
    return Observation(params, sizes["model.safetensors"], sizes["config.json"], _peak(),
                       seconds, macs, result.ndcg_at_10, result.recall_at_10,
                       losses("calibration_loss"), losses("validation_loss"),
                       losses("optimized_loss"), counts("distinct"), counts("wins"),
                       counts("accepted_wins"), tuple(f.fallback_reason for f in fits
                                                     if f.fallback_reason), True)


def _score(data, vectors):
    n = len(data.queries)
    queries = dict(zip(data.queries, vectors[:n], strict=True))
    corpus = dict(zip(data.corpus, vectors[n:], strict=True))
    return retrieve(queries, corpus, data.judgments)


def _full(teacher, data, child, report, path):
    plan = trial_plan()
    draw = calibration_draw(data, 256)
    validation = tuple(data.validation.values())
    extra = (*data.queries.values(), *data.corpus.values())
    fits, cost = _fit_layers(teacher, plan, draw, validation)
    report.update(data=DATA, judgments=QRELS, calibration_claims=len(draw.examples),
                  calibration_tokens=draw.valid_tokens, validation_claims=len(validation),
                  preparation_seconds=cost, widths={str(int(r * 100)): w
                                                    for r, w in plan.budgets.assignments},
                  results={})
    _write(path, report)
    rows, curves, timings = {}, defaultdict(dict), defaultdict(list)
    for round_index, order in enumerate(paired_order(cases(plan))):
        for j, case in enumerate(order):
            key = f"{case.arm}/{case.width}"
            print(f"Round {round_index + 1}/5, {j + 1}/{len(order)}: {key}", flush=True)
            start = perf_counter()
            model = (teacher if case.arm == "original" else
                     assemble_bert(teacher, fits[case], case.width))
            assembly = perf_counter() - start
            # Only the first fresh process scores retrieval, once per condition.
            held = validation if round_index == 0 else validation[:1]
            params, sizes, saving, trace, vectors = _export(
                model, child, held, timed=True, extra=extra if round_index == 0 else (),
            )
            del model
            timings[case].append(trace)
            if round_index == 0:
                print(f"  Scoring {len(data.queries)} queries against {len(data.corpus)} articles",
                      flush=True)
                score = _score(data, vectors)
                curves[case.arm][case.width] = score
                prep = assembly + saving
                if case.arm != "original":
                    prep += cost["moments"] + cost[case.arm]
                row = _observation(case, fits[case], score, params, sizes, prep)
                rows[case] = row
                report["results"][key] = dict(row._asdict(), layers=[_details(f) for f in fits[case]])
                print(f"nDCG@10 {row.ndcg_at_10:.6f}, recall@10 {row.recall_at_10:.6f}", flush=True)
                _write(path, report)
            del vectors

    summary = check_measurements(rows, {}, timings)
    original = summary[Case("original", 1536)]
    for case, row in rows.items():
        timing = summary[case]
        gain = original.p50_seconds - timing.p50_seconds
        item = report["results"][f"{case.arm}/{case.width}"]
        item.update(timing=timing._asdict(),
                    break_even_examples=row.preparation_seconds / gain if gain > 0 else None)
        if case.arm != "original":
            base = rows[Case("static", case.width)]
            item["delta_vs_static"] = {
                name: getattr(row, name) - getattr(base, name) for name in
                ("ndcg_at_10", "recall_at_10", "calibration_loss", "validation_loss")
            }
    report["windows_two_pass_vs"] = {
        arm: paired_summary(curves["windows_two_pass"], curves[arm])._asdict()
        for arm in ("static", "reversal_two_pass")
    }


def run(base, path, scifact, child, *, text_audit):
    from ._minilm_local import load_teacher
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    report = dict(development_only=True, complete=False, model=MODEL,
                  mode="scifact" if scifact else "smoke", python=platform.python_version(),
                  packages={k: version(k) for k in ("torch", "transformers", "numpy",
                                                     "safetensors", "tokenizers")})
    if scifact:
        report["text_audit"] = text_audit
    _write(path, report)
    teacher, tokenize = load_teacher(base / "encoder/model")
    if scifact:
        _full(teacher, read_scifact(base / "scifact", tokenize), child, report, path)
    else:
        _smoke(teacher, tokenize, child, report)
    report["complete"] = True
    _write(path, report)
