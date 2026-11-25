"""End-to-end ANN smoke test with separate shifted query and target distributions."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
from run import load, require_separate_queries, save


def records(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def check(binary, directory):
    rng = np.random.default_rng(325721)
    d = 32
    scales = np.linspace(0.35, 2.1, d)
    base = rng.standard_normal((2048, d)) * scales
    history = rng.standard_normal((512, d)) * scales[::-1]
    queries = rng.standard_normal((64, d)) * scales[::-1]
    history[:, :5] += 1.5
    queries[:, :5] += 1.5
    for data, name in ((base, "base"), (history, "history"), (queries, "queries")):
        save(directory / f"{name}.fbin", data, "<f4")
    output = directory / "run"
    subprocess.run(
        [
            sys.executable, str(Path(__file__).resolve().parents[1] / "scripts" / "run.py"),
            "--binary", str(binary), "--base", str(directory / "base.fbin"),
            "--history", str(directory / "history.fbin"), "--queries", str(directory / "queries.fbin"),
            "--output", str(output), "--top-k", "10,100", "--widths", "10,32,100,192",
            "--full-sweep", "--audit",
        ],
        check=True,
    )
    inputs = output / "inputs"
    manifest = json.loads((output / "preparation.json").read_text())
    assert manifest["balance_residual"] < 1e-10 and manifest["inverse_residual"] < 1e-10
    a = load(inputs / "a.dbin", "<f8")
    dual = load(inputs / "dual.dbin", "<f8")
    assert np.linalg.norm(a - np.eye(d)) > 0.5
    base = load(inputs / "base.fbin")
    history = load(inputs / "history.fbin")
    queries = load(inputs / "queries.fbin")
    np.testing.assert_allclose(
        ((queries @ dual).astype("f4") @ (base[:128] @ a).astype("f4").T),
        queries @ base[:128].T,
        atol=2e-6,
        rtol=0,
    )
    try:
        require_separate_queries(history, history[:1])
    except ValueError:
        pass
    else:
        raise AssertionError("Overlapping history and test queries were accepted")

    truth = load(inputs / "truth.ibin", "<u4")
    exhaustive = np.argsort(-(queries @ base.T), axis=1)[:, :100]
    np.testing.assert_array_equal(truth, exhaustive)

    search = output / "search"
    index = records(search / "index.csv")[0]
    assert int(index["vertices"]) == len(base) and int(index["edges"]) > len(base)
    assert int(index["entry_leaves"]) > 1
    phases = records(search / "build.csv")
    assert sum(row["phase"] == "graph_construction" for row in phases) == 1
    assert sum(row["phase"] == "entry_tree" for row in phases) == 1
    sweep = {(int(row["k"]), int(row["L"])): row for row in records(search / "sweep.csv")}
    assert set(sweep) == {(10, 10), (10, 32), (10, 100), (10, 192), (100, 100), (100, 192)}
    batches = records(search / "batches.csv")
    for (k, width), row in sweep.items():
        measurements = [item for item in batches if (int(item["k"]), int(item["L"])) == (k, width)]
        assert len(measurements) == 3
        assert float(row["qps"]) == max(float(m["qps"]) for m in measurements)
        assert float(row["ndc"]) == min(float(m["ndc"]) for m in measurements)
    assert float(sweep[(10, 192)]["recall"]) >= 0.99
    assert float(sweep[(100, 192)]["recall"]) >= 0.98

    traces = records(search / "answers.csv")
    assert len(traces) == len(queries) * len(sweep)
    for row in traces:
        k, q = int(row["k"]), int(row["query"])
        ids = tuple(map(int, row["answer_ids"].split()))
        assert len(ids) == len(set(ids)) == k
        assert all(0 <= i < len(base) for i in ids)
        assert 1 <= int(row["seed_count"]) <= 2
        assert len(set(ids) & set(truth[q, :k])) == int(row["hits"])
        assert k <= int(row["ndc"]) <= len(base)
    print("Verified calibration, exhaustive labels, one graph, entry routing and ANN results.")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="matrix-ood-test-") as directory:
        check(Path(sys.argv[1]).resolve(strict=True), Path(directory))
