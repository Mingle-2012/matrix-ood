#!/usr/bin/env python3
"""Prepare exhaustive supervision, fit the calibration, and benchmark Matrix."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
from time import perf_counter

import faiss
import numpy as np

MOMENT_SEED = 762619
MOMENT_LIMIT = 100_000
RELATIVE_FLOOR = 1e-10
REPAIR_LABELS = 200
VECTOR_BLOCK = 16_384


def load(path, dtype="<f4"):
    path = Path(path)
    with path.open("rb") as file:
        header = file.read(8)
    if len(header) != 8:
        raise ValueError(f"Missing matrix header in {path}")
    n, d = struct.unpack("<II", header)
    if not n or not d or path.stat().st_size != 8 + n * d * np.dtype(dtype).itemsize:
        raise ValueError(f"Incorrect binary matrix size in {path}")
    return np.memmap(path, dtype=dtype, mode="r", offset=8, shape=(n, d))


def save(path, matrix, dtype):
    with Path(path).open("xb") as file:
        file.write(struct.pack("<II", *matrix.shape))
        np.asarray(matrix, dtype=dtype, order="C").tofile(file)


def copy_vectors(source, destination, cosine):
    digest = hashlib.sha256()
    with destination.open("xb") as file:
        header = struct.pack("<II", *source.shape)
        file.write(header)
        digest.update(header)
        for offset in range(0, len(source), VECTOR_BLOCK):
            block = np.array(source[offset : offset + VECTOR_BLOCK], dtype="<f4", order="C", copy=True)
            if not np.isfinite(block).all():
                raise ValueError(f"Nonfinite coordinate in {destination.name} at row {offset}")
            if cosine:
                norms = np.einsum("ij,ij->i", block, block)
                if not np.isfinite(norms).all() or (norms == 0).any():
                    raise ValueError(f"Invalid norm in {destination.name} at row {offset}")
                faiss.normalize_L2(block)
            block.tofile(file)
            digest.update(block)
    return digest.hexdigest()


def require_separate_queries(history, queries):
    historical_rows = {hashlib.blake2b(row, digest_size=16).digest() for row in history}
    for i, row in enumerate(queries):
        if hashlib.blake2b(row, digest_size=16).digest() in historical_rows:
            raise ValueError(f"Test query {i} also occurs in the historical queries")


def second_moment(vectors):
    d = vectors.shape[1]
    result = np.zeros((d, d))
    for offset in range(0, len(vectors), 2048):
        block = vectors[offset : offset + 2048].astype(float)
        result += block.T @ block
    return result / len(vectors)


def regularize(moment):
    values = np.linalg.eigvalsh(moment)
    mean = np.trace(moment) / len(moment)
    if not mean > 0:
        raise ValueError("Calibration requires nonzero second moments")
    ridge = max(0.0, RELATIVE_FLOOR * mean - values[0])
    return moment + ridge * np.eye(len(moment)), float(ridge)


def balance(base_moment, query_moment):
    """Solve S C_x S = C_q and return S, its square root, and its inverse square root."""
    left = np.linalg.cholesky(base_moment)
    right = np.linalg.cholesky(query_moment)
    _, singular, vt = np.linalg.svd(right.T @ left, full_matrices=False)
    linv = np.linalg.solve(left, np.eye(len(left)))
    metric = linv.T @ ((vt.T * singular) @ vt) @ linv
    metric = (metric + metric.T) / 2
    values, axes = np.linalg.eigh(metric)
    if values[0] <= 0:
        raise ValueError("The construction metric is not positive definite")
    factor = (axes * np.sqrt(values)) @ axes.T
    dual = (axes / np.sqrt(values)) @ axes.T
    return metric, factor, dual


def fit_calibration(base, history, directory):
    sample = np.random.default_rng(MOMENT_SEED).choice(
        len(base), min(len(base), MOMENT_LIMIT), replace=False
    )
    sample.sort()
    b, base_ridge = regularize(second_moment(base[sample]))
    q, query_ridge = regularize(second_moment(history))
    metric, factor, dual = balance(b, q)
    save(directory / "a.dbin", factor, "<f8")
    save(directory / "dual.dbin", dual, "<f8")
    return {
        "moment_rows": len(sample),
        "base_ridge": base_ridge,
        "query_ridge": query_ridge,
        "balance_residual": float(np.linalg.norm(metric @ b @ metric - q) / np.linalg.norm(q)),
        "inverse_residual": float(np.linalg.norm(factor @ dual.T - np.eye(len(factor)), ord=np.inf)),
    }


def exact_labels(index, queries, k, destination):
    boundary_ties = 0
    labels = np.empty((len(queries), k), dtype="<u4")
    for offset in range(0, len(queries), 128):
        scores, ids = index.search(queries[offset : offset + 128], k + 1)
        if (ids < 0).any():
            raise RuntimeError("Exhaustive search returned an incomplete result")
        boundary_ties += int(np.count_nonzero(scores[:, k - 1] == scores[:, k]))
        order = np.lexsort((ids, -scores), axis=1)
        labels[offset : offset + len(ids)] = np.take_along_axis(ids, order[:, :k], axis=1)
    save(destination, labels, "<u4")
    return boundary_ties


def limit(vectors, rows):
    if rows is not None and rows > len(vectors):
        raise ValueError(f"Requested {rows} vectors from a file with {len(vectors)} rows")
    return vectors[:rows]


def cpu_model():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        name, _, value = line.partition(":")
        if name.strip() == "model name":
            return value.strip()
    return platform.machine()


def prepare(args, top_k, available_cpus):
    start = perf_counter()
    base = limit(load(args.base), args.base_limit)
    history = limit(load(args.history), args.history_limit)
    queries = limit(load(args.queries), args.query_limit)
    d = base.shape[1]
    if d % 4 or history.shape[1] != d or queries.shape[1] != d:
        raise ValueError("Base, history, and test must have the same dimension, divisible by four")
    if len(base) <= REPAIR_LABELS or len(history) < 2:
        raise ValueError("Provide more than 200 base vectors and at least two historical queries")
    if args.widths and not any(top_k <= width <= len(base) for width in args.widths):
        raise ValueError("At least one width must cover the largest requested k and fit in the collection")
    args.output.mkdir(parents=True)
    inputs = args.output / "inputs"
    inputs.mkdir()
    hashes = {
        f"{name}.fbin": copy_vectors(rows, inputs / f"{name}.fbin", args.metric == "cosine")
        for name, rows in (("base", base), ("history", history), ("queries", queries))
    }
    base, history, queries = (load(inputs / name) for name in hashes)
    require_separate_queries(history, queries)
    prep_elapsed = perf_counter() - start
    start = perf_counter()
    diagnostics = fit_calibration(base, history, inputs)
    fit_elapsed = perf_counter() - start
    start = perf_counter()
    flat = faiss.IndexFlatIP(d)
    flat.add(base)
    history_ties = exact_labels(flat, history, REPAIR_LABELS, inputs / "history.ibin")
    test_ties = exact_labels(flat, queries, top_k, inputs / "truth.ibin")
    label_elapsed = perf_counter() - start
    manifest = {
        "metric": args.metric,
        "dimension": d,
        "base_rows": len(base),
        "historical_queries": len(history),
        "test_queries": len(queries),
        "truth_k": top_k,
        "repair_labels": REPAIR_LABELS,
        "moment_seed": MOMENT_SEED,
        "construction_threads": args.threads,
        "search_threads": 1,
        "search_cpu": args.cpu,
        "allowed_cpus": available_cpus,
        "cpu_model": cpu_model(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "faiss": faiss.__version__,
        "input_sha256": hashes,
        "test_truth_boundary_ties": test_ties,
        "history_truth_boundary_ties": history_ties,
        "preprocess_seconds": prep_elapsed,
        "fit_seconds": fit_elapsed,
        "exact_labels_seconds": label_elapsed,
        **diagnostics,
    }
    (args.output / "preparation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return inputs


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def widths(value):
    numbers = [positive(v) for v in value.split(",")]
    if numbers != sorted(set(numbers)):
        raise argparse.ArgumentTypeError("widths must be distinct and increasing")
    return numbers


def read_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/matrix_ood"))
    for flag in ("base", "history", "queries", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--metric", choices=("cosine", "ip"), default="cosine")
    parser.add_argument("--top-k", choices=("10", "100", "10,100"), default="10")
    for flag in ("base-limit", "history-limit", "query-limit"):
        parser.add_argument(f"--{flag}", type=positive)
    parser.add_argument("--widths", type=widths)
    parser.add_argument("--threads", type=positive, default=1)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--repeats", type=positive, default=3)
    parser.add_argument("--full-sweep", action="store_true")
    parser.add_argument("--audit", action="store_true")
    return parser.parse_args()


def main():
    args = read_args()
    binary = args.binary.resolve(strict=True)
    if not os.access(binary, os.X_OK) or not binary.is_file():
        raise ValueError(f"Not an executable file: {binary}")
    available_cpus = sorted(os.sched_getaffinity(0))
    if args.cpu is not None and args.cpu not in available_cpus:
        raise ValueError("Search CPU is outside the allowed CPU affinity")
    if args.threads > len(available_cpus):
        raise ValueError("Construction threads exceed the CPUs available to this process")
    top_k = int(args.top_k.split(",")[-1])
    faiss.omp_set_num_threads(args.threads)
    inputs = prepare(args, top_k, available_cpus)
    command = [
        str(binary), str(inputs), str(args.output / "search"),
        "--threads", str(args.threads), "--repeats", str(args.repeats), "--top-k", args.top_k,
    ]
    if args.cpu is not None:
        command += ["--cpu", str(args.cpu)]
    if args.widths:
        command += ["--widths", ",".join(map(str, args.widths))]
    if args.full_sweep:
        command.append("--full-sweep")
    if args.audit:
        command.append("--audit")
    subprocess.run(command, check=True)
    print(f"Results written to {args.output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Matrix benchmark: {error}")
