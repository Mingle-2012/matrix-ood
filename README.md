# Matrix

Matrix is a graph index for out-of-distribution approximate nearest neighbor search. In a cross-modal workload, the indexed vectors can represent images or videos while queries represent text in the same embedding space. Matrix uses historical queries to improve the graph and learn where to start each search.

This artifact implements the single-graph version. It fits a factor $A$, constructs one graph on calibrated base vectors, repairs that graph with historical queries, and trains one entry tree on the final graph. The graph constructor, repair routines, and FP32 search come from [NGFix](third_party/ngfix/README.md).

## Build and test

The reference environment is x86-64 Ubuntu 22.04 with GCC 11.4, CMake 3.22, Eigen 3.4, OpenBLAS 0.3.20, and Python 3.10. The build uses OpenMP. Run CMake on the machine that will evaluate the index so its native build can use the CPU's instruction sets. The reference machine has AMD EPYC 9654 processors and uses the AVX-512 inner product kernel. The build also supports a scalar kernel on x86-64 machines without AVX-512. Pass `-DMATRIX_NATIVE=OFF` to build a portable executable.

```sh
sudo apt-get install -y build-essential cmake pkg-config libeigen3-dev libopenblas-dev python3-venv
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$VIRTUAL_ENV/bin/python"
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

The test uses a deterministic synthetic workload with 2,048 targets and separate historical and test query sets. It checks the calibration equations, verifies the exhaustive labels independently, and checks Recall@10, Recall@100, entry routing, and distance counts. A successful run reports one passing test. Once the dependencies are installed, the test runs offline.

## Reproduce a WebVid run

The example uses the public [WebVid CLIP vectors distributed with RoarGraph](https://zenodo.org/records/11090378). The download script takes deterministic prefixes of the base, historical text, and test text files. By default it downloads about 18 MB in total for 8,192 base vectors, 512 historical queries, and 128 test queries. Matrix computes exact neighbors for the selected base vectors.

```sh
python scripts/fetch_webvid.py data/webvid-small
OPENBLAS_NUM_THREADS=1 python scripts/run.py \
  --base data/webvid-small/base.fbin \
  --history data/webvid-small/history.fbin \
  --queries data/webvid-small/queries.fbin \
  --output results/webvid-small \
  --threads 1 --top-k 10,100
```

On the reference machine, a single-threaded construction gave Recall@10 of 0.9922 at `L=128` and Recall@100 of 0.9989 at `L=400` on this subset. Use the full custom sweep below to measure both of those points.

For the full 2,505,000-vector collection with 25,000 history and 2,048 test queries, select the rows below and rerun the same command with the new input and output directories. Use `--threads 128` on a host with at least 128 available logical CPUs for the paper's construction setting. Budget disk space for the downloaded and normalized base vectors and RAM for exhaustive search and graph construction.

```sh
python scripts/fetch_webvid.py data/webvid-full \
  --base-rows 2505000 --history-rows 25000 --query-rows 2048
```

For other collections, supply three separate `.fbin` files containing the base vectors, historical queries, and held-out test queries. Each file starts with two little-endian uint32 values for row count and dimension, followed by the row-major FP32 vectors. All three dimensions must match and be divisible by four. The base must contain at least 201 vectors. In the default `cosine` mode, the runner normalizes the input vectors before computing inner products. Choose `--metric ip` for raw maximum inner product search. The runner checks for vector overlap between historical and test queries. Use the same input cohorts and normalization when repeating a measurement.

The runner takes the highest QPS and lowest NDC from three runs per width. Use `--cpu N` to place the search thread on a particular allowed CPU. Search sweeps proceed in ascending order of width, beginning at or above the requested retrieval depth and stopping after the first point with recall strictly above 0.99. Use `--widths 10,24,32,64,100,128,200,400 --full-sweep` to request all valid widths in this list. When both retrieval depths are requested, both sweeps use the same graph.

## Read the results

`scripts/run.py` creates a new output directory. In that directory, `preparation.json` records input fingerprints, query counts, hardware, normalization, and the time for calibration and exact labels. The `inputs/` directory contains the normalized or raw vectors, exhaustive neighbor IDs, and the fitted factors. To reuse those inputs, run `build/matrix_ood INPUTS NEW_OUTPUT` with the depth and width options from `build/matrix_ood --help`.

Under `search/`, the following files describe the Matrix run.

| File | Contents |
| --- | --- |
| `sweep.csv` | Recall, QPS, and NDC at each measured depth and width |
| `batches.csv` | All individual timing repeats |
| `build.csv` | Time for coordinate transforms, construction, repair, serving layout, and entry tree training |
| `index.csv` | Edge count, topology fingerprint, entry tree leaves, and index metadata bytes |

Recall is the mean fraction of exact top-$k$ IDs recovered. QPS measures single-threaded search and includes entry selection. NDC counts the inner products between the test query and base vectors, including entry vertices. The reported metadata size sums the allocated adjacency, locks, node records, flags, and entry tree. It excludes the base vector coordinates and reports per-worker visited flags separately. The fitted factors are used during construction. The graph lives in memory for the duration of the benchmark.

The `--audit` option adds per-query result IDs, entries, distance counts, and the trained tree. Use it for correctness checks. For throughput measurements, use the default timing mode. Construction and repair are parallel when multiple threads are requested, so ordered graph fingerprints can vary between builds. Use one construction thread when comparing the graph structure or per-query results.

## Implementation

1. **Fit the geometry.** The code estimates uncentered second moments $C_x$ and $C_q$ using up to 100,000 base vectors and the historical queries. It solves $S C_x S = C_q$ and takes $A=S^{1/2}$. The transformed coordinates $x A$ and $q A^{-T}$ preserve the input inner product.
2. **Construct and repair the graph.** NGFix's bottom-layer insertion builds the graph once using $x A$. For each historical query, NGFix and RFix repair the graph using $q A^{-T}$ and exact neighbor IDs from the original score. The graph keeps those edges when its vector payload is restored to the original coordinates.
3. **Train the entry tree.** Query splits use the directions that relate whitened historical queries to the calibrated regions of their true neighbors. Each leaf uses half its queries to propose entry vertices and half to evaluate them on the repaired graph. The leaf stores one or two entries based on recall and search work at two widths.
4. **Search.** Each query descends the tree in its original coordinates. The selected entries initialize one shared candidate queue, which searches with FP32 inner products on the original vectors.

The construction degree is $M=16$, the repair capacity is 48, and the insertion width is 500. Repairs use 200 exact neighbors per historical query. The entry tree uses a minimum of 64 queries per child, training widths of 24 and 128, and up to 2,048 historical queries to estimate the cost of an extra distance computation. The two evaluation depths share the same offline settings.

The [source license](LICENSE) and [NGFix license](third_party/ngfix/LICENSE) are included. The WebVid vectors are distributed by the dataset provider. The [PVLDB reproducibility guidance](https://www.vldb.org/pvldb/reproducibility) describes artifact submission and evaluation.
