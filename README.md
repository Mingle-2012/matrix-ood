# Matrix

Matrix is a graph-based index for out-of-distribution (OOD) approximate nearest neighbor search (ANNS). For example, base vectors may represent images or videos, while queries represent text in the same embedding space.

In our method, we fit a factor $A$, build a single graph on the transformed base vectors, and use historical queries to repair the graph and train a tree for entry selection. The graph construction, repair, and search framework are based on [NGFix](third_party/ngfix/README.md).

## Build and test

We build this repository with x86-64 Ubuntu 22.04 with GCC 11.4, CMake 3.22, Eigen 3.4, OpenBLAS 0.3.20, and Python 3.10. The build uses OpenMP.

Build Matrix on the machine that will run the benchmark so that the compiler can use the available CPU instructions. The reference machine has AMD EPYC 9654 processors and uses AVX-512 for inner products. A scalar kernel is also available for x86-64 machines without AVX-512. Pass `-DMATRIX_NATIVE=OFF` to build a portable executable.

```sh
sudo apt-get install -y build-essential cmake pkg-config libeigen3-dev libopenblas-dev python3-venv
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$VIRTUAL_ENV/bin/python"
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

The test uses 2,048 synthetic base vectors and separate sets of historical and test queries. It checks the calibration equations, exact neighbor IDs, Recall@10, Recall@100, entry selection, and distance counts.

## Reproduce a WebVid run

This example uses the public [WebVid CLIP vectors distributed with RoarGraph](https://zenodo.org/records/11090378). The download script reads the first specified number of vectors from each data file. By default, it downloads about 18 MB of data, including 8,192 base vectors, 512 historical queries, and 128 test queries. Matrix computes exact neighbors within the selected base vectors.

```sh
python scripts/fetch_webvid.py data/webvid-small
OPENBLAS_NUM_THREADS=1 python scripts/run.py \
  --base data/webvid-small/base.fbin \
  --history data/webvid-small/history.fbin \
  --queries data/webvid-small/queries.fbin \
  --output results/webvid-small \
  --threads 1 --top-k 10,100
```

On our server, with one construction thread, Matrix achieved Recall@10 of 0.9922 at `L=128` and Recall@100 of 0.9989 at `L=400`. Use the full search sweep described below to measure both points.

To run the full collection of 2,505,000 base vectors with 25,000 historical queries and 2,048 test queries, download the data using the following command.

```sh
python scripts/fetch_webvid.py data/webvid-full \
  --base-rows 2505000 --history-rows 25000 --query-rows 2048
```

Run the same benchmark command with the new input and output directories. The paper uses `--threads 128` for construction on a machine with at least 128 available logical CPUs. Make sure there is enough disk space for the downloaded and normalized vectors, and enough RAM for exact search and graph construction.

For other datasets, provide three separate `.fbin` files containing base vectors, historical queries, and test queries. Each file begins with two little-endian uint32 values that specify the number of vectors and their dimension, followed by FP32 vectors stored in row order. All three files must have the same dimension, which must be divisible by four. The base must contain at least 201 vectors.

The default `cosine` mode normalizes the input vectors before computing inner products. Use `--metric ip` for maximum inner product search without normalization. The runner checks whether the historical and test query sets contain any common vectors. Use the same data and normalization settings when comparing results.

For each search width, the runner reports the highest QPS and lowest NDC from three runs. Use `--cpu N` to bind the search thread to a specific available CPU.

For each requested retrieval depth $k$, the runner tests search widths in ascending order, starting with the smallest width that is at least $k$. It stops after the first point with recall above 0.99. Use `--widths 10,24,32,64,100,128,200,400 --full-sweep` to measure all valid widths in the list. When both retrieval depths are requested, they use the same graph.

## Read the results

`scripts/run.py` creates a new output directory. The file `preparation.json` records input fingerprints, query counts, hardware information, normalization settings, and the time spent on calibration and exact search.

The `inputs/` directory contains the prepared vectors, exact neighbor IDs, and fitted factors. To reuse these inputs, run `build/matrix_ood INPUTS NEW_OUTPUT`. Run `build/matrix_ood --help` for the available retrieval depths and search width options.

The `search/` directory contains the following files.

| File | Contents |
| --- | --- |
| `sweep.csv` | Recall, QPS, and NDC for each retrieval depth and search width |
| `batches.csv` | Results of all timing runs |
| `build.csv` | Time spent on coordinate transforms, graph construction, repair, search layout preparation, and entry tree training |
| `index.csv` | Number of edges, graph fingerprint, number of entry tree leaves, and index metadata size |

Recall is the average fraction of exact top-$k$ neighbors returned by the search. QPS is measured using one search thread and includes the time for entry selection. NDC counts inner products between the query and base vectors, including the entry vertices.

The reported metadata size includes the memory allocated for adjacency lists, locks, node records, flags, and the entry tree. It excludes the base vectors. Visited flags for each search worker are reported separately. The fitted factors are used during construction. The graph is kept in memory throughout the benchmark.

Use `--audit` to save the result IDs, entry vertices, and distance counts for each query, along with the trained entry tree. Use the default mode for throughput measurements.

Graph construction and repair run in parallel when multiple threads are requested. The ordered graph fingerprint may therefore differ between runs. Use one construction thread when comparing graph structures or individual query results.

## Implementation

1. **Fit the factor.** Estimate the uncentered second moments $C_x$ and $C_q$ from up to 100,000 base vectors and the historical queries, respectively. Solve $S C_x S = C_q$ and set $A = S^{1/2}$. Transforming base vectors to $xA$ and queries to $qA^{-T}$ preserves their original inner products.

2. **Build and repair the graph.** Build the graph on $xA$ using the bottom layer insertion routine from NGFix. For each historical query, apply NGFix and RFix using the transformed query $qA^{-T}$ and its exact neighbors computed from the original vectors. After repair, restore the original base vectors without changing the graph edges.

3. **Train the entry tree.** Choose split directions based on the relationship between whitened historical queries and the regions containing their exact neighbors in the calibrated space. At each leaf, use half of the queries to select candidate entry vertices and the other half to evaluate them on the repaired graph. Keep one or two entry vertices based on recall and search cost at two search widths.

4. **Search the graph.** Traverse the entry tree using the original query coordinates. Add the selected entry vertices to a shared candidate queue and search the graph using FP32 inner products on the original base vectors.

The graph uses a construction degree of $M=16$, a repair capacity of 48, and an insertion width of 500. Repair uses 200 exact neighbors per historical query.

The entry tree requires at least 64 queries per child and uses search widths of 24 and 128 during training. Up to 2,048 historical queries are used to estimate the cost of an additional distance computation. Recall@10 and Recall@100 use the same construction and training settings.

## License

See [LICENSE](LICENSE) for the Matrix license and [third_party/ngfix/LICENSE](third_party/ngfix/LICENSE) for the NGFix license. The WebVid vectors are distributed by the dataset provider.
**If you incorporate any GPL-3.0-licensed code from this repository into a derivative work and distribute it, you must make the corresponding source code available under the GNU General Public License v3.0 (GPL-3.0).**
