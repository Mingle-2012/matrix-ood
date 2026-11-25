#include "binary.hpp"
#include "entry_tree.hpp"

#include <charconv>
#include <chrono>
#include <iomanip>
#include <optional>
#include <sched.h>
#include <sstream>
#include <string_view>

namespace matrix_ood {
namespace {

using Clock = std::chrono::steady_clock;
constexpr unsigned graph_degree = 16;
constexpr unsigned repair_capacity = 48;
constexpr unsigned construction_width = 500;
constexpr size_t refresh_interval = 100'000;
constexpr size_t repair_label_count = 200;

struct Options {
    fs::path inputs, output;
    unsigned threads = 1;
    unsigned repeats = 3;
    std::optional<unsigned> cpu;
    std::vector<unsigned> depths{10};
    std::vector<unsigned> widths{10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 100, 128,
                                 160, 200, 256, 320, 400, 500, 640, 800, 1000, 1280, 1600, 2000};
    bool full_sweep = false;
    bool audit = false;
};

constexpr std::string_view usage =
    "Usage: matrix_ood INPUTS OUTPUT [--threads N] [--repeats N] [--cpu CPU]\n"
    "                  [--top-k 10,100] [--widths L1,L2,...] [--full-sweep] [--audit]\n";

unsigned integer(std::string_view value) {
    unsigned number = 0;
    const auto [last, error] = std::from_chars(value.data(), value.data() + value.size(), number);
    if (error != std::errc{} || last != value.data() + value.size())
        throw std::invalid_argument("Invalid integer " + std::string(value));
    return number;
}

std::vector<unsigned> integers(std::string_view value) {
    std::vector<unsigned> numbers;
    for (;;) {
        const auto comma = value.find(',');
        numbers.push_back(integer(value.substr(0, comma)));
        if (comma == value.npos) break;
        value.remove_prefix(comma + 1);
    }
    if (!std::ranges::is_sorted(numbers) || std::ranges::adjacent_find(numbers) != numbers.end())
        throw std::invalid_argument("Comma-separated values must be strictly increasing");
    return numbers;
}

Options parse(int argc, char** argv) {
    if (argc < 3) throw std::invalid_argument("Input and output directories are required");
    Options options;
    options.inputs = argv[1];
    options.output = argv[2];
    for (int i = 3; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--full-sweep") {
            options.full_sweep = true;
            continue;
        }
        if (flag == "--audit") {
            options.audit = true;
            continue;
        }
        if (++i == argc) throw std::invalid_argument("Missing value for " + std::string(flag));
        const std::string_view value = argv[i];
        if (flag == "--threads") options.threads = integer(value);
        else if (flag == "--repeats") options.repeats = integer(value);
        else if (flag == "--cpu") options.cpu = integer(value);
        else if (flag == "--top-k") options.depths = integers(value);
        else if (flag == "--widths") options.widths = integers(value);
        else throw std::invalid_argument("Unknown option " + std::string(flag));
    }
    if (!options.threads || options.threads > std::numeric_limits<int>::max() || !options.repeats ||
        (options.cpu && *options.cpu >= CPU_SETSIZE) ||
        std::ranges::any_of(options.depths, [](auto k) { return k != 10 && k != 100; }) ||
        options.widths.front() == 0 || options.widths.back() < options.depths.back())
        throw std::invalid_argument("Invalid thread count, CPU, repeats, retrieval depth or search width");
    return options;
}

template <class T>
void check_labels(const Vectors<T>& labels, uint32_t rows, uint32_t cols, uint32_t base_rows) {
    if (labels.rows != rows || labels.cols != cols)
        throw std::invalid_argument("Truth has the wrong number of rows or neighbors");
    std::vector<Id> sorted(cols);
    for (size_t q = 0; q < rows; ++q) {
        std::copy_n(labels.values.data() + q * cols, cols, sorted.begin());
        std::ranges::sort(sorted);
        if (sorted.back() >= base_rows || std::ranges::adjacent_find(sorted) != sorted.end())
            throw std::invalid_argument("Truth rows must contain distinct valid base IDs");
    }
}

std::vector<float> transform(const Vectors<float>& input, const Vectors<double>& factor) {
    const auto d = input.cols;
    constexpr size_t rows_per_block = 8192;
    const size_t entries = std::min<size_t>(input.rows, rows_per_block) * d;
    std::vector<float> result(input.values.size());
    std::vector<double> block(entries), product(entries);
    for (size_t lo = 0; lo < input.values.size(); lo += entries) {
        const auto count = std::min(entries, input.values.size() - lo);
        std::copy_n(input.values.begin() + lo, count, block.begin());
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, count / d, d, d, 1,
                    block.data(), d, factor.values.data(), d, 0, product.data(), d);
        std::copy_n(product.begin(), count, result.begin() + lo);
        for (size_t j = lo; j < lo + count; ++j)
            if (!std::isfinite(result[j])) throw std::runtime_error("Calibration overflowed FP32");
    }
    return result;
}

void insert_all(Index& graph, std::vector<float>& calibrated) {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < graph.max_elements; ++i)
        graph.vecdata[i * graph.size_per_element] = 0;
    graph.InsertPoint(0, construction_width, calibrated.data());
    // Complete each block before the stock centroid entry refresh reads its rows.
    for (size_t start = 1; start < graph.max_elements;) {
        const size_t end = std::min(graph.max_elements, (start / refresh_interval + 1) * refresh_interval);
        #pragma omp parallel for schedule(dynamic)
        for (size_t i = start; i < end; ++i)
            graph.InsertPoint(i, construction_width, calibrated.data() + i * graph.dim);
        if (end % refresh_interval == 0) graph.SetEntryPoint();
        start = end;
    }
}

void repair(Index& graph, std::vector<float>& dual, Vectors<int>& labels) {
    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < labels.rows; ++i) {
        auto* query = dual.data() + i * graph.dim;
        auto* truth = labels.values.data() + i * labels.cols;
        graph.NGFix(query, truth, 100, 100);
        graph.NGFix(query, truth, 10, 10);
        graph.RFix(query, truth, 10);
    }
}

void use_original_coordinates(Index& graph, Vectors<float>& base) {
    #pragma omp parallel for schedule(static)
    for (Id i = 0; i < graph.n; ++i) {
        const auto [ids, count, first] = graph.getNeighbors(i);
        std::vector<std::pair<float, Id>> row(count);
        for (int j = 0; j < count; ++j) row[j].second = ids[first + j];
        graph.Graph[i].delete_node();
        graph.Graph[i].replace_base_graph_neighbors(row);
        graph.SetData(i, base.values.data() + size_t(i) * base.cols);
    }
    graph.visited_list_pool_ = std::make_shared<ngfixlib::VisitedListPool>(1, graph.n);
}

void write_index_summary(Index& graph, const Tree& tree, const fs::path& dir) {
    uint64_t hash = 14695981039346656037ULL;
    const auto append = [&](uint32_t word) { hash = (hash ^ word) * 1099511628211ULL; };
    append(graph.entry_point);
    append(graph.n.load());
    size_t adjacency_bytes = 0, links = 0;
    for (Id i = 0; i < graph.n; ++i) {
        auto [ids, count, first] = graph.getNeighbors(i);
        links += count;
        adjacency_bytes += (1 + ngfixlib::GET_CAPACITY(reinterpret_cast<uint8_t*>(ids))) * sizeof(Id);
        append(count);
        for (int j = 0; j < count; ++j) append(ids[first + j]);
    }
    size_t tree_bytes = sizeof(Tree) + tree.nodes.capacity() * sizeof(Node);
    for (const auto& node : tree.nodes) tree_bytes += node.direction.size() * sizeof(float);
    const auto metadata = adjacency_bytes + tree_bytes + graph.nodeLockBytes() + graph.max_elements
                          + graph.Graph.capacity() * sizeof(ngfixlib::node)
                          + sizeof(Index) + 2 * sizeof(ngfixlib::IPSpace_float);
    std::ofstream out(dir / "index.csv");
    out << "vertices,edges,default_entry,graph_fingerprint,entry_leaves,metadata_bytes,visited_bytes_per_worker\n"
        << graph.n << ',' << links << ',' << graph.entry_point << ',' << hash << ','
        << std::ranges::count_if(tree.nodes, &Node::leaf) << ',' << metadata << ','
        << graph.n * sizeof(ngfixlib::vl_type) << '\n';
    out.close();
    if (!out) throw std::runtime_error("Could not write index summary");
}

void write_tree_audit(const Tree& tree, uint32_t dim, const fs::path& dir) {
    std::ofstream csv(dir / "router-nodes.csv"), weights(dir / "router-weights.fbin", std::ios::binary);
    csv << std::setprecision(9) << "node,left,right,threshold,weight_row,seed1,seed2,seed_count\n";
    const uint32_t shape[]{uint32_t(tree.nodes.size() - std::ranges::count_if(tree.nodes, &Node::leaf)), dim};
    weights.write(reinterpret_cast<const char*>(shape), sizeof(shape));
    uint32_t row = 0;
    for (size_t i = 0; i < tree.nodes.size(); ++i) {
        const auto& node = tree.nodes[i];
        if (node.leaf()) {
            csv << i << ",-1,-1,0,-1," << node.entries[0] << ',' << node.entries[1]
                << ',' << unsigned(node.count) << '\n';
        } else {
            csv << i << ',' << node.left << ',' << node.right << ',' << node.threshold
                << ',' << row++ << ",0,0,0\n";
            weights.write(reinterpret_cast<const char*>(node.direction.data()), sizeof(float) * dim);
        }
    }
    csv.close();
    weights.close();
    if (!csv || !weights) throw std::runtime_error("Could not write entry tree audit");
}

void benchmark(Index& graph, const Tree& tree, const QuerySet& test, const Options& options) {
    omp_set_num_threads(1);
    if (options.cpu) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(*options.cpu, &set);
        if (sched_setaffinity(0, sizeof(set), &set))
            throw std::runtime_error("Search CPU is unavailable to this process");
    }
    std::ofstream batches(options.output / "batches.csv"), summary(options.output / "sweep.csv"), audit;
    batches << std::setprecision(10) << "k,L,repeat,queries,recall,qps,ndc,seconds\n";
    summary << std::setprecision(10) << "k,L,queries,recall,qps,ndc\n";
    if (options.audit) {
        audit.open(options.output / "answers.csv");
        audit << "k,L,query,hits,ndc,route_projections,seed1,seed2,seed_count,answer_ids\n";
    }
    std::vector<size_t> order(test.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(917623);
    for (const auto k : options.depths) {
        for (const auto width : options.widths) {
            if (width < k || width > graph.n) continue;
            double best_qps = 0, best_ndc = std::numeric_limits<double>::infinity(), recall = 0;
            for (unsigned repeat = 0; repeat < options.repeats; ++repeat) {
                std::shuffle(order.begin(), order.end(), rng);
                double elapsed = 0;
                size_t hits = 0, distances = 0;
                for (const auto q : order) {
                    size_t projections = 0, work = 0;
                    const auto start = Clock::now();
                    const auto seeds = tree.entries(test.query(q), projections);
                    const auto answer = native(graph, test.query(q), width, work, seeds, k);
                    elapsed += std::chrono::duration<double>(Clock::now() - start).count();
                    const auto found = count_hits(answer, test.truth(q), k);
                    hits += found;
                    distances += work + 1;
                    if (options.audit && repeat == 0) {
                        audit << k << ',' << width << ',' << q << ',' << found << ',' << work + 1
                              << ',' << projections << ',' << seeds.front() << ','
                              << (seeds.size() == 2 ? seeds.back() : 0) << ',' << seeds.size() << ',';
                        const char* separator = "";
                        for (const auto& [distance, id] : answer) {
                            audit << separator << id;
                            separator = " ";
                        }
                        audit << '\n';
                    }
                }
                recall = double(hits) / (test.size() * k);
                const auto qps = test.size() / elapsed;
                const auto ndc = double(distances) / test.size();
                best_qps = std::max(best_qps, qps);
                best_ndc = std::min(best_ndc, ndc);
                batches << k << ',' << width << ',' << repeat << ',' << test.size() << ','
                        << recall << ',' << qps << ',' << ndc << ',' << elapsed << '\n';
            }
            summary << k << ',' << width << ',' << test.size() << ',' << recall << ','
                    << best_qps << ',' << best_ndc << '\n';
            std::cout << "Recall@" << k << "  L=" << width << "  " << std::fixed << std::setprecision(4)
                      << recall << "  " << std::setprecision(1) << best_qps << " QPS  "
                      << best_ndc << " NDC" << std::endl;
            batches.flush();
            summary.flush();
            if (!batches || !summary) throw std::runtime_error("Could not write benchmark results");
            if (!options.full_sweep && recall > 0.99) break;
        }
    }
    if (options.audit) {
        audit.close();
        if (!audit) throw std::runtime_error("Could not write answer audit");
    }
}

void run(const Options& options) {
    const auto& dir = options.inputs;
    auto base = read_vectors<float>(dir / "base.fbin");
    auto history = read_vectors<float>(dir / "history.fbin");
    auto labels = read_vectors<int>(dir / "history.ibin");
    auto queries = read_vectors<float>(dir / "queries.fbin");
    auto truth = read_vectors<Id>(dir / "truth.ibin");
    const auto factor = read_vectors<double>(dir / "a.dbin");
    const auto dual = read_vectors<double>(dir / "dual.dbin");
    const auto d = base.cols;
    if (base.rows <= repair_label_count || base.rows > std::numeric_limits<int>::max() ||
        d % 4 || d > std::numeric_limits<int>::max() || history.rows < 2 ||
        history.rows > std::numeric_limits<int>::max() ||
        history.cols != d || queries.cols != d ||
        factor.rows != d || factor.cols != d || dual.rows != d || dual.cols != d)
        throw std::invalid_argument("Input vectors and factors have incompatible shapes");
    const auto first_width = std::ranges::lower_bound(options.widths, options.depths.back());
    if (*first_width > base.rows) throw std::invalid_argument("No valid width for the requested depth");
    check_labels(labels, history.rows, repair_label_count, base.rows);
    check_labels(truth, queries.rows, options.depths.back(), base.rows);
    if (!fs::create_directory(options.output))
        throw std::runtime_error("Output directory already exists");

    omp_set_dynamic(0);
    omp_set_num_threads(options.threads);
    openblas_set_num_threads(std::min(options.threads, 8u));
    Eigen::setNbThreads(1);
    std::ofstream phases(options.output / "build.csv");
    phases << std::setprecision(10) << "phase,seconds\n";
    const auto start = Clock::now();
    auto previous = start;
    const auto phase = [&](const char* name) {
        const auto now = Clock::now();
        phases << name << ',' << std::chrono::duration<double>(now - previous).count() << '\n';
        previous = now;
    };

    auto graph = [&] {
        auto calibrated = transform(base, factor);
        auto transformed_queries = transform(history, dual);
        phase("coordinates");
        auto index = std::make_unique<Index>(d, base.rows, graph_degree, repair_capacity);
        insert_all(*index, calibrated);
        phase("graph_construction");
        repair(*index, transformed_queries, labels);
        phase("query_repair");
        return index;
    }();
    use_original_coordinates(*graph, base);
    phase("serving_layout");
    const auto tree = train_geometric_router(*graph, base.values, history.values,
                                             labels.values, labels.cols, factor.values);
    phase("entry_tree");
    phases << "total," << std::chrono::duration<double>(previous - start).count() << '\n';
    phases.close();
    if (!phases) throw std::runtime_error("Could not write construction timings");

    write_index_summary(*graph, tree, options.output);
    if (options.audit) write_tree_audit(tree, d, options.output);
    std::vector<float>().swap(base.values);
    std::vector<float>().swap(history.values);
    std::vector<int>().swap(labels.values);
    benchmark(*graph, tree, QuerySet{queries.values, truth.values, d, truth.cols}, options);
}

}  // namespace
}  // namespace matrix_ood

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << matrix_ood::usage;
        return 0;
    }
    try {
        matrix_ood::run(matrix_ood::parse(argc, argv));
        return 0;
    } catch (const std::invalid_argument& problem) {
        std::cerr << problem.what() << '\n' << matrix_ood::usage;
        return 2;
    } catch (const std::exception& problem) {
        std::cerr << "Matrix: " << problem.what() << '\n';
        return 1;
    }
}
