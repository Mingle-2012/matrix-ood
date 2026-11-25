#pragma once

#include <algorithm>
#include <array>
#include <iostream>
#include <numeric>
#include <random>
#include <span>
#include <vector>

#include <Eigen/Eigenvalues>
#include <cblas.h>
#include <omp.h>

#include "ngfixlib/graph/hnsw_ngfix.h"

namespace matrix_ood {

using Id = ngfixlib::id_t;
using Index = ngfixlib::HNSW_NGFix<float>;
using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Floats = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
constexpr size_t neighbors_wanted = 10;
constexpr size_t min_leaf_size = 64;
constexpr size_t proposed_entries = 8;
constexpr std::array fit_widths{24u, 128u};

struct SearchCost {
    size_t hits = 0, scores = 0;
    double utility(double price) const { return double(hits) - price * double(scores); }
};

struct QuerySet {
    std::vector<float>& queries;
    const std::vector<Id>& exact;
    size_t dim, stride;
    float* query(size_t row) const { return queries.data() + row * dim; }
    const Id* truth(size_t row) const { return exact.data() + row * stride; }
    size_t size() const { return queries.size() / dim; }
};

size_t count_hits(const std::vector<std::pair<float, Id>>& answer, const Id* truth,
                  size_t count = neighbors_wanted) {
    return std::count_if(answer.begin(), answer.end(), [&](const auto& result) {
        return std::find(truth, truth + count, result.second) != truth + count;
    });
}

auto native(Index& graph, float* query, unsigned width, size_t& work, std::span<const Id> entries,
            size_t count = neighbors_wanted) {
    return graph.searchKnn(query, count, width, work, entries);
}

SearchCost trial(Index& graph, const QuerySet& train, std::span<const size_t> ids, unsigned width,
                 std::span<const Id> entries) {
    SearchCost cost;
    for (const auto row : ids) {
        size_t work = 0;
        const auto answer = native(graph, train.query(row), width, work, entries);
        cost.hits += count_hits(answer, train.truth(row));
        cost.scores += work + 1;
    }
    return cost;
}

Floats whiten(const QuerySet& train) {
    const int d = train.dim, n = train.size();
    const Eigen::Map<const Floats> q(train.queries.data(), n, d);
    const Eigen::RowVectorXf mean = q.colwise().mean();
    Floats moment(d, d);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, d, d, n, 1.0f / n,
                q.data(), d, q.data(), d, 0, moment.data(), d);
    moment.noalias() -= mean.transpose() * mean;
    const double ridge = moment.trace() / d;
    if (!(ridge > 0)) throw std::runtime_error("Historical queries must have nonzero variance");
    moment.diagonal().array() += ridge;
    const Eigen::SelfAdjointEigenSolver<Matrix> eig(moment.cast<double>());
    if (eig.info() != Eigen::Success || eig.eigenvalues().minCoeff() <= 0)
        throw std::runtime_error("Historical query whitening failed");
    return (eig.eigenvectors() * eig.eigenvalues().array().rsqrt().matrix().asDiagonal()
            * eig.eigenvectors().transpose()).cast<float>();
}

struct Node {
    Eigen::VectorXf direction;
    float threshold = 0;
    size_t left = 0, right = 0;
    std::array<Id, 2> entries{};
    uint8_t count = 1;

    bool leaf() const { return direction.size() == 0; }
};

struct Leaf {
    size_t node, begin, end;
};

struct Tree {
    std::vector<Node> nodes;
    std::vector<Leaf> leaves;
    std::vector<size_t> order;

    std::span<const Id> entries(const float* query, size_t& projections) const {
        const auto& leaf = nodes[descend(query, projections)];
        return {leaf.entries.data(), leaf.count};
    }

    size_t descend(const float* query, size_t& projections) const {
        size_t node = 0;
        while (!nodes[node].leaf()) {
            const auto& split = nodes[node];
            const float value = cblas_sdot(split.direction.size(), query, 1, split.direction.data(), 1);
            node = value <= split.threshold ? split.left : split.right;
            ++projections;
        }
        return node;
    }

    size_t split(const QuerySet& train, const Floats& whitening, const Floats& transformed,
                 const Floats& targets, size_t begin, size_t end) {
        const size_t id = nodes.size();
        nodes.emplace_back();
        const auto leaf = [&]() { leaves.push_back({id, begin, end}); return id; };
        if (end - begin < 2 * min_leaf_size) return leaf();
        const int d = train.dim, n = end - begin;
        Floats query_block(n, d), answer_block(n, d), cross(d, d);
        for (int i = 0; i < n; ++i) {
            query_block.row(i) = transformed.row(order[begin + i]);
            answer_block.row(i) = targets.row(order[begin + i]);
        }
        const Eigen::RowVectorXf q_mean = query_block.colwise().mean();
        const Eigen::RowVectorXf a_mean = answer_block.colwise().mean();
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, d, d, n, 1.f / n,
                    query_block.data(), d, answer_block.data(), d, 0, cross.data(), d);
        cross.noalias() -= q_mean.transpose() * a_mean;
        Eigen::Index initial;
        cross.rowwise().squaredNorm().maxCoeff(&initial);
        Eigen::VectorXf v = cross.row(initial).transpose();
        if (v.squaredNorm() < 1e-20f) return leaf();
        v.normalize();
        for (int step = 0; step < 8; ++step) {
            const Eigen::VectorXf next = cross.transpose() * (cross * v);
            v = next.normalized();
        }
        const Eigen::VectorXf direction = (whitening * (cross * v)).normalized();
        if (!direction.allFinite()) throw std::runtime_error("Non-finite routing direction");

        std::vector<std::pair<float, size_t>> projected(n);
        for (int i = 0; i < n; ++i) {
            auto q = order[begin + i];
            projected[i] = {cblas_sdot(d, train.query(q), 1, direction.data(), 1), q};
        }
        std::sort(projected.begin(), projected.end());
        auto middle = projected.begin() + n / 2;
        while (middle != projected.end() && middle[-1].first == middle->first) ++middle;
        if (middle - projected.begin() < min_leaf_size || projected.end() - middle < min_leaf_size)
            return leaf();
        const auto offset = middle - projected.begin();
        for (int i = 0; i < n; ++i) order[begin + i] = projected[i].second;
        nodes[id].direction = direction;
        nodes[id].threshold = middle[-1].first;
        const auto left = split(train, whitening, transformed, targets, begin, begin + offset);
        const auto right = split(train, whitening, transformed, targets, begin + offset, end);
        nodes[id].left = left;
        nodes[id].right = right;
        return id;
    }
};

std::vector<Id> shortlist(Index& graph, const std::vector<float>& base, const QuerySet& train,
                          std::span<const size_t> proposals) {
    const int d = train.dim, n = proposals.size();
    std::vector<Id> pool;
    pool.reserve(n * neighbors_wanted);
    for (const auto row : proposals)
        pool.insert(pool.end(), train.truth(row), train.truth(row) + neighbors_wanted);
    std::sort(pool.begin(), pool.end());
    pool.erase(std::unique(pool.begin(), pool.end()), pool.end());
    const int p = pool.size();
    Floats probes(n, d), vectors(p, d), affinity(n, p);
    for (int i = 0; i < n; ++i) {
        probes.row(i) = Eigen::Map<const Eigen::RowVectorXf>(train.query(proposals[i]), d);
        probes.row(i).normalize();
    }
    for (int j = 0; j < p; ++j)
        vectors.row(j) = Eigen::Map<const Eigen::RowVectorXf>(base.data() + size_t(pool[j]) * d, d);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, p, d, 1, probes.data(), d,
                vectors.data(), d, 0, affinity.data(), p);
    std::vector<Id> entries{Id(graph.entry_point)};
    Eigen::VectorXf covered = probes * Eigen::Map<const Eigen::VectorXf>(base.data() + graph.entry_point * d, d);
    for (size_t i = 0; i < proposed_entries; ++i) {
        float best_gain = 0;
        int best = -1;
        for (int j = 0; j < p; ++j) {
            if (pool[j] == entries.front()) continue;
            const float gain = (affinity.col(j) - covered).cwiseMax(0).sum();
            if (gain > best_gain) { best_gain = gain; best = j; }
        }
        if (best < 0) break;
        covered = covered.cwiseMax(affinity.col(best));
        entries.push_back(pool[best]);
    }
    return entries;
}

void fit_entries(Tree& tree, Index& graph, const std::vector<float>& base, const QuerySet& train) {
    std::vector<size_t> calibration(train.size());
    std::iota(calibration.begin(), calibration.end(), 0);
    std::mt19937 rng(818503);
    std::shuffle(calibration.begin(), calibration.end(), rng);
    calibration.resize(std::min<size_t>(2048, calibration.size()));
    const auto near = trial(graph, train, calibration, fit_widths.front(), {});
    const auto far = trial(graph, train, calibration, fit_widths.back(), {});
    const double price = far.hits > near.hits && far.scores > near.scores
        ? double(far.hits - near.hits) / (far.scores - near.scores) : 0;
    const auto better = [price](SearchCost a, SearchCost b) {
        const auto first = a.utility(price), second = b.utility(price);
        return first > second || (first == second && a.scores < b.scores);
    };
    openblas_set_num_threads(1);
    // Limit concurrent BLAS calls during leaf fitting.
    const int leaf_workers = std::min(omp_get_max_threads(), 32);
    #pragma omp parallel for num_threads(leaf_workers) schedule(dynamic, 1)
    for (size_t index = 0; index < tree.leaves.size(); ++index) {
        const auto& leaf = tree.leaves[index];
        auto& node = tree.nodes[leaf.node];
        auto rows = std::span<size_t>(tree.order.data() + leaf.begin, leaf.end - leaf.begin);
        std::mt19937 local(641771 + index);
        std::shuffle(rows.begin(), rows.end(), local);
        const auto proposals = rows.first(rows.size() / 2);
        const auto scoring = rows.subspan(proposals.size());
        const auto candidates = shortlist(graph, base, train, proposals);
        auto evaluate = [&](std::span<const Id> entries) {
            SearchCost value;
            for (const auto width : fit_widths) {
                const auto cost = trial(graph, train, scoring, width, entries);
                value.hits += cost.hits;
                value.scores += cost.scores;
            }
            return value;
        };
        node.entries[0] = candidates.front();
        auto best_single = evaluate(std::span(node.entries.data(), 1));
        for (const auto candidate : std::span(candidates).subspan(1)) {
            const auto cost = evaluate(std::span(&candidate, 1));
            if (better(cost, best_single)) {
                best_single = cost;
                node.entries[0] = candidate;
            }
        }
        auto best_joint = best_single;
        for (const auto candidate : candidates) {
            if (candidate == node.entries[0]) continue;
            const std::array<Id, 2> pair{node.entries[0], candidate};
            const auto cost = evaluate(pair);
            if (better(cost, best_joint)) {
                best_joint = cost;
                node.entries[1] = candidate;
                node.count = 2;
            }
        }
    }
}

Tree train_geometric_router(Index& graph, const std::vector<float>& base,
                            std::vector<float>& queries, const std::vector<int>& repair,
                            size_t stride, const std::vector<double>& factor) {
    const size_t d = graph.dim, nt = queries.size() / d;
    std::vector<Id> train_truth(nt * neighbors_wanted);
    for (size_t i = 0; i < nt; ++i)
        std::copy_n(repair.data() + i * stride, neighbors_wanted, train_truth.data() + i * neighbors_wanted);
    const QuerySet train{queries, train_truth, d, neighbors_wanted};
    const auto whitening = whiten(train);

    Tree tree;
    tree.order.resize(nt);
    std::iota(tree.order.begin(), tree.order.end(), 0);
    {
        const Eigen::Map<const Floats> data(queries.data(), nt, d);
        Floats transformed(nt, d), regions = Floats::Zero(nt, d), targets(nt, d);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nt, d, d, 1, data.data(), d,
                    whitening.data(), d, 0, transformed.data(), d);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < nt; ++i) {
            for (size_t j = 0; j < neighbors_wanted; ++j) {
                const size_t vertex = train.truth(i)[j];
                regions.row(i) += Eigen::Map<const Eigen::RowVectorXf>(base.data() + vertex * d, d);
            }
        }
        const Floats canonical = Eigen::Map<const Matrix>(factor.data(), d, d).cast<float>();
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, nt, d, d, 1, regions.data(), d,
                    canonical.data(), d, 0, targets.data(), d);
        for (size_t i = 0; i < nt; ++i) targets.row(i).normalize();
        tree.split(train, whitening, transformed, targets, 0, nt);
    }
    fit_entries(tree, graph, base, train);
    std::vector<size_t>().swap(tree.order);
    std::vector<Leaf>().swap(tree.leaves);
    return tree;
}

}  // namespace matrix_ood
