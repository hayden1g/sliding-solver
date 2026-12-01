// beam_baseline — layered beam search baseline (STM): squared Manhattan distance + cycle penalties +
// linear-conflict terms, backward endings table, lossy seen-filter.
// Scoring and search structure adapted from daanbe's sliding-puzzle solver (JS port: https://github.com/dphdmn/daanbotjs).
//
// Scoring (lower is better):
//   sum over tiles of d^2
//   + cycle penalties for tiles at distance 1-2 whose goal-chain closes: 2-cycle +3, 3-cycle +2, 4..6-cycle +2
//   + LC^2 + 4*LC, where LC = linear-conflict count (2 per tile that is not a running max
//     among tiles already in their goal row/column)
// Search: layered beam (all states in a layer have the same move count), width W, global seen-filter,
// plus a backward BFS "endings" table of all states within K moves of solved; a beam state that hits
// the table is spliced into a full solution. Keeps searching until no shorter solution is possible.
// Differences from the original JS: endings table keeps all depths <= K (the original keeps depth K
// only); seen-filter is a lossy hash table instead of an exact set with periodic cleanup; ties broken
// by hash.
//
// Usage: beam_baseline <boards.txt> <out.csv> [W=10000] [K=14] [first=0] [count=all]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <unordered_map>
#include <omp.h>
#include "core.hpp"

using namespace sp;

static const int C2 = 3, C3 = 2, CL = 2, CF = 4;

struct Ctx {
    int n, N;
    std::vector<uint64_t> zob;   // zob[cell*N + tile]
    std::vector<int> grow, gcol; // goal row/col per cell index
    std::vector<int8_t> dist;    // dist[cell*N + tile] manhattan (tile 0 -> 0)
    std::unordered_map<uint64_t, uint8_t> endings;

    explicit Ctx(int n_) : n(n_), N(n_ * n_) {
        std::mt19937_64 rng(0xC0FFEE + n);
        zob.resize(N * N);
        for (auto& z : zob) z = rng();
        grow.resize(N); gcol.resize(N);
        for (int c = 0; c < N; ++c) { grow[c] = c / n; gcol[c] = c % n; }
        dist.assign(N * N, 0);
        for (int c = 0; c < N; ++c)
            for (int t = 1; t < N; ++t) dist[c * N + t] = std::abs(c / n - (t - 1) / n) + std::abs(c % n - (t - 1) % n);
    }
    inline int goalc(int t) const { return t == 0 ? -1 : t - 1; }
    inline int md1(int a, int b) const { return std::abs(a / n - b / n) + std::abs(a % n - b % n); }
};

// ---------- scoring pieces on a raw cell array ----------
static inline int cycle_term(const Ctx& X, const uint8_t* cell, int x) {
    int v = cell[x];
    if (!v) return 0;
    int ch = X.dist[x * X.N + v];
    if (ch != 1 && ch != 2) return 0;
    int g1 = v - 1, t1 = cell[g1], g2 = X.goalc(t1);
    if (g2 == x) return C2;
    if (ch != 1 || g2 < 0 || X.md1(g1, g2) != 1) return 0;
    int t2 = cell[g2], g3 = X.goalc(t2);
    if (g3 == x) return C3;
    if (g3 < 0 || X.md1(g2, g3) != 1) return 0;
    int t3 = cell[g3], g4 = X.goalc(t3);
    if (g4 == x) return CL;
    if (g4 < 0 || X.md1(g3, g4) != 1) return 0;
    int t4 = cell[g4], g5 = X.goalc(t4);
    if (g5 == x) return CL;
    if (g5 < 0 || X.md1(g4, g5) != 1) return 0;
    int t5 = cell[g5], g6 = X.goalc(t5);
    if (g6 == x) return CL;
    return 0;
}
static inline int row_lc(const Ctx& X, const uint8_t* cell, int r) {
    int mx = -1, k = 0, n = X.n;
    for (int c = 0; c < n; ++c) { int t = cell[r * n + c]; if (t && (t - 1) / n == r) { if (t > mx) mx = t; else k += 2; } }
    return k;
}
static inline int col_lc(const Ctx& X, const uint8_t* cell, int c) {
    int mx = -1, k = 0, n = X.n;
    for (int r = 0; r < n; ++r) { int t = cell[r * n + c]; if (t && (t - 1) % n == c) { if (t > mx) mx = t; else k += 2; } }
    return k;
}

struct Stats { int64_t sumsq; int md, lc, cyc; uint64_t h; };

static inline int64_t score(const Stats& s) { return s.sumsq + s.cyc + (int64_t)s.lc * s.lc + (int64_t)CF * s.lc; }

static Stats full_stats(const Ctx& X, const uint8_t* cell) {
    Stats s{0, 0, 0, 0, 0};
    for (int c = 0; c < X.N; ++c) {
        int t = cell[c];
        s.h ^= X.zob[c * X.N + t];
        if (!t) continue;
        int d = X.dist[c * X.N + t];
        s.md += d; s.sumsq += d * d;
        s.cyc += cycle_term(X, cell, c);
    }
    for (int i = 0; i < X.n; ++i) s.lc += row_lc(X, cell, i) + col_lc(X, cell, i);
    return s;
}

// cells whose cycle_term may read cell y: y itself and up to 6 predecessors (cell holding tile y+1, ...)
static inline int preds(const Ctx& X, const uint8_t* cell, const int* posOf, int y, int* out, int m) {
    int k = 0;
    out[k++] = y;
    int cur = y;
    for (int i = 0; i < 6 && k < m; ++i) {
        if (cur >= X.N - 1) break;              // tile with goal N-1 is the blank: chain stops
        int p = posOf[cur + 1];
        out[k++] = p; cur = p;
    }
    return k;
}

// Apply blank move blank->to on child cells (already a copy of parent) and update stats incrementally.
static void apply_inc(const Ctx& X, uint8_t* cell, int* posOf, int blank, int to, Stats& s) {
    int n = X.n, N = X.N, t = cell[to];
    int aff[32], na = 0;
    auto add = [&](int x) { for (int i = 0; i < na; ++i) if (aff[i] == x) return; aff[na++] = x; };
    // Cycle terms that can change: cells whose goal-chain reads `blank` or `to`, before or after the move.
    int tmp[8];
    int k = preds(X, cell, posOf, blank, tmp, 8); for (int i = 0; i < k; ++i) add(tmp[i]);
    k = preds(X, cell, posOf, to, tmp, 8); for (int i = 0; i < k; ++i) add(tmp[i]);
    bool vertical = (to / n) != (blank / n);
    // A horizontal move keeps row order, so only the two columns change (and vice versa).
    int l_before = vertical ? row_lc(X, cell, blank / n) + row_lc(X, cell, to / n)
                            : col_lc(X, cell, blank % n) + col_lc(X, cell, to % n);
    int d0 = X.dist[to * N + t], d1 = X.dist[blank * N + t];
    s.h ^= X.zob[to * N + t] ^ X.zob[blank * N + t] ^ X.zob[blank * N + 0] ^ X.zob[to * N + 0];
    cell[blank] = t; cell[to] = 0; posOf[t] = blank; posOf[0] = to;          // move
    s.md += d1 - d0; s.sumsq += d1 * d1 - d0 * d0;
    int l_after = vertical ? row_lc(X, cell, blank / n) + row_lc(X, cell, to / n)
                           : col_lc(X, cell, blank % n) + col_lc(X, cell, to % n);
    s.lc += l_after - l_before;
    k = preds(X, cell, posOf, blank, tmp, 8); for (int i = 0; i < k; ++i) add(tmp[i]);
    k = preds(X, cell, posOf, to, tmp, 8); for (int i = 0; i < k; ++i) add(tmp[i]);
    // Exact delta over the union of affected cells: post-move sum minus pre-move sum.
    int post = 0; for (int i = 0; i < na; ++i) post += cycle_term(X, cell, aff[i]);
    cell[to] = t; cell[blank] = 0; posOf[t] = to; posOf[0] = blank;          // undo
    int pre = 0; for (int i = 0; i < na; ++i) pre += cycle_term(X, cell, aff[i]);
    cell[blank] = t; cell[to] = 0; posOf[t] = blank; posOf[0] = to;          // redo
    s.cyc += post - pre;
}

static void build_endings(Ctx& X, int K) {
    X.endings.clear();
    int N = X.N;
    std::vector<uint8_t> g(N);
    for (int c = 0; c < N; ++c) g[c] = (c + 1) % N;
    uint64_t h0 = full_stats(X, g.data()).h;
    X.endings[h0] = 0;
    struct E { std::vector<uint8_t> cell; int blank, prev; uint64_t h; };
    std::vector<E> frontier{{g, N - 1, -1, h0}};
    for (int d = 1; d <= K; ++d) {
        std::vector<E> next;
        for (auto& e : frontier) {
            int b = e.blank, br = b / X.n, bc = b % X.n;
            const int dr[4] = {1, -1, 0, 0}, dc[4] = {0, 0, 1, -1};
            for (int k = 0; k < 4; ++k) {
                int r = br + dr[k], c = bc + dc[k];
                if (r < 0 || r >= X.n || c < 0 || c >= X.n) continue;
                int to = r * X.n + c;
                if (to == e.prev) continue;
                int t = e.cell[to];
                uint64_t h = e.h ^ X.zob[to * N + t] ^ X.zob[b * N + t] ^ X.zob[b * N] ^ X.zob[to * N];
                if (X.endings.count(h)) continue;
                X.endings[h] = (uint8_t)d;
                E f{e.cell, to, b, h};
                f.cell[b] = t; f.cell[to] = 0;
                next.push_back(std::move(f));
            }
        }
        frontier.swap(next);
    }
}

static const char LET[4] = {'U', 'D', 'L', 'R'};
static const int DR[4] = {1, -1, 0, 0}, DC[4] = {0, 0, 1, -1};

// finish from a board inside the endings table by walking downhill
static std::string finish(const Ctx& X, Board b) {
    std::string s;
    for (;;) {
        std::vector<uint8_t> c(b.cell.begin(), b.cell.end());
        uint64_t h = full_stats(X, c.data()).h;
        auto it = X.endings.find(h);
        if (it == X.endings.end()) return "?";
        if (it->second == 0) return s;
        bool moved = false;
        for (int k = 0; k < 4 && !moved; ++k) {
            Board t = b;
            if (!t.apply(LET[k])) continue;
            std::vector<uint8_t> tc(t.cell.begin(), t.cell.end());
            auto jt = X.endings.find(full_stats(X, tc.data()).h);
            if (jt != X.endings.end() && jt->second + 1 == it->second) { b = t; s += LET[k]; moved = true; }
        }
        if (!moved) return "?";
    }
}

struct Result { std::string sol; double secs; };

static Result beam_solve(const Ctx& X, const Board& start, size_t W, std::vector<uint64_t>& seen) {
    auto t0 = std::chrono::steady_clock::now();
    int N = X.N, n = X.n;
    std::fill(seen.begin(), seen.end(), 0);
    const uint64_t mask = seen.size() - 1;

    std::vector<uint8_t> cur(N), nxt;
    std::vector<int> curPos(N), nxtPos;
    for (int c = 0; c < N; ++c) cur[c] = start.cell[c];
    for (int c = 0; c < N; ++c) curPos[cur[c]] = c;
    std::vector<Stats> curS{full_stats(X, cur.data())}, nxtS;
    std::vector<int8_t> curPrevBlank{-1};
    std::vector<int> curPrevB{-1}, nxtPrevB;
    std::vector<std::vector<std::pair<uint32_t, uint8_t>>> layers;  // per layer: (parent idx, move)
    layers.push_back({{0u, 255}});

    int best_len = 1 << 30; int best_layer = -1; uint32_t best_idx = 0; std::string best_tail;
    auto it0 = X.endings.find(curS[0].h);
    if (it0 != X.endings.end()) { best_len = it0->second; best_layer = 0; best_idx = 0; }

    std::vector<uint32_t> par; std::vector<uint8_t> mv; std::vector<uint32_t> order;
    for (int g = 0; g + 1 < best_len && g < 50 * N; ++g) {
        size_t m = curS.size();
        nxt.resize(m * 4 * N); nxtPos.resize(m * 4 * N); nxtS.clear(); nxtPrevB.clear(); par.clear(); mv.clear();
        for (size_t i = 0; i < m; ++i) {
            const uint8_t* pc = &cur[i * N];
            const int* pp = &curPos[i * N];
            int b = pp[0], br = b / n, bc = b % n;
            for (int k = 0; k < 4; ++k) {
                int r = br + DR[k], c = bc + DC[k];
                if (r < 0 || r >= n || c < 0 || c >= n) continue;
                int to = r * n + c;
                if (to == curPrevB[i]) continue;
                size_t j = nxtS.size();
                uint8_t* cc = &nxt[j * N]; int* cp = &nxtPos[j * N];
                std::copy(pc, pc + N, cc); std::copy(pp, pp + N, cp);
                Stats s = curS[i];
                apply_inc(X, cc, cp, b, to, s);
                uint64_t& slot = seen[s.h & mask];
                if (slot == s.h) continue;
                slot = s.h;
                auto e = X.endings.find(s.h);
                if (e != X.endings.end() && g + 1 + e->second < best_len) {
                    best_len = g + 1 + e->second; best_layer = g; best_idx = (uint32_t)i;
                    best_tail.assign(1, LET[k]);
                }
                nxtS.push_back(s); nxtPrevB.push_back(b); par.push_back((uint32_t)i); mv.push_back((uint8_t)k);
            }
        }
        size_t c = nxtS.size();
        if (c == 0) break;
        order.resize(c);
        for (size_t i = 0; i < c; ++i) order[i] = (uint32_t)i;
        auto less = [&](uint32_t a, uint32_t b) {
            int64_t sa = score(nxtS[a]), sb = score(nxtS[b]);
            return sa != sb ? sa < sb : nxtS[a].h < nxtS[b].h;
        };
        if (c > W) { std::nth_element(order.begin(), order.begin() + W, order.end(), less); order.resize(W); }
        std::sort(order.begin(), order.end(), less);  // fixed order -> identical results on every compiler
        size_t k = order.size();
        std::vector<uint8_t> nc(k * N); std::vector<int> np(k * N); std::vector<Stats> ns(k); std::vector<int> nb(k);
        std::vector<std::pair<uint32_t, uint8_t>> lay(k);
        for (size_t i = 0; i < k; ++i) {
            uint32_t o = order[i];
            std::copy(&nxt[o * N], &nxt[o * N] + N, &nc[i * N]);
            std::copy(&nxtPos[o * N], &nxtPos[o * N] + N, &np[i * N]);
            ns[i] = nxtS[o]; nb[i] = nxtPrevB[o];
            lay[i] = {par[o], mv[o]};
        }
        cur.swap(nc); curPos.swap(np); curS.swap(ns); curPrevB.swap(nb);
        layers.push_back(std::move(lay));
    }
    Result R;
    R.secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (best_layer < 0) { R.sol = ""; return R; }
    // reconstruct prefix up to best_layer, then the hit move, then the ending
    std::string pre;
    uint32_t idx = best_idx;
    for (int L = best_layer; L >= 1; --L) { auto pr = layers[L][idx]; pre += LET[pr.second]; idx = pr.first; }
    std::reverse(pre.begin(), pre.end());
    pre += best_tail;
    Board b = start;
    for (char ch : pre) b.apply(ch);
    R.sol = pre + finish(X, b);
    return R;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: beam_baseline <boards.txt> <out.csv> [W] [K] [first] [count]\n"; return 1; }
    size_t W = argc > 3 ? std::stoul(argv[3]) : 10000;
    int K = argc > 4 ? std::atoi(argv[4]) : 14;
    int first = argc > 5 ? std::atoi(argv[5]) : 0;
    int count = argc > 6 ? std::atoi(argv[6]) : 1 << 30;
    std::ifstream in(argv[1]);
    std::vector<Board> boards; std::string line;
    while (std::getline(in, line)) if (!line.empty()) boards.push_back(Board::parse(line));
    int last = std::min((int)boards.size(), first + count);
    int n = boards[0].n;
    Ctx X(n);
    if (getenv("BEAM_CHECK")) {  // incremental-vs-full consistency test on a 20k-move random walk
        std::vector<uint8_t> c(boards[0].cell.begin(), boards[0].cell.end());
        std::vector<int> p(X.N); for (int i = 0; i < X.N; ++i) p[c[i]] = i;
        Stats s = full_stats(X, c.data());
        std::mt19937 rng(1); int bad = 0;
        for (int step = 0; step < 20000; ++step) {
            int b = p[0], k = rng() % 4, r = b / n + DR[k], cc = b % n + DC[k];
            if (r < 0 || r >= n || cc < 0 || cc >= n) continue;
            apply_inc(X, c.data(), p.data(), b, r * n + cc, s);
            Stats f = full_stats(X, c.data());
            if (f.sumsq != s.sumsq || f.md != s.md || f.lc != s.lc || f.cyc != s.cyc || f.h != s.h) ++bad;
        }
        std::fprintf(stderr, "incremental check: %d mismatches\n", bad);
        return bad ? 4 : 0;
    }
    auto t0 = std::chrono::steady_clock::now();
    build_endings(X, K);
    std::fprintf(stderr, "%dx%d endings: %zu states within %d moves (%.1fs)\n", n, n, X.endings.size(), K,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::vector<Result> res(last);
    int threads = omp_get_max_threads();
    std::vector<std::vector<uint64_t>> seen(threads, std::vector<uint64_t>(1u << 23));
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = first; i < last; ++i) {
        res[i] = beam_solve(X, boards[i], W, seen[omp_get_thread_num()]);
#pragma omp critical
        std::fprintf(stderr, "#%d %zu moves (MD %d) %.2fs\n", i, res[i].sol.size(), manhattan(boards[i]), res[i].secs);
    }
    std::ofstream out(argv[2]);
    out << "id,moves,md,md_lc,seconds,valid,solution\n";
    int bad = 0;
    for (int i = first; i < last; ++i) {
        std::string why;
        bool ok = !res[i].sol.empty() && verify(boards[i], res[i].sol, &why);
        if (!ok) { ++bad; std::fprintf(stderr, "INVALID #%d: %s\n", i, why.c_str()); }
        out << i << "," << res[i].sol.size() << "," << manhattan(boards[i]) << ","
            << manhattan(boards[i]) + linear_conflict(boards[i]) << "," << res[i].secs << "," << ok << "," << res[i].sol << "\n";
    }
    std::fprintf(stderr, "invalid solutions: %d\n", bad);
    return bad ? 2 : 0;
}
