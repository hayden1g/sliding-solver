// polish — shortens existing solutions by exact re-solving of windows (large-neighbourhood search).
//
// For a solution with positions s_0 .. s_L, a window (i, j) is the stretch s_i -> s_j of length
// K = j - i. Its lower bound is h(s_i, s_j) = MD + LC measured against s_j as the target (admissible
// for any target). Slack = K - h. If slack >= 2, IDA* looks for a path s_i -> s_j shorter than K,
// with a node budget; a shorter path is spliced in. Windows of several sizes are swept repeatedly
// until a sweep finds nothing or the time limit is hit. Slack-0 windows are provably optimal and skipped.
//
// Usage: polish <boards.txt> <solutions.csv> <out.csv> [time_limit_s=30] [node_budget=300000] [sizes=12,20,28,36,44]
// solutions.csv needs columns id and solution (as written by beam_baseline).
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <omp.h>
#include "core.hpp"

using namespace sp;

static const char LET[4] = {'U', 'D', 'L', 'R'};
static const int DR[4] = {1, -1, 0, 0}, DC[4] = {0, 0, 1, -1};

struct WindowSearch {
    int n, N;
    std::vector<int> cell, pos;     // current board
    std::vector<int> tr, tc;        // target row/col of each tile (from s_j)
    int md = 0, lc = 0;
    uint64_t nodes = 0, budget = 0;
    int bound = 0;
    std::vector<char> path;

    int line_lc_row(int r) const {
        int seq[32], k = 0;
        for (int c = 0; c < n; ++c) { int t = cell[r * n + c]; if (t && tr[t] == r) seq[k++] = tc[t]; }
        return 2 * (k - lis(seq, k));
    }
    int line_lc_col(int c) const {
        int seq[32], k = 0;
        for (int r = 0; r < n; ++r) { int t = cell[r * n + c]; if (t && tc[t] == c) seq[k++] = tr[t]; }
        return 2 * (k - lis(seq, k));
    }
    static int lis(const int* a, int k) {
        int tails[32], m = 0;
        for (int i = 0; i < k; ++i) {
            int lo = 0, hi = m;
            while (lo < hi) { int mid = (lo + hi) / 2; if (tails[mid] < a[i]) lo = mid + 1; else hi = mid; }
            tails[lo] = a[i]; if (lo == m) ++m;
        }
        return m;
    }
    void init(const Board& from, const Board& to) {
        n = from.n; N = n * n;
        cell = from.cell; pos = from.pos;
        tr.assign(N, 0); tc.assign(N, 0);
        for (int c = 0; c < N; ++c) { int t = to.cell[c]; tr[t] = c / n; tc[t] = c % n; }
        md = 0;
        for (int t = 1; t < N; ++t) md += std::abs(pos[t] / n - tr[t]) + std::abs(pos[t] % n - tc[t]);
        lc = 0;
        for (int i = 0; i < n; ++i) lc += line_lc_row(i) + line_lc_col(i);
    }
    int h() const { return md + lc; }
    // blank at b moves to nb (tile at nb moves into b)
    inline void move(int b, int nb) {
        int t = cell[nb];
        bool vertical = (b / n) != (nb / n);
        int before = vertical ? line_lc_row(b / n) + line_lc_row(nb / n) : line_lc_col(b % n) + line_lc_col(nb % n);
        md -= std::abs(nb / n - tr[t]) + std::abs(nb % n - tc[t]);
        cell[b] = t; cell[nb] = 0; pos[t] = b; pos[0] = nb;
        md += std::abs(b / n - tr[t]) + std::abs(b % n - tc[t]);
        int after = vertical ? line_lc_row(b / n) + line_lc_row(nb / n) : line_lc_col(b % n) + line_lc_col(nb % n);
        lc += after - before;
    }
    // returns -1 found, -2 budget exhausted, else next bound
    int dfs(int g, int prev) {
        if (++nodes > budget) return -2;
        int hh = h(), f = g + hh;
        if (f > bound) return f;
        if (md == 0 && pos[0] == target_blank) return -1;
        int b = pos[0], best = 1 << 30;
        for (int k = 0; k < 4; ++k) {
            int r = b / n + DR[k], c = b % n + DC[k];
            if (r < 0 || r >= n || c < 0 || c >= n) continue;
            int nb = r * n + c;
            if (nb == prev) continue;
            move(b, nb);
            path[g] = LET[k];
            int res = dfs(g + 1, b);
            move(nb, b);
            if (res == -1 || res == -2) return res;
            best = std::min(best, res);
        }
        return best;
    }
    int target_blank = 0;
    // shortest path shorter than `limit` within budget; returns its moves or "" if none found
    bool solve(const Board& from, const Board& to, int limit, uint64_t node_budget, std::string& out) {
        init(from, to);
        target_blank = to.blank;
        budget = node_budget; nodes = 0;
        path.assign(limit + 2, 0);
        bound = h();
        while (bound < limit) {
            int r = dfs(0, -1);
            if (r == -1) { out.assign(path.begin(), path.begin() + bound); return true; }  // caller replays and trims
            if (r == -2 || r >= limit) return false;
            bound = r;
        }
        return false;
    }
};

static int window_lb(const Board& a, const Board& b) {
    WindowSearch w; w.init(a, b); return w.h();
}

struct Stats { int windows = 0, searched = 0, improved = 0, saved = 0, passes = 0; uint64_t nodes = 0; };

static std::string polish_one(const Board& start, std::string sol, double tlimit, uint64_t budget,
                              const std::vector<int>& sizes, Stats& st) {
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    bool improved_any = true;
    while (improved_any && elapsed() < tlimit) {
        improved_any = false; ++st.passes;
        for (int K : sizes) {
            // positions along the current solution
            std::vector<Board> S; S.reserve(sol.size() + 1);
            Board b = start; S.push_back(b);
            for (char m : sol) { b.apply(m); S.push_back(b); }
            int L = (int)sol.size();
            int stride = std::max(1, K / 3);
            std::string out;
            for (int i = 0; i + 2 <= L && elapsed() < tlimit; i += stride) {
                int j = std::min(L, i + K), len = j - i;
                ++st.windows;
                int lb = window_lb(S[i], S[j]);
                if (len - lb < 2) continue;
                ++st.searched;
                WindowSearch w;
                // found path length = bound at success; replay to measure
                if (w.solve(S[i], S[j], len, budget, out)) {
                    // trim: the recorded path array holds bound chars; replay until target reached
                    Board x = S[i]; int m = 0;
                    while (m < (int)out.size() && x.cell != S[j].cell) x.apply(out[m++]);
                    if (x.cell != S[j].cell) { st.nodes += w.nodes; continue; }
                    out.resize(m);
                    if (m < len) {
                        sol = sol.substr(0, i) + out + sol.substr(j);
                        st.improved++; st.saved += len - m; improved_any = true;
                        // rebuild positions from i onward
                        S.resize(i + 1);
                        Board y = S[i];
                        for (size_t q = i; q < sol.size(); ++q) { y.apply(sol[q]); S.push_back(y); }
                        L = (int)sol.size();
                    }
                }
                st.nodes += w.nodes;
            }
        }
    }
    return sol;
}

int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "usage: polish <boards.txt> <solutions.csv> <out.csv> [time_s] [budget] [sizes]\n"; return 1; }
    double tlimit = argc > 4 ? std::atof(argv[4]) : 30;
    uint64_t budget = argc > 5 ? std::stoull(argv[5]) : 300000;
    std::vector<int> sizes = {12, 20, 28, 36, 44};
    if (argc > 6) { sizes.clear(); std::stringstream ss(argv[6]); std::string t; while (std::getline(ss, t, ',')) sizes.push_back(std::stoi(t)); }

    std::vector<Board> boards; std::string line;
    { std::ifstream in(argv[1]); while (std::getline(in, line)) if (!line.empty()) boards.push_back(Board::parse(line)); }
    // read solutions csv: header then id,...,solution (solution = last column)
    std::map<int, std::string> sols;
    {
        std::ifstream in(argv[2]); std::getline(in, line);
        std::vector<std::string> hdr; { std::stringstream ss(line); std::string c; while (std::getline(ss, c, ',')) hdr.push_back(c); }
        int idc = -1, solc = -1;
        for (size_t i = 0; i < hdr.size(); ++i) { if (hdr[i] == "id") idc = i; if (hdr[i] == "solution") solc = i; }
        while (std::getline(in, line)) {
            std::vector<std::string> f; std::stringstream ss(line); std::string c;
            while (std::getline(ss, c, ',')) f.push_back(c);
            if ((int)f.size() <= std::max(idc, solc)) continue;
            int id = std::stoi(f[idc]);
            if (!f[solc].empty() && verify(boards[id], f[solc])) sols[id] = f[solc];
        }
    }
    std::vector<int> ids; for (auto& kv : sols) ids.push_back(kv.first);
    std::vector<std::string> out(ids.size()); std::vector<Stats> st(ids.size()); std::vector<double> secs(ids.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < (int)ids.size(); ++k) {
        auto t0 = std::chrono::steady_clock::now();
        out[k] = polish_one(boards[ids[k]], sols[ids[k]], tlimit, budget, sizes, st[k]);
        secs[k] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
#pragma omp critical
        std::fprintf(stderr, "#%d %zu -> %zu (saved %d in %d splices, %d passes, %d/%d windows searched, %llu nodes, %.1fs)\n", ids[k],
                     sols[ids[k]].size(), out[k].size(), st[k].saved, st[k].improved, st[k].passes, st[k].searched, st[k].windows, (unsigned long long)st[k].nodes, secs[k]);
    }
    std::ofstream o(argv[3]);
    o << "id,before,moves,md,md_lc,seconds,valid,solution\n";
    int bad = 0;
    for (size_t k = 0; k < ids.size(); ++k) {
        const Board& b = boards[ids[k]];
        bool ok = verify(b, out[k]);
        if (!ok) ++bad;
        o << ids[k] << "," << sols[ids[k]].size() << "," << out[k].size() << "," << manhattan(b) << ","
          << manhattan(b) + linear_conflict(b) << "," << secs[k] << "," << ok << "," << out[k] << "\n";
    }
    std::fprintf(stderr, "invalid: %d\n", bad);
    return bad ? 2 : 0;
}
