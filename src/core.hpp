// core.hpp — shared sliding-puzzle core: board, moves, random boards, MD, LC, verification.
//
// Conventions
//   * Board is n x n, cells indexed row-major 0..n*n-1.
//   * Goal: tile t (1..n*n-1) sits at cell t-1, blank (0) at the last cell.
//   * Move letters name the direction the TILE moves (speedsliding convention):
//       U = tile moves up   (blank moves down)
//       D = tile moves down (blank moves up)
//       L = tile moves left (blank moves right)
//       R = tile moves right(blank moves left)
//   * Single-tile metric (STM): every letter is one move.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sp {

inline int goal_cell(int tile, int n) { return tile == 0 ? n * n - 1 : tile - 1; }

struct Board {
    int n = 0;
    std::vector<int> cell;  // cell -> tile (0 = blank)
    std::vector<int> pos;   // tile -> cell
    int blank = 0;

    Board() = default;
    explicit Board(int n_) : n(n_), cell(n_ * n_), pos(n_ * n_) {
        for (int c = 0; c < n * n; ++c) cell[c] = (c + 1) % (n * n);
        reindex();
    }
    void reindex() {
        for (int c = 0; c < n * n; ++c) pos[cell[c]] = c;
        blank = pos[0];
    }
    bool solved() const {
        for (int c = 0; c < n * n; ++c)
            if (cell[c] != (c + 1) % (n * n)) return false;
        return true;
    }
    // Blank displacement for a tile-move letter.
    static bool delta(char m, int& dr, int& dc) {
        switch (m) {
            case 'U': dr = 1;  dc = 0;  return true;
            case 'D': dr = -1; dc = 0;  return true;
            case 'L': dr = 0;  dc = 1;  return true;
            case 'R': dr = 0;  dc = -1; return true;
        }
        return false;
    }
    bool apply(char m) {
        int dr, dc;
        if (!delta(m, dr, dc)) return false;
        int r = blank / n + dr, c = blank % n + dc;
        if (r < 0 || r >= n || c < 0 || c >= n) return false;
        int to = r * n + c, t = cell[to];
        cell[blank] = t; pos[t] = blank;
        cell[to] = 0; pos[0] = to; blank = to;
        return true;
    }
    std::string str() const {  // "1 2 3/4 5 6/7 8 0"
        std::ostringstream o;
        for (int r = 0; r < n; ++r) {
            if (r) o << '/';
            for (int c = 0; c < n; ++c) { if (c) o << ' '; o << cell[r * n + c]; }
        }
        return o.str();
    }
    static Board parse(const std::string& s) {
        std::vector<int> v; int rows = 1;
        std::string tok;
        for (char ch : s) {
            if (ch == '/') { ++rows; if (!tok.empty()) { v.push_back(std::stoi(tok)); tok.clear(); } }
            else if (ch == ' ' || ch == '\t' || ch == ',') { if (!tok.empty()) { v.push_back(std::stoi(tok)); tok.clear(); } }
            else if (ch >= '0' && ch <= '9') tok += ch;
        }
        if (!tok.empty()) v.push_back(std::stoi(tok));
        int n = rows;
        if ((int)v.size() != n * n) throw std::runtime_error("bad board: " + s);
        Board b(n); b.cell = v;
        std::vector<int> seen(n * n, 0);
        for (int t : v) { if (t < 0 || t >= n * n || seen[t]++) throw std::runtime_error("bad tiles: " + s); }
        b.reindex();
        return b;
    }
};

// Solvable iff parity(permutation incl. blank) == parity(taxicab distance of blank to its goal corner).
inline bool solvable(const Board& b) {
    int N = b.n * b.n;
    std::vector<int> p(N);
    for (int c = 0; c < N; ++c) p[c] = goal_cell(b.cell[c], b.n);  // where the piece at c belongs
    std::vector<char> vis(N, 0);
    int transpositions = 0;
    for (int i = 0; i < N; ++i) {
        if (vis[i]) continue;
        int len = 0;
        for (int j = i; !vis[j]; j = p[j]) { vis[j] = 1; ++len; }
        transpositions += len - 1;
    }
    int br = b.blank / b.n, bc = b.blank % b.n;
    int dist = (b.n - 1 - br) + (b.n - 1 - bc);
    return (transpositions & 1) == (dist & 1);
}

// Uniform random solvable board: shuffle everything, fix parity by swapping two non-blank tiles.
inline Board random_board(int n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    Board b(n);
    std::vector<int> v(n * n);
    for (int i = 0; i < n * n; ++i) v[i] = i;
    for (int i = n * n - 1; i > 0; --i) {
        std::uniform_int_distribution<int> d(0, i);
        std::swap(v[i], v[d(rng)]);
    }
    b.cell = v; b.reindex();
    if (!solvable(b)) {
        int a = -1, c = -1;
        for (int i = 0; i < n * n && c < 0; ++i)
            if (b.cell[i] != 0) { if (a < 0) a = i; else c = i; }
        std::swap(b.cell[a], b.cell[c]);
        b.reindex();
    }
    return b;
}

// Portable variant: identical output on every compiler/standard library (uses only mt19937_64, whose
// output is fixed by the C++ standard, and a plain modulo; the modulo bias is < 2^-50 for n <= 16).
// Use this for anything generated after the benchmark sets (training data, new test sets).
inline Board random_board_portable(int n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    Board b(n);
    std::vector<int> v(n * n);
    for (int i = 0; i < n * n; ++i) v[i] = i;
    for (int i = n * n - 1; i > 0; --i) std::swap(v[i], v[rng() % (uint64_t)(i + 1)]);
    b.cell = v; b.reindex();
    if (!solvable(b)) {
        int a = -1, c = -1;
        for (int i = 0; i < n * n && c < 0; ++i)
            if (b.cell[i] != 0) { if (a < 0) a = i; else c = i; }
        std::swap(b.cell[a], b.cell[c]);
        b.reindex();
    }
    return b;
}

inline int manhattan(const Board& b) {
    int n = b.n, s = 0;
    for (int c = 0; c < n * n; ++c) {
        int t = b.cell[c];
        if (!t) continue;
        int g = t - 1;
        s += std::abs(c / n - g / n) + std::abs(c % n - g % n);
    }
    return s;
}

// Admissible linear conflict (Hansson/Mayer/Yung): in each line, tiles whose goal is in that line
// but out of order; 2 * (count - longest increasing subsequence of goal coordinates).
inline int lis_len(const std::vector<int>& a) {
    std::vector<int> tails;
    for (int x : a) {
        auto it = std::lower_bound(tails.begin(), tails.end(), x);
        if (it == tails.end()) tails.push_back(x); else *it = x;
    }
    return (int)tails.size();
}
inline int linear_conflict(const Board& b) {
    int n = b.n, extra = 0;
    std::vector<int> seq;
    for (int r = 0; r < n; ++r) {
        seq.clear();
        for (int c = 0; c < n; ++c) { int t = b.cell[r * n + c]; if (t && (t - 1) / n == r) seq.push_back((t - 1) % n); }
        extra += 2 * ((int)seq.size() - lis_len(seq));
    }
    for (int c = 0; c < n; ++c) {
        seq.clear();
        for (int r = 0; r < n; ++r) { int t = b.cell[r * n + c]; if (t && (t - 1) % n == c) seq.push_back((t - 1) / n); }
        extra += 2 * ((int)seq.size() - lis_len(seq));
    }
    return extra;
}

// Replays a solution; returns true iff every move is legal and the board ends solved.
inline bool verify(const Board& start, const std::string& moves, std::string* why = nullptr) {
    Board b = start;
    for (size_t i = 0; i < moves.size(); ++i) {
        if (!b.apply(moves[i])) { if (why) *why = "illegal move at " + std::to_string(i); return false; }
    }
    if (!b.solved()) { if (why) *why = "not solved at end"; return false; }
    return true;
}

}  // namespace sp
