// opt4 — exact (optimal, STM) 4x4 solver: IDA* with additive 6-6-3 pattern databases,
// maxed with the same databases applied to the main-diagonal transpose of the board.
//
// Usage: opt4 <boards.txt> <out.csv> [pdb_dir]
// PDBs are built once (~1 min) and cached in pdb_dir (default: ./pdb).
//
// Additive PDB (Korf & Felner 2002): for a group of tiles, the minimum number of moves OF THOSE TILES
// needed to bring them home; other tiles move for free. Groups are disjoint and each move moves one
// tile, so the sum over groups is admissible.
#include <array>
#include <chrono>
#include <cstdio>
#include <deque>
#include <fstream>
#include <iostream>
#include <filesystem>
#include "core.hpp"

using namespace sp;
static const int N = 16;

static inline uint32_t popcount32(uint32_t x) {  // portable (MSVC has no __builtin_popcount)
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    return (((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24;
}

struct PDB {
    std::vector<int> tiles;          // tile ids in this group
    std::vector<uint8_t> table;      // indexed by rank of the group's tile positions
    int k = 0;

    // rank of an ordered selection of distinct cells (positions of p[0..m-1]) out of 16
    static uint32_t rank(const int* p, int m) {
        uint32_t idx = 0, used = 0;
        for (int i = 0; i < m; ++i) {
            uint32_t below = popcount32(used & ((1u << p[i]) - 1));
            idx = idx * (N - i) + (p[i] - below);
            used |= 1u << p[i];
        }
        return idx;
    }
    static void unrank(uint32_t idx, int m, int* p) {
        int digit[16];
        for (int i = m - 1; i >= 0; --i) { digit[i] = idx % (N - i); idx /= (N - i); }
        uint32_t used = 0;
        for (int i = 0; i < m; ++i) {
            int d = digit[i], c = 0;
            for (;; ++c) { if (used & (1u << c)) continue; if (d-- == 0) break; }
            p[i] = c; used |= 1u << c;
        }
    }
    static uint64_t count(int m) { uint64_t s = 1; for (int i = 0; i < m; ++i) s *= (N - i); return s; }

    void build() {
        k = (int)tiles.size();
        int m = k + 1;  // group tiles + blank
        uint64_t S = count(m);
        std::vector<uint8_t> dist(S, 255);
        std::deque<uint32_t> dq;
        int p[16];
        for (int i = 0; i < k; ++i) p[i] = tiles[i] - 1;
        p[k] = 15;
        uint32_t s0 = rank(p, m);
        dist[s0] = 0; dq.push_back(s0);
        const int dr[4] = {1, -1, 0, 0}, dc[4] = {0, 0, 1, -1};
        while (!dq.empty()) {
            uint32_t s = dq.front(); dq.pop_front();
            uint8_t d = dist[s];
            unrank(s, m, p);
            int occ[16]; for (int i = 0; i < 16; ++i) occ[i] = -1;
            for (int i = 0; i < k; ++i) occ[p[i]] = i;
            int b = p[k], br = b / 4, bc = b % 4;
            for (int dir = 0; dir < 4; ++dir) {
                int r = br + dr[dir], c = bc + dc[dir];
                if (r < 0 || r > 3 || c < 0 || c > 3) continue;
                int nb = r * 4 + c, j = occ[nb];
                int q[16]; for (int i = 0; i <= k; ++i) q[i] = p[i];
                q[k] = nb;
                uint8_t nd = d;
                if (j >= 0) { q[j] = b; nd = d + 1; }
                uint32_t t = rank(q, m);
                if (nd < dist[t]) {
                    dist[t] = nd;
                    if (nd == d) dq.push_front(t); else dq.push_back(t);
                }
            }
        }
        // collapse over blank position
        table.assign(count(k), 255);
        for (uint64_t s = 0; s < S; ++s) {
            unrank((uint32_t)s, m, p);
            uint32_t t = rank(p, k);
            if (dist[s] < table[t]) table[t] = dist[s];
        }
    }
    bool load(const std::string& f) {
        std::ifstream in(f, std::ios::binary);
        if (!in) return false;
        table.resize(count(tiles.size())); k = tiles.size();
        in.read((char*)table.data(), table.size());
        return (size_t)in.gcount() == table.size();
    }
    void save(const std::string& f) const {
        std::ofstream o(f, std::ios::binary);
        o.write((const char*)table.data(), table.size());
    }
};

// Groups for goal with blank bottom-right: left half of rows 0-2, right half of rows 0-2, bottom row.
static const std::vector<std::vector<int>> GROUPS = {{1, 2, 5, 6, 9, 10}, {3, 4, 7, 8, 11, 12}, {13, 14, 15}};

static std::vector<PDB> pdbs(3);
static int grp_of[16], idx_in_grp[16];
static int tr_cell[16], tr_tile[16];   // transpose maps

struct Search {
    int cell[16], pos[16];      // board
    int tpos[16];               // positions in the transposed board, indexed by transposed tile id
    int hv[3], ht[3];           // per-group heuristic values, normal and transposed
    char path[128];
    uint64_t nodes = 0;
    int bound = 0;

    int group_val(int g, const int* P) const {
        int p[8]; const auto& T = pdbs[g].tiles;
        for (size_t i = 0; i < T.size(); ++i) p[i] = P[T[i]];
        return pdbs[g].table[PDB::rank(p, (int)T.size())];
    }
    int h() const { return std::max(hv[0] + hv[1] + hv[2], ht[0] + ht[1] + ht[2]); }

    void init(const Board& b) {
        for (int c = 0; c < 16; ++c) { cell[c] = b.cell[c]; pos[b.cell[c]] = c; }
        for (int t = 1; t < 16; ++t) tpos[tr_tile[t]] = tr_cell[pos[t]];
        for (int g = 0; g < 3; ++g) { hv[g] = group_val(g, pos); ht[g] = group_val(g, tpos); }
    }
    // move tile at cell `from` into blank cell `to`
    inline void do_move(int from, int to) {
        int t = cell[from];
        cell[to] = t; cell[from] = 0; pos[t] = to; pos[0] = from;
        tpos[tr_tile[t]] = tr_cell[to];
        int g = grp_of[t]; hv[g] = group_val(g, pos);
        int gt = grp_of[tr_tile[t]]; ht[gt] = group_val(gt, tpos);
    }
    // returns next bound candidate, or -1 if solved
    int dfs(int g, int prev_blank) {
        ++nodes;
        int hh = h();
        int f = g + hh;
        if (f > bound) return f;
        if (hh == 0) return -1;
        int b = pos[0], br = b >> 2, bc = b & 3, best = 1 << 30;
        static const int dr[4] = {1, -1, 0, 0}, dc[4] = {0, 0, 1, -1};
        static const char L[4] = {'U', 'D', 'L', 'R'};  // tile-move letter for blank moving dr,dc
        for (int d = 0; d < 4; ++d) {
            int r = br + dr[d], c = bc + dc[d];
            if (r < 0 || r > 3 || c < 0 || c > 3) continue;
            int nb = r * 4 + c;
            if (nb == prev_blank) continue;
            int sv[3] = {hv[0], hv[1], hv[2]}, st[3] = {ht[0], ht[1], ht[2]};
            do_move(nb, b);
            path[g] = L[d];
            int res = dfs(g + 1, b);
            if (res == -1) return -1;
            do_move(b, nb);
            hv[0] = sv[0]; hv[1] = sv[1]; hv[2] = sv[2]; ht[0] = st[0]; ht[1] = st[1]; ht[2] = st[2];
            best = std::min(best, res);
        }
        return best;
    }
    std::string solve(const Board& b) {
        init(b);
        bound = h();
        nodes = 0;
        for (;;) {
            int r = dfs(0, -1);
            if (r == -1) return std::string(path, path + bound_len());
            bound = r;
        }
    }
    int bound_len() { // length of found path = number of moves until h == 0 along path
        Board b(4);
        for (int c = 0; c < 16; ++c) b.cell[c] = start_cell[c];
        b.reindex();
        int i = 0;
        while (!b.solved()) b.apply(path[i++]);
        return i;
    }
    int start_cell[16];
};

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: opt4 <boards.txt> <out.csv> [pdb_dir]\n"; return 1; }
    std::string pdb_dir = argc > 3 ? argv[3] : "pdb";
    std::filesystem::create_directories(pdb_dir);
    for (int g = 0; g < 3; ++g) {
        pdbs[g].tiles = GROUPS[g];
        for (size_t i = 0; i < GROUPS[g].size(); ++i) { grp_of[GROUPS[g][i]] = g; idx_in_grp[GROUPS[g][i]] = i; }
        std::string f = pdb_dir + "/pdb4_g" + std::to_string(g) + ".bin";
        if (!pdbs[g].load(f)) {
            auto t0 = std::chrono::steady_clock::now();
            pdbs[g].build();
            pdbs[g].save(f);
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "built PDB group %d (%zu entries) in %.1fs\n", g, pdbs[g].table.size(), s);
        }
    }
    for (int c = 0; c < 16; ++c) tr_cell[c] = (c % 4) * 4 + c / 4;
    tr_tile[0] = 0;
    for (int t = 1; t < 16; ++t) tr_tile[t] = tr_cell[t - 1] + 1;

    std::ifstream in(argv[1]);
    std::ofstream out(argv[2]);
    out << "id,optimal,md,md_lc,h0,nodes,seconds,solution\n";
    std::string line; int id = 0; double tot = 0, totlen = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        Board b = Board::parse(line);
        Search S;
        for (int c = 0; c < 16; ++c) S.start_cell[c] = b.cell[c];
        auto t0 = std::chrono::steady_clock::now();
        S.init(b); int h0 = S.h();
        std::string sol = S.solve(b);
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::string why;
        if (!verify(b, sol, &why)) { std::fprintf(stderr, "VERIFY FAILED board %d: %s\n", id, why.c_str()); return 2; }
        int md = manhattan(b), lc = linear_conflict(b);
        if (md + lc > (int)sol.size()) { std::fprintf(stderr, "MD+LC exceeds optimal on %d!\n", id); return 3; }
        out << id << "," << sol.size() << "," << md << "," << md + lc << "," << h0 << "," << S.nodes << "," << s << "," << sol << "\n";
        tot += s; totlen += sol.size();
        std::fprintf(stderr, "#%d optimal %zu (MD %d, h0 %d) %.2fs %llu nodes\n", id, sol.size(), md, h0, s, (unsigned long long)S.nodes);
        ++id;
    }
    std::fprintf(stderr, "%d boards, mean optimal %.2f, total %.1fs\n", id, totlen / id, tot);
}
