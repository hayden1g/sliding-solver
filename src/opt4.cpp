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
#include "core.hpp"

using namespace sp;
#include "pdb4.hpp"

using namespace pdb4;

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: opt4 <boards.txt> <out.csv> [pdb_dir]\n"; return 1; }
    std::string pdb_dir = argc > 3 ? argv[3] : "pdb";
    init_pdb4(pdb_dir);

    std::ifstream in(argv[1]);
    std::ofstream out(argv[2]);
    out << "id,optimal,md,md_lc,h0,nodes,seconds,solution\n";
    std::string line; int id = 0; double tot = 0, totlen = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        Board b = Board::parse(line);
        auto t0 = std::chrono::steady_clock::now();
        uint64_t nodes = 0; int h0 = 0;
        std::string sol = solve4(b, &nodes, &h0);
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::string why;
        if (!verify(b, sol, &why)) { std::fprintf(stderr, "VERIFY FAILED board %d: %s\n", id, why.c_str()); return 2; }
        int md = manhattan(b), lc = linear_conflict(b);
        if (md + lc > (int)sol.size()) { std::fprintf(stderr, "MD+LC exceeds optimal on %d!\n", id); return 3; }
        out << id << "," << sol.size() << "," << md << "," << md + lc << "," << h0 << "," << nodes << "," << s << "," << sol << "\n";
        tot += s; totlen += sol.size();
        std::fprintf(stderr, "#%d optimal %zu (MD %d, h0 %d) %.2fs %llu nodes\n", id, sol.size(), md, h0, s, (unsigned long long)nodes);
        ++id;
    }
    std::fprintf(stderr, "%d boards, mean optimal %.2f, total %.1fs\n", id, totlen / id, tot);
}
