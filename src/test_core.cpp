// test_core — sanity checks for core.hpp: parity rule vs. reachability, move/undo, LC admissibility on 3x3.
#include <cassert>
#include <cstdio>
#include <queue>
#include <unordered_map>
#include "core.hpp"

using namespace sp;

static uint64_t key(const Board& b) { uint64_t k = 0; for (int t : b.cell) k = k * 16 + t; return k; }

int main() {
    // 1. Exhaustive 3x3 BFS from goal: every reached state must be "solvable", count must be 9!/2,
    //    and MD + LC must never exceed the true distance.
    Board g(3);
    std::unordered_map<uint64_t, int> dist;
    std::queue<Board> q; q.push(g); dist[key(g)] = 0;
    int maxd = 0, viol = 0;
    const char* mv = "UDLR";
    while (!q.empty()) {
        Board b = q.front(); q.pop();
        int d = dist[key(b)];
        maxd = std::max(maxd, d);
        if (!solvable(b)) { std::printf("parity rule wrong\n"); return 1; }
        if (manhattan(b) + linear_conflict(b) > d) ++viol;
        for (int i = 0; i < 4; ++i) {
            Board c = b;
            if (!c.apply(mv[i])) continue;
            auto k = key(c);
            if (!dist.count(k)) { dist[k] = d + 1; q.push(c); }
        }
    }
    std::printf("3x3: %zu states (expect 181440), God's number %d (expect 31), MD+LC violations %d\n",
                dist.size(), maxd, viol);
    assert(dist.size() == 181440 && maxd == 31 && viol == 0);

    // 2. Random boards: solvable flag agrees with parity for sizes 3..12; swapped boards are unsolvable.
    for (int n = 3; n <= 12; ++n)
        for (int i = 0; i < 200; ++i) {
            Board b = random_board(n, 77 + i * 31 + n);
            assert(solvable(b));
            Board c = b;  // swap two non-blank tiles -> must flip solvability
            int a = c.pos[1], d = c.pos[2];
            std::swap(c.cell[a], c.cell[d]); c.reindex();
            assert(!solvable(c));
        }
    // 3. Parse/str round trip and verify().
    Board b = random_board(5, 123);
    assert(Board::parse(b.str()).cell == b.cell);
    Board s(4); s.apply('D'); s.apply('R');  // blank up then left
    assert(verify(s, "LU"));
    assert(!verify(s, "UL"));
    std::printf("all core tests passed\n");
}
