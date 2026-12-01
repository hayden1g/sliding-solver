// gen_sets — writes fixed, seeded uniform-random solvable benchmark boards.
// Usage: gen_sets <outdir> [count=100] [sizes...]   (default sizes 4..10)
// Board i of size n uses seed n*1000003 + i. Output is reproducible only with the same standard library
// (std::uniform_int_distribution differs between implementations): the checked-in data/ files, pinned by
// data/SHA256SUMS, are authoritative. Don't regenerate them.
#include <cstdio>
#include <fstream>
#include <iostream>
#include "core.hpp"

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "usage: gen_sets <outdir> [count] [sizes...]\n"; return 1; }
    std::string dir = argv[1];
    int count = argc > 2 ? std::atoi(argv[2]) : 100;
    std::vector<int> sizes;
    for (int i = 3; i < argc; ++i) sizes.push_back(std::atoi(argv[i]));
    if (sizes.empty()) sizes = {4, 5, 6, 7, 8, 9, 10};
    for (int n : sizes) {
        std::string path = dir + "/uniform_" + std::to_string(n) + "x" + std::to_string(n) + ".txt";
        std::ofstream f(path);
        double md_sum = 0;
        for (int i = 0; i < count; ++i) {
            sp::Board b = sp::random_board(n, (uint64_t)n * 1000003ULL + i);
            if (!sp::solvable(b)) { std::cerr << "BUG: unsolvable\n"; return 2; }
            md_sum += sp::manhattan(b);
            f << b.str() << "\n";
        }
        double expect = 2.0 / 3.0 * n * (n * n - 1) - (n - 1);
        std::printf("%dx%d: %d boards -> %s   mean MD %.2f (uniform expectation %.2f)\n",
                    n, n, count, path.c_str(), md_sum / count, expect);
    }
}
