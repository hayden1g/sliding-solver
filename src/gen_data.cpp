// gen_data — training data for the learned heuristic.
//
// Modes
//   gen_data exact4 <out.bin> <count> <seed_base> [pdb_dir=pdb]
//       Solves `count` fresh random 4x4 boards optimally (board i uses random_board_portable(4, seed_base+i)).
//       Every position along each optimal solution is written with its EXACT distance to solved.
//   gen_data boards <n> <count> <seed_base> <out.txt>
//       Writes fresh random n x n boards (portable generator) for solving with beam_baseline + polish.
//   gen_data path <boards.txt> <solutions.csv> <out.bin> [id_offset=0]
//       Every position along each (replay-verified) solution, labelled with the number of moves left.
//       These labels are UPPER BOUNDS on the true distance (flag exact=0).
//
// Binary format (little-endian), read by train/data.py:
//   header 16 bytes: char[4] "SPD1", uint32 n, uint32 record_size (= 8 + n*n), uint32 reserved (0)
//   record: uint32 board_id, uint16 label, uint8 flags (bit 0 = exact), uint8 reserved, uint8 cells[n*n]
//   cells use the repo convention (row-major tiles, 0 = blank). Records of one board are contiguous and
//   board_id lets training split train/validation by board (positions on one path are correlated).
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <omp.h>
#include "core.hpp"
#include "pdb4.hpp"

using namespace sp;

static void write_header(std::ofstream& o, int n) {
    uint32_t h[4] = {0, (uint32_t)n, (uint32_t)(8 + n * n), 0};
    std::memcpy(&h[0], "SPD1", 4);
    o.write((const char*)h, 16);
}

// Append records for all positions of `sol` played from `start`. Returns false if the solution is invalid.
static bool path_records(const Board& start, const std::string& sol, uint32_t board_id, bool exact,
                         std::vector<uint8_t>& buf) {
    if (!verify(start, sol)) return false;
    int N = start.n * start.n;
    Board b = start;
    for (size_t k = 0; k <= sol.size(); ++k) {
        uint16_t label = (uint16_t)(sol.size() - k);
        size_t off = buf.size();
        buf.resize(off + 8 + N);
        std::memcpy(&buf[off], &board_id, 4);
        std::memcpy(&buf[off + 4], &label, 2);
        buf[off + 6] = exact ? 1 : 0;
        buf[off + 7] = 0;
        for (int c = 0; c < N; ++c) buf[off + 8 + c] = (uint8_t)b.cell[c];
        if (k < sol.size()) b.apply(sol[k]);
    }
    return true;
}

static int mode_exact4(int argc, char** argv) {
    if (argc < 5) { std::cerr << "usage: gen_data exact4 <out.bin> <count> <seed_base> [pdb_dir]\n"; return 1; }
    std::string out = argv[2];
    long count = std::atol(argv[3]);
    uint64_t seed_base = std::stoull(argv[4]);
    pdb4::init_pdb4(argc > 5 ? argv[5] : "pdb");
    std::ofstream o(out, std::ios::binary);
    write_header(o, 4);
    const long CHUNK = 4096;
    auto t0 = std::chrono::steady_clock::now();
    uint64_t records = 0; double len_sum = 0;
    for (long base = 0; base < count; base += CHUNK) {
        long m = std::min(CHUNK, count - base);
        std::vector<std::vector<uint8_t>> bufs(m);
        std::vector<int> lens(m);
#pragma omp parallel for schedule(dynamic, 16)
        for (long i = 0; i < m; ++i) {
            Board b = random_board_portable(4, seed_base + (uint64_t)(base + i));
            std::string sol = pdb4::solve4(b);
            lens[i] = (int)sol.size();
            if (!path_records(b, sol, (uint32_t)(base + i), true, bufs[i])) {
#pragma omp critical
                std::fprintf(stderr, "BUG: invalid optimal solution on board %ld\n", base + i);
            }
        }
        for (long i = 0; i < m; ++i) {
            o.write((const char*)bufs[i].data(), bufs[i].size());
            records += bufs[i].size() / 24; len_sum += lens[i];
        }
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "%ld/%ld boards, %llu positions, mean optimal %.2f, %.0fs\n", base + m, count,
                     (unsigned long long)records, len_sum / (base + m), s);
    }
    return 0;
}

static int mode_boards(int argc, char** argv) {
    if (argc < 6) { std::cerr << "usage: gen_data boards <n> <count> <seed_base> <out.txt>\n"; return 1; }
    int n = std::atoi(argv[2]); long count = std::atol(argv[3]); uint64_t seed = std::stoull(argv[4]);
    std::ofstream o(argv[5]);
    for (long i = 0; i < count; ++i) o << random_board_portable(n, seed + (uint64_t)i).str() << "\n";
    return 0;
}

static int mode_path(int argc, char** argv) {
    if (argc < 5) { std::cerr << "usage: gen_data path <boards.txt> <solutions.csv> <out.bin> [id_offset]\n"; return 1; }
    uint32_t id_off = argc > 5 ? (uint32_t)std::stoul(argv[5]) : 0;
    std::vector<Board> boards; std::string line;
    { std::ifstream in(argv[2]); while (std::getline(in, line)) if (!line.empty()) boards.push_back(Board::parse(line)); }
    std::ifstream in(argv[3]);
    std::getline(in, line);
    std::vector<std::string> hdr; { std::stringstream ss(line); std::string c; while (std::getline(ss, c, ',')) hdr.push_back(c); }
    int idc = -1, solc = -1;
    for (size_t i = 0; i < hdr.size(); ++i) { if (hdr[i] == "id") idc = (int)i; if (hdr[i] == "solution") solc = (int)i; }
    if (idc < 0 || solc < 0) { std::cerr << "csv needs id and solution columns\n"; return 1; }
    std::ofstream o(argv[4], std::ios::binary);
    write_header(o, boards[0].n);
    int used = 0, bad = 0; uint64_t recs = 0;
    while (std::getline(in, line)) {
        std::vector<std::string> f; std::stringstream ss(line); std::string c;
        while (std::getline(ss, c, ',')) f.push_back(c);
        if ((int)f.size() <= std::max(idc, solc)) continue;
        int id = std::stoi(f[idc]);
        std::vector<uint8_t> buf;
        if (f[solc].empty() || !path_records(boards[id], f[solc], id_off + (uint32_t)id, false, buf)) { ++bad; continue; }
        o.write((const char*)buf.data(), buf.size());
        recs += buf.size() / (8 + boards[0].n * boards[0].n); ++used;
    }
    std::fprintf(stderr, "%d solutions -> %llu positions (%d skipped as missing/invalid)\n", used, (unsigned long long)recs, bad);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "usage: gen_data exact4|boards|path ...\n"; return 1; }
    std::string m = argv[1];
    if (m == "exact4") return mode_exact4(argc, argv);
    if (m == "boards") return mode_boards(argc, argv);
    if (m == "path") return mode_path(argc, argv);
    std::cerr << "unknown mode " << m << "\n";
    return 1;
}
