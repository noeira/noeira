// `MakePolygons`' EMISSION ORDER — libc++'s `std::unordered_map` iteration.
//
// `mjCMesh::MakePolygons` (user_mesh.cc:2904) groups coplanar hull faces in
//
//     std::unordered_map<std::pair<double,double>, MeshPolygon, PairHash>
//
// and then emits `for (const auto& pair : mesh_polygons)`. That iteration
// order is observable: where `multicontact()` breaks a tie between two
// coplanar candidate faces for one edge it takes the FIRST in polygon order,
// so the choice lands in the contact POSITION.
//
// ⚠⚠ IT IS NOT AN IMPLEMENTATION DETAIL WE CAN INVENT AROUND, AND IT IS NOT
// UNREPRODUCIBLE EITHER — that was MEASURED, not assumed. An instrumented
// build of MuJoCo 3.10.0 dumping the real key order shows it is exactly
// bucket-contiguous at the map's own `bucket_count`:
//
//     mesh                  entries   bc     runs  buckets  ratio
//     link_head_tilt_1       1633    3203     862    862    1.000
//     link_d405              1354    1597     811    811    1.000
//     base_link_collision     649     797     419    419    1.000
//
// ratio 1.000 on every mesh — i.e. it IS a libc++ iteration order. And it is
// STABLE across builds: a locally built 3.10.0 and the pixi wheel agree on the
// polygon order of 84 of 85 stretch_3 meshes.
//
// ⚠ libc++'S ORDER ON EVERY SYSTEM, SO IT IS WRITTEN OUT HERE. MuJoCo's Linux
// library is built with libc++ too (its symbols are `std::__1`), but a Linux
// compiler's own `std::unordered_map` is libstdc++'s: another hash of a double,
// other bucket counts, another order. Until 28 Dec 2026 this file used the
// compiler's map, so on Linux a mesh's polygons were not in MuJoCo's order
// (2 contacts of the G1's 110 on another face than MuJoCo's). `nra_poly_order`
// follows `__hash_table` of LLVM 20; compiled with libc++ and
// `-DNRA_CHECK_POLY_ORDER`, this file is a program that compares it with the
// real map.
//
// ⚠ THE KEYS MUST COME FROM THE RAW FILE VERTICES. `MakePolygons` runs at
// user_mesh.cc:1421, BEFORE `ApplyTransformations` (:1444) and before
// `Process()` bakes the principal frame. Keys computed from `mjModel.mesh_vert`
// are a ROTATION away and overlap the real ones by ~6 of ~1600.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
// Verbatim from MuJoCo 4.0's `user_util.h` (`mujoco::user::PairHash`).
//
// ⚠⚠ THE HASH CHANGED IN MuJoCo 4.0.0, AND THE POLYGON ORDER WITH IT. Until
// 3.17 it was `hash(first) ^ hash(second)`; 4.0 combines the two halves
// (`h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2))`). Same polygons, same
// vertices, ANOTHER NUMBERING: on a hexagonal prism 3.17 lists the -z cap
// first and the +z cap sixth, 4.0 lists the two caps first. A vertex's
// polygon list is in that numbering, and the single-shot manifold takes the
// FIRST face of the list an edge is square to, so the numbering picks the
// face a capsule lying across a rim is put on. Measured with the old hash
// against 4.0.1: 1 pose in 120 on the side face instead of the cap.
std::size_t HashDouble(double v) {  // libc++'s std::hash<double>
  static_assert(sizeof(std::size_t) == sizeof(double), "64-bit only");
  if (v == 0) return 0;
  std::size_t h;
  std::memcpy(&h, &v, sizeof h);
  return h;
}

std::size_t HashPair(const double* k) {
  std::size_t h1 = HashDouble(k[0]);
  std::size_t h2 = HashDouble(k[1]);
  return h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
}

std::size_t NextPrime(std::size_t n) {
  for (;; n++) {
    bool prime = n > 1;
    for (std::size_t d = 2; prime && d * d <= n; d++) prime = n % d != 0;
    if (prime) return n;
  }
}

// `__hash_table` with a load factor of 1: one list of all the nodes, and for
// each bucket the node BEFORE its first. Node 0 is the list's head.
struct Table {
  std::vector<std::size_t> hash{0};
  std::vector<int> next{-1};
  std::vector<int> before;  // per bucket, -1 when it is empty

  std::size_t Bucket(int node) const { return hash[node] % before.size(); }

  void Rehash(std::size_t n) {
    before.assign(n, -1);
    int p = 0, c = next[0];
    if (c < 0) return;
    std::size_t last = Bucket(c);
    before[last] = p;
    for (p = c, c = next[c]; c >= 0; c = next[p]) {
      std::size_t b = Bucket(c);
      if (b == last) {
        p = c;
      } else if (before[b] < 0) {
        before[b] = p;
        p = c;
        last = b;
      } else {  // to the front of its bucket
        next[p] = next[c];
        next[c] = next[before[b]];
        next[before[b]] = c;
      }
    }
  }

  void Insert(std::size_t h) {
    std::size_t size = hash.size() - 1, count = before.size();
    if (size + 1 > count) {
      // at least twice as many and one, a prime (2 the first time)
      Rehash(count == 0 ? 2 : NextPrime(2 * count + 1));
    }
    int node = static_cast<int>(hash.size());
    hash.push_back(h);
    next.push_back(-1);
    std::size_t b = Bucket(node);
    if (before[b] < 0) {  // an empty bucket's nodes go to the list's front
      next[node] = next[0];
      next[0] = node;
      before[b] = 0;
      if (next[node] >= 0) before[Bucket(next[node])] = node;
    } else {
      next[node] = next[before[b]];
      next[before[b]] = node;
    }
  }

  // Is there a node with this key? `key[node]` is its index in `keys`.
  bool Has(const double* keys, const std::vector<int>& key, const double* k,
           std::size_t h) const {
    if (before.empty()) return false;
    std::size_t b = h % before.size();
    if (before[b] < 0) return false;
    for (int c = next[before[b]]; c >= 0 && Bucket(c) == b; c = next[c]) {
      const double* o = keys + 2 * key[c];
      if (o[0] == k[0] && o[1] == k[1]) return true;
    }
    return false;
  }
};
}  // namespace

extern "C" {

// `keys` is `n` (rtheta, rphi) pairs in FIRST-SEEN order — the order
// `MakePolygons` inserts them in, i.e. the order the hull faces are walked.
// Writes into `out` the insertion indices in the map's ITERATION order.
// Returns the number written, or -1 on a bad argument.
//
// Duplicate keys are ignored after the first, matching MuJoCo's
// `find`-then-`emplace`: only a first sighting creates a node, and only nodes
// are iterated.
int nra_poly_order(const double* keys, int n, int* out) {
  if (!keys || !out || n < 0) return -1;
  Table table;
  std::vector<int> key{-1};
  for (int i = 0; i < n; i++) {
    const double* k = keys + 2 * i;
    std::size_t h = HashPair(k);
    if (table.Has(keys, key, k, h)) continue;
    table.Insert(h);
    key.push_back(i);
  }
  int w = 0;
  for (int c = table.next[0]; c >= 0; c = table.next[c]) out[w++] = key[c];
  return w;
}

}  // extern "C"

#ifdef NRA_CHECK_POLY_ORDER
// c++ -std=c++17 -O2 -DNRA_CHECK_POLY_ORDER nra_polyorder.cc && ./a.out
// (on Linux: clang++ -stdlib=libc++)
#include <cstdio>
#include <random>
#include <unordered_map>
#include <utility>
#ifndef _LIBCPP_VERSION
#error "this check is about libc++: compile with -stdlib=libc++"
#endif

struct PairHash {  // MuJoCo's
  std::size_t operator()(const std::pair<double, double>& p) const {
    std::size_t h1 = std::hash<double>()(p.first);
    std::size_t h2 = std::hash<double>()(p.second);
    return h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
  }
};

int main() {
  std::mt19937_64 rng(1);
  int bad = 0, tables = 0;
  long nodes = 0;
  for (int t = 0; t < 20000; t++) {
    int n = t < 2000 ? t % 40 : static_cast<int>(rng() % (t % 100 ? 300 : 9000));
    // MuJoCo's keys are rounded angles: few values, zeros of both signs, twins
    double step = t % 3 == 0 ? 0.5 : t % 3 == 1 ? 0.01 : 1e-9;
    std::uniform_real_distribution<double> u(-3.2, 3.2);
    std::vector<double> keys(2 * n);
    for (double& k : keys) k = static_cast<double>(static_cast<long>(u(rng) / step)) * step * (rng() % 9 ? 1 : -1);
    std::unordered_map<std::pair<double, double>, int, PairHash> map;
    for (int i = 0; i < n; i++) {
      std::pair<double, double> k(keys[2 * i], keys[2 * i + 1]);
      if (map.find(k) == map.end()) map.emplace(k, i);
    }
    std::vector<int> want, got(n + 1);
    for (const auto& p : map) want.push_back(p.second);
    double none = 0;
    got.resize(nra_poly_order(n ? keys.data() : &none, n, got.data()));
    bad += want != got;
    tables++;
    nodes += static_cast<long>(want.size());
  }
  std::printf("libc++ %d: %d tables, %ld nodes, %d in another order\n", _LIBCPP_VERSION, tables, nodes, bad);
  return bad != 0;
}
#endif
