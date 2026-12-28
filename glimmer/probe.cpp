// The assumptions the engine's card code rests on, each tried on its own (card or ttsim), at the real model's sizes:
//   probe [name ...]
#include <chrono>
#include <cstdio>
#include <functional>
#include <random>
#include <set>

#include <ttnn/device.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/core/to_layout/to_layout_op.hpp>
#include <ttnn/operations/core/to_memory_config/to_memory_config_op.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/repeat/repeat.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/experimental/paged_cache/paged_cache.hpp>
#include <ttnn/operations/experimental/reshape/view.hpp>
#include <ttnn/operations/experimental/transformer/rotary_embedding_llama/rotary_embedding_llama.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/rmsnorm/rmsnorm.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "tiles.h"
#include "ttnn_extra.h"

using namespace tt::tt_metal;
using ttnn::Tensor;
using Unary = ttnn::operations::unary::EltwiseUnaryWithParam;
using UOp = ttnn::operations::unary::UnaryOpType;
using V = std::vector<float>;

static std::shared_ptr<ttnn::MeshDevice> dev;
static const MemoryConfig DRAM{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}, L1{TensorMemoryLayout::INTERLEAVED, BufferType::L1};

static V rnd(size_t n, float s, int seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0, s);
    V v(n);
    for (auto& x : v) x = d(g);
    return v;
}
static TensorSpec spec(Shape s, DataType t, Layout l, MemoryConfig m) { return TensorSpec(s, TensorLayout(t, PageConfig(l), m)); }
static Tensor put(const V& v, Shape s, DataType t = DataType::BFLOAT16, MemoryConfig m = DRAM) {
    return Tensor::from_vector(v, spec(s, t, Layout::TILE, m), dev.get());
}
// width-sharded over a rectangle of n cores, 8 to a row
static MemoryConfig ws(int n, int tiles_w, int h = 32) {
    CoreRangeSet cores(CoreRange(CoreCoord(0, 0), CoreCoord(std::min(n, 8) - 1, (n - 1) / 8)));
    return MemoryConfig(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1, ShardSpec(cores, {(uint32_t)h, (uint32_t)(tiles_w / n * 32)}));
}
static MemoryConfig dram_ws(int in, int N) {
    const int b = dev->num_dram_channels();
    CoreRangeSet g(CoreRange(CoreCoord(0, 0), CoreCoord(b - 1, 0)));
    return MemoryConfig(TensorMemoryLayout::WIDTH_SHARDED, BufferType::DRAM, ShardSpec(g, {(uint32_t)in, (uint32_t)(N / b)}));
}
static double rel(const V& a, const V& b) {
    double n = 0, d = 0;
    if (a.size() != b.size()) { printf("  sizes %zu %zu\n", a.size(), b.size()); return 9; }
    for (size_t i = 0; i < a.size(); i++) n += std::pow((double)a[i] - b[i], 2), d += (double)b[i] * b[i];
    return std::sqrt(n / d);
}
static ttnn::DeviceComputeKernelConfig ck(MathFidelity f, bool fp32 = false, bool full = false) {
    ttnn::DeviceComputeKernelConfig c;
    c.math_fidelity = f, c.math_approx_mode = false, c.fp32_dest_acc_en = fp32, c.packer_l1_acc = true, c.dst_full_sync_en = full;
    return c;
}
static V host_linear(const V& x, const V& w, int T, int in, int out) {
    V y((size_t)T * out);
#pragma omp parallel for
    for (int o = 0; o < out; o++)
        for (int t = 0; t < T; t++) {
            float s = 0;
            for (int j = 0; j < in; j++) s += x[(size_t)t * in + j] * w[(size_t)o * in + j];
            y[(size_t)t * out + o] = s;
        }
    return y;
}

// x [32, in] @ W^T through tiles packed here: bfp4, all banks, `r` readers each
static void linear(int in, int out, int xc, int yc, int r, int bw) {
    const int b = dev->num_dram_channels(), N = (out + 32 * b - 1) / (32 * b) * 32 * b;
    V x = rnd((size_t)32 * in, 1, 1), w = rnd((size_t)out * in, 0.02, 2);
    auto tiles = glimmer::pack_tiles(out, in, N, 3, true, [&](int r0, int n, float* d) { std::copy_n(&w[(size_t)r0 * in], (size_t)n * in, d); });
    Shape s({1, 1, (uint32_t)in, (uint32_t)N});
    Tensor W = Tensor(HostBuffer(std::move(tiles)), spec(s, DataType::BFLOAT4_B, Layout::TILE, dram_ws(in, N))).to_device(dev.get(), dram_ws(in, N));
    V wq = W.to_vector<float>();                                         // [in, N], what the card holds
    V wt((size_t)out * in);
    for (int o = 0; o < out; o++) for (int j = 0; j < in; j++) wt[(size_t)o * in + j] = wq[(size_t)j * N + o];
    printf("  packed weight vs float: %.4f\n", rel(wt, w));
    Tensor X = put(x, Shape({1, 1, 32, (uint32_t)in}), DataType::BFLOAT16, ws(xc, in / 32));
    ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig pc;
    pc.in0_block_w = bw, pc.per_core_M = 1, pc.per_core_N = N / 32 / yc, pc.num_workers_per_dram_bank = r, pc.use_multicore_pipeline = true;
    for (auto [f, fp32] : {std::pair{MathFidelity::LoFi, false}, {MathFidelity::HiFi2, false}, {MathFidelity::HiFi2, true}, {MathFidelity::LoFi, true}}) {
        Tensor Y = ttnn::linear(X, W, std::nullopt, false, false, ws(yc, N / 32), DataType::BFLOAT16, pc, std::nullopt, ck(f, fp32, true));
        V y = Y.to_vector<float>(), want = host_linear(x, wt, 32, in, out), got((size_t)32 * out);
        for (int t = 0; t < 32; t++) std::copy_n(&y[(size_t)t * N], out, &got[(size_t)t * out]);
        printf("  fidelity %d fp32 %d: relative error %.5f\n", (int)f, (int)fp32, rel(got, want));
    }
}

int main(int argc, char** argv) {
    std::set<std::string> only(argv + 1, argv + argc);
    int bad = 0;
    auto T = [&](const std::string& name, const std::function<void()>& f) {
        if (!only.empty() && !only.count(name)) return;
        auto t0 = std::chrono::steady_clock::now();
        printf("== %s\n", name.c_str());
        fflush(stdout);
        try { f(); }
        catch (const std::exception& e) { bad++; printf("  FAILED: %.900s\n", e.what()); }
        printf("  %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        fflush(stdout);
    };
    dev = ttnn::open_mesh_device(0);
    auto g = dev->compute_with_storage_grid_size();
    printf("grid %zu x %zu, %d DRAM banks, L1 %u B per core\n", g.x, g.y, dev->num_dram_channels(), dev->l1_size_per_core());
    fflush(stdout);

    T("linear_small", [] { linear(832, 512, 2, 16, 2, 8); });
    T("linear_o", [] { linear(4096, 6656, 16, 16, 3, 8); });
    T("linear_qkvg", [] { linear(6656, 8704, 16, 16, 3, 8); });

    T("head", [] {                                                       // 6656 -> 202048, then the best 64 of every row
        const int in = 6656, out = 202048, P = 997, N = (out + 255) / 256 * 256, yc = 80;
        V x = rnd((size_t)32 * in, 1, 1), w = rnd((size_t)P * in, 0.02, 2);
        auto gain = [](int r) { return 0.5f + (float)((r * 7919LL) % out) / out; };                    // row r = gain(r) * w[r % P]
        auto tiles = glimmer::pack_tiles(out, in, N, 3, true, [&](int r0, int n, float* d) {
            for (int r = r0; r < r0 + n; r++) for (int j = 0; j < in; j++) *d++ = gain(r) * w[(size_t)(r % P) * in + j];
        });
        Tensor W = Tensor(HostBuffer(std::move(tiles)), spec(Shape({1, 1, (uint32_t)in, (uint32_t)N}), DataType::BFLOAT4_B, Layout::TILE, dram_ws(in, N))).to_device(dev.get(), dram_ws(in, N));
        ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig pc;
        pc.in0_block_w = 4, pc.per_core_M = 1, pc.per_core_N = N / 32 / yc, pc.num_workers_per_dram_bank = 3, pc.use_multicore_pipeline = true;
        Tensor Y = ttnn::linear(put(x, Shape({1, 1, 32, (uint32_t)in}), DataType::BFLOAT16, ws(16, in / 32)), W, std::nullopt, false, false, ws(yc, N / 32), DataType::BFLOAT16, pc,
                                std::nullopt, ck(MathFidelity::LoFi, true, true));
        V y = Y.to_vector<float>(), want((size_t)32 * out), got(want.size()), small = host_linear(x, w, 32, in, P);
        for (int t = 0; t < 32; t++) for (int o = 0; o < out; o++) want[(size_t)t * out + o] = small[(size_t)t * P + o % P] * gain(o), got[(size_t)t * out + o] = y[(size_t)t * N + o];
        printf("  relative error %.4f (about 0.11 is the weight format)\n", rel(got, want));
        auto r = ttnn::topk(ttnn::to_memory_config(Y, DRAM), 64, -1, true, true);
        const V v = r[0].to_vector<float>();
        const auto id = r[1].to_vector<uint32_t>();
        int ok = 0;
        for (int t = 0; t < 32; t++) for (int k = 0; k < 64; k++) ok += id[t * 64 + k] < (uint32_t)N && y[(size_t)t * N + id[t * 64 + k]] == v[t * 64 + k] && (!k || v[t * 64 + k] <= v[t * 64 + k - 1]);
        printf("  %d of 2048 of the best are where the indices say, in order; row 0: %.3f, really %.3f\n", ok, v[0], *std::max_element(y.begin(), y.begin() + N));
    });
    T("view", [] {                                                       // heads of one tile row are rows of tiles
        V x = rnd(32 * 4096, 1, 3);
        Tensor X = put(x, Shape({1, 1, 32, 4096}), DataType::BFLOAT16, L1);
        Tensor Q = ttnn::experimental::view(X, Shape({1, 2, 512, 128}));
        V q = Q.to_vector<float>(), want(x.size());
        for (int h = 0; h < 32; h++) for (int t = 0; t < 32; t++) for (int c = 0; c < 128; c++)
            want[((size_t)h * 32 + t) * 128 + c] = x[(size_t)t * 4096 + h * 128 + c];
        printf("  relative error %.5f\n", rel(q, want));
        Tensor n = ttnn::rms_norm(Q, 1e-5, std::nullopt, std::nullopt, std::nullopt, L1);
        V nn = n.to_vector<float>();
        for (int r = 0; r < 1024; r++) {
            float s = 0;
            for (int c = 0; c < 128; c++) s += want[r * 128 + c] * want[r * 128 + c];
            for (int c = 0; c < 128; c++) want[r * 128 + c] /= std::sqrt(s / 128 + 1e-5f);
        }
        printf("  rms_norm: relative error %.5f\n", rel(nn, want));
    });

    T("sharded_norm", [] {                                               // weights as [1, 1, d/32, 32] row-major sticks
        const int d = 6656, c = 16;
        V x = rnd(32 * d, 1, 3), w = rnd(d, 0.2, 4);
        for (auto& v : w) v += 1;
        Tensor X = put(x, Shape({1, 1, 32, (uint32_t)d}), DataType::BFLOAT16, ws(c, d / 32));
        Tensor W = put(w, Shape({1, 1, 1, (uint32_t)d}));
        ttnn::prim::LayerNormShardedMultiCoreProgramConfig pc;
        pc.compute_with_storage_grid_size = dev->compute_with_storage_grid_size();
        pc.subblock_w = 1, pc.block_h = 1, pc.block_w = d / 32 / c, pc.inplace = false;
        V want(x.size());
        for (int r = 0; r < 32; r++) {
            float s = 0;
            for (int i = 0; i < d; i++) s += x[r * d + i] * x[r * d + i];
            for (int i = 0; i < d; i++) want[r * d + i] = x[r * d + i] / std::sqrt(s / d + 1e-5f) * w[i];
        }
        try {
            Tensor Y = ttnn::rms_norm(X, 1e-5, W, std::nullopt, std::nullopt, X.memory_config(), pc, ck(MathFidelity::HiFi2));
            printf("  sharded, tile weight: relative error %.5f\n", rel(Y.to_vector<float>(), want));
        } catch (const std::exception& e) { printf("  sharded, tile weight: %.300s\n", e.what()); }
        Tensor WR = Tensor::from_vector(w, spec(Shape({1, 1, (uint32_t)d / 32, 32}), DataType::BFLOAT16, Layout::ROW_MAJOR, DRAM), dev.get());
        Tensor Y = ttnn::rms_norm(X, 1e-5, WR, std::nullopt, std::nullopt, X.memory_config(), pc, ck(MathFidelity::HiFi2));
        printf("  sharded, stick weight: relative error %.5f\n", rel(Y.to_vector<float>(), want));
        Y = ttnn::rms_norm(X, 1e-5, WR, std::nullopt, std::nullopt, X.memory_config(), pc, ck(MathFidelity::HiFi2, true));
        printf("  the same in fp32: relative error %.5f\n", rel(Y.to_vector<float>(), want));
    });

    T("rope", [] {
        const int R = 34 * 32;
        V x = rnd(R * 128, 1, 5), c(R * 128), s(R * 128), want(R * 128), tr(1024, 0.f);
        for (int r = 0; r < R; r++) for (int i = 0; i < 64; i++) {
            float a = (r % 32 + 7000) * std::pow(500000.0, -i / 64.0);
            c[r * 128 + 2 * i] = c[r * 128 + 2 * i + 1] = std::cos(a), s[r * 128 + 2 * i] = s[r * 128 + 2 * i + 1] = std::sin(a);
            float u = x[r * 128 + 2 * i], v = x[r * 128 + 2 * i + 1];
            want[r * 128 + 2 * i] = u * std::cos(a) - v * std::sin(a), want[r * 128 + 2 * i + 1] = v * std::cos(a) + u * std::sin(a);
        }
        for (int i = 0; i < 32; i += 2) tr[i * 32 + i + 1] = 1, tr[(i + 1) * 32 + i] = -1;
        Shape sh({1, 1, R, 128});
        Tensor Y = ttnn::experimental::rotary_embedding_llama(put(x, sh, DataType::BFLOAT16, L1), put(c, sh), put(s, sh), put(tr, Shape({1, 1, 32, 32})), false, L1);
        printf("  relative error %.5f\n", rel(Y.to_vector<float>(), want));
    });

    T("cache_sdpa", [] {                                                 // free-slot cache: rows land anywhere, a mask says which count
        const uint32_t C = 2560, D = 128, G = 16;                        // slots, head dim, q heads per kv head
        V k = rnd(2 * C * D, 1, 6), v = rnd(2 * C * D, 1, 7), kn = rnd(2 * 32 * D, 1, 8), q = rnd(2 * G * 32 * D, 1, 9);
        Tensor K = put(k, Shape({1, 2, C, D}), DataType::BFLOAT8_B), Vt = put(v, Shape({1, 2, C, D}), DataType::BFLOAT8_B);
        const int slot = 37;                                             // tile row
        Tensor Kb = ttnn::experimental::view(K, Shape({2 * C / 32, 1, 32, D}));
        Tensor Kn = put(kn, Shape({1, 1, 64, D}), DataType::BFLOAT8_B, L1);
        Tensor pt = Tensor::from_vector(std::vector<int32_t>{slot, slot + (int)C / 32}, spec(Shape({1, 2}), DataType::INT32, Layout::ROW_MAJOR, DRAM), dev.get());
        ttnn::experimental::paged_fill_cache(Kb, Kn, pt, std::nullopt, 0, std::nullopt, std::nullopt);
        for (int h = 0; h < 2; h++) std::copy_n(&kn[h * 32 * D], 32 * D, &k[(h * C + slot * 32) * D]);
        printf("  cache after the write: relative error %.5f\n", rel(K.to_vector<float>(), k));
        V m(32 * C, -INFINITY);
        for (uint32_t r = 0; r < 32; r++) for (uint32_t c = 0; c < C; c++) if ((c * 7 + r) % 11 < 6 && c / 32 != 3) m[r * C + c] = 0;
        Tensor M1 = put(m, Shape({1, 1, 32, C}), DataType::BFLOAT4_B);
        Tensor M = ttnn::repeat(M1, ttsl::SmallVector<uint32_t>{1, 1, G, 1}, DRAM);
        V want(q.size());
        const float scale = 3.87f / std::sqrt(128.f);
#pragma omp parallel for
        for (int i = 0; i < (int)(2 * G * 32); i++) {
            const int h = i / (G * 32), r = i % 32;
            std::vector<double> p(C);
            double mx = -1e30, z = 0;
            for (uint32_t c = 0; c < C; c++) {
                double s = 0;
                for (uint32_t d = 0; d < D; d++) s += q[i * D + d] * k[(h * C + c) * D + d];
                p[c] = m[r * C + c] == 0 ? s * scale : -1e30, mx = std::max(mx, p[c]);
            }
            for (auto& e : p) z += e = std::exp(e - mx);
            for (uint32_t d = 0; d < D; d++) {
                double s = 0;
                for (uint32_t c = 0; c < C; c++) s += p[c] * v[(h * C + c) * D + d];
                want[i * D + d] = s / z;
            }
        }
        Tensor K16 = put(k, Shape({1, 2, C, D})), V16 = put(v, Shape({1, 2, C, D}));
        for (auto [kc, wide, f, fp32] : {std::tuple{256, false, MathFidelity::HiFi2, false}, {512, false, MathFidelity::HiFi2, false}, {256, true, MathFidelity::HiFi2, false},
                                         {256, true, MathFidelity::HiFi4, false}, {256, true, MathFidelity::HiFi4, true}, {256, true, MathFidelity::HiFi2, true}}) {
            ttnn::operations::transformer::SDPAProgramConfig pc{.compute_with_storage_grid_size = CoreCoord(8, 4), .q_chunk_size = 32, .k_chunk_size = (size_t)kc};
            pc.exp_approx_mode = false;
            Tensor Q = put(q, Shape({1, 2, G * 32, D}), DataType::BFLOAT16, L1);
            Tensor A = ttnn::transformer::scaled_dot_product_attention(Q, wide ? K16 : K, wide ? V16 : Vt, M, false, scale, std::nullopt, L1, pc, ck(f, fp32));
            printf("  folded heads, k chunk %d, %s cache, fidelity %d, fp32 %d: relative error %.5f\n", kc, wide ? "bf16" : "bfp8", (int)f, fp32, rel(A.to_vector<float>(), want));
        }
    });

    T("gate_mul", [] {                                                   // a * sigmoid(b) and a * silu(b), sharded
        V a = rnd(32 * 4096, 1, 1), b = rnd(32 * 4096, 2, 2), w1(a.size()), w2(a.size());
        for (size_t i = 0; i < a.size(); i++) { float s = 1 / (1 + std::exp(-b[i])); w1[i] = a[i] * s, w2[i] = a[i] * b[i] * s; }
        Shape s({1, 1, 32, 4096});
        Tensor A = put(a, s, DataType::BFLOAT16, ws(16, 128)), B = put(b, s, DataType::BFLOAT16, ws(16, 128));
        for (auto [op, w] : {std::pair{UOp::SIGMOID, &w1}, {UOp::SILU, &w2}}) {
            std::vector<Unary> act;
            if (op == UOp::SIGMOID) act.push_back(Unary(op, {4.f, 0.f})); else act.push_back(Unary(op));
            Tensor Y = ttnn::multiply(A, B, DataType::BFLOAT16, A.memory_config(), std::nullopt, {}, {}, act);
            printf("  relative error %.5f\n", rel(Y.to_vector<float>(), *w));
        }
    });

    T("topk", [] {
        const uint32_t n = 202048;
        V x = rnd(32 * n, 3, 11);
        Tensor X = put(x, Shape({1, 1, 32, n}));
        auto r = ttnn::topk(X, 32, -1, true, true);
        V v = r[0].to_vector<float>();
        auto id = r[1].to_vector<uint32_t>();
        int ok = 0;
        for (int t = 0; t < 32; t++) {
            auto row = x.begin() + (size_t)t * n;
            ok += std::abs(*std::max_element(row, row + n) - row[id[t * 32]]) < 0.02;
        }
        printf("  %d of 32 rows find their maximum; index of row 0: %u, value %.3f\n", ok, id[0], v[0]);
    });
    ttnn::close_device(*dev);
    dev.reset();                                                         // before the runtime's own statics go
    printf("%d failed\n", bad);
    return bad != 0;
}
