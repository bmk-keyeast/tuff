// Muse Glimmer 1.5 30B (text) with its DFlash-2 drafter on one Tenstorrent p150a, nothing else computing the network.
// glimmer/gref.py is the specification; this file is the same mathematics arranged for the card:
//
//   - A pass is one tile row: up to 32 tokens cost the same DRAM traffic as one, so the drafts are verified for free.
//   - Weights lie width-sharded over all DRAM banks in block float and stream through the multi-core DRAM-sharded matmul;
//     q, k, v and gate share one product. In a one-tile-row pass a head is a run of tiles, so splitting and joining heads
//     is only a new view of the same buffer.
//   - The q heads that share a kv head are one long query sequence to the attention op: each K/V chunk is read from DRAM
//     once and multicast, instead of once per q head.
//   - KV rows go into free slots and a mask picks the live ones (slots.h): rolling back rejected drafts is free.
//   - Everything that depends on the position is an input tensor, so each stage is one captured trace.
//
// The host does what needs no arithmetic to speak of: embedding lookup, masks, sampling, and the drafter's walk over its
// 16 x 16 candidate lattice.
#include <chrono>
#include <cstdio>
#include <iostream>
#include <random>
#include <set>

#include <tt-metalium/work_split.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/core/to_memory_config/to_memory_config_op.hpp>
#include <ttnn/operations/data_movement/repeat/repeat.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/experimental/paged_cache/paged_cache.hpp>
#include <ttnn/operations/experimental/reshape/view.hpp>
#include <ttnn/operations/experimental/transformer/rotary_embedding_llama/rotary_embedding_llama.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/rmsnorm/rmsnorm.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "hf.h"
#include "slots.h"
#include "tiles.h"
#include "ttnn_extra.h"

namespace glimmer {

using namespace tt::tt_metal;
using ttnn::Tensor;
using U32 = uint32_t;
using Unary = ttnn::operations::unary::EltwiseUnaryWithParam;
using UOp = ttnn::operations::unary::UnaryOpType;
using Clock = std::chrono::steady_clock;

static const MemoryConfig DRAM{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}, L1{TensorMemoryLayout::INTERLEAVED, BufferType::L1};
constexpr auto BF16 = DataType::BFLOAT16;

static double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
static Shape sh(int a, int b, int c, int d) { return Shape({(U32)a, (U32)b, (U32)c, (U32)d}); }

// ---------------------------------------------------------------- the card
struct Mat { Tensor w; int in = 0, N = 0, bits = 4; };                    // W^T [in, N], N = outputs padded to the banks
struct Part { const Snapshot* s; std::string name; int rope = 0, col = 0, cols = 0; };   // rows of a product; rope: head size to reorder by; cols: only these

// row i of a head-structured projection in the card's order: rotary pairs side by side (Hugging Face: half a head apart)
static int rope_row(int i, int hd) { return i / hd * hd + (i % 2 ? hd / 2 : 0) + i % hd / 2; }

struct Card {
    std::shared_ptr<ttnn::MeshDevice> dev;
    int banks;
    CoreCoord grid;
    bool traced;

    explicit Card(bool traced_) : traced(traced_) {
        dev = ttnn::open_mesh_device(0, DEFAULT_L1_SMALL_SIZE, traced ? 256u << 20 : 0);
        banks = dev->num_dram_channels();
        grid = dev->compute_with_storage_grid_size();
    }
    ~Card() { ttnn::close_device(*dev); }

    int cores(int tiles) const {                                         // cores that hold a row of tiles evenly
        for (int c : {80, 64, 40, 32, 24, 16, 8, 4, 2})
            if (tiles % c == 0 && c <= (int)(grid.x * grid.y)) return c;
        return 1;
    }
    MemoryConfig ws(int width) const {                                   // [32, width] spread over the L1 of cores(width)
        const int c = cores(width / 32);
        return MemoryConfig(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1,        // the placement the matmul gives its products
                            ShardSpec(num_cores_to_corerangeset(c, grid, true), {32u, (U32)(width / c)}));
    }
    static TensorSpec spec(Shape s, DataType t, Layout l, MemoryConfig m) { return TensorSpec(s, TensorLayout(t, PageConfig(l), m)); }

    Tensor put(const V& v, Shape s, DataType t = BF16, MemoryConfig m = DRAM) {
        return Tensor::from_vector(v, spec(s, t, Layout::TILE, m), dev.get());
    }
    Tensor ints(Shape s) {
        return Tensor::from_vector(std::vector<int32_t>(s.volume()), spec(s, DataType::INT32, Layout::ROW_MAJOR, DRAM), dev.get());
    }
    void write(Tensor& t, HostBuffer b) { ttnn::copy_to_device(Tensor(std::move(b), t.tensor_spec()), t); }
    void write(Tensor& t, const std::vector<int32_t>& v) { ttnn::copy_to_device(Tensor::from_vector(v, t.tensor_spec()), t); }
    void write(Tensor& t, const V& v) {                                  // [1, 1, rows, cols] floats -> bf16 tiles
        const int C = t.logical_shape()[3], R = (int)(v.size() / C);
        std::vector<bfloat16> o(v.size());
#pragma omp parallel for collapse(2) if (v.size() > 65536)
        for (int r = 0; r < R / 32; r++)
            for (int c = 0; c < C / 32; c++) {
                bfloat16* d = &o[(size_t)(r * (C / 32) + c) * 1024];
                for (int f = 0; f < 4; f++)
                    for (int i = 0; i < 16; i++, d += 16) {
                        const float* s = &v[(size_t)(r * 32 + f / 2 * 16 + i) * C + c * 32 + f % 2 * 16];
                        for (int j = 0; j < 16; j++) d[j] = bfloat16(s[j]);
                    }
            }
        write(t, HostBuffer(std::move(o)));
    }

    Mat matrix(const std::vector<Part>& parts, int bits) {
        Mat m;
        std::vector<int> start{0};
        for (auto& p : parts) {
            const auto s = p.s->shape(p.name);
            m.in = p.cols ? p.cols : (int)s[1];
            start.push_back(start.back() + (int)s[0]);
        }
        const int pad = 32 * banks;
        m.bits = bits, m.N = (start.back() + pad - 1) / pad * pad;
        auto tiles = pack_tiles(start.back(), m.in, m.N, bits - 1, true, [&](int r, int n, float* d) {
            V whole;
            for (int i = r; i < r + n; i++, d += m.in) {
                size_t p = 0;
                while (i >= start[p + 1]) p++;
                const int k = i - start[p];
                const Part& q = parts[p];
                if (q.cols) {
                    whole.resize(q.s->shape(q.name)[1]);
                    q.s->rows(q.name, k, 1, whole.data());
                    std::copy_n(&whole[q.col], q.cols, d);
                } else q.s->rows(q.name, q.rope ? rope_row(k, q.rope) : k, 1, d);
            }
        });
        const MemoryConfig mc(TensorMemoryLayout::WIDTH_SHARDED, BufferType::DRAM,
                              ShardSpec(CoreRangeSet(CoreRange({0, 0}, {(size_t)banks - 1, 0})), {(U32)m.in, (U32)(m.N / banks)}));
        const auto t = bits == 4 ? DataType::BFLOAT4_B : DataType::BFLOAT8_B;
        m.w = Tensor(HostBuffer(std::move(tiles)), spec(sh(1, 1, m.in, m.N), t, Layout::TILE, mc)).to_device(dev.get(), mc);
        return m;
    }

    static ttnn::DeviceComputeKernelConfig ck(MathFidelity f, bool full = false, bool fp32 = false) {
        ttnn::DeviceComputeKernelConfig c;
        c.math_fidelity = f, c.math_approx_mode = false, c.fp32_dest_acc_en = fp32, c.packer_l1_acc = true, c.dst_full_sync_en = full;
        return c;
    }
    Tensor linear(const Tensor& x, const Mat& m) const {                 // x [32, in] sharded -> [32, N] sharded
        ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig pc;
        pc.in0_block_w = m.N > 32768 ? 4 : 8;                            // the head's outputs already take most of L1
        pc.per_core_M = 1, pc.per_core_N = m.N / 32 / cores(m.N / 32);
        pc.num_workers_per_dram_bank = 3, pc.use_multicore_pipeline = true;
        return ttnn::linear(x, m.w, std::nullopt, false, false, ws(m.N), BF16, pc, std::nullopt,
                            ck(m.bits == 4 ? MathFidelity::LoFi : MathFidelity::HiFi2, true, true));   // fp32: all of K in Dest, no accumulator in L1
    }
    Tensor matmul(const Tensor& a, const Tensor& b) const {              // small helpers: row maps, group expansion
        return ttnn::operations::matmul::matmul(a, b, false, false, L1, BF16, std::nullopt, std::nullopt, ck(MathFidelity::HiFi2));
    }
    // RMS norm over a sharded [32, d]; w: the weights as sticks (norm_weight)
    Tensor norm(const Tensor& x, const Tensor& w, float eps) const {
        const int d = x.logical_shape()[3], c = cores(d / 32);
        ttnn::prim::LayerNormShardedMultiCoreProgramConfig pc;
        pc.compute_with_storage_grid_size = CoreCoord(std::min<size_t>(c, grid.x), (c + grid.x - 1) / grid.x);
        pc.subblock_w = 1, pc.block_h = 1, pc.block_w = d / 32 / c, pc.inplace = false;
        return ttnn::rms_norm(x, eps, w, std::nullopt, std::nullopt, x.memory_config(), pc, ck(MathFidelity::HiFi2, false, true));
    }
    Tensor norm_weight(const Snapshot& s, const std::string& n, float plus) {
        V v = s.all(n);
        for (auto& x : v) x += plus;
        return Tensor::from_vector(v, spec(sh(1, 1, (int)v.size() / 32, 32), BF16, Layout::ROW_MAJOR, DRAM), dev.get());
    }
    // weightless RMS norm of every row of [1, 1, rows, hd]
    static Tensor row_norm(const Tensor& x, float eps) {
        return ttnn::rms_norm(x, eps, std::nullopt, std::nullopt, std::nullopt, L1, std::nullopt, ck(MathFidelity::HiFi2, false, true));
    }
    static Tensor view(const Tensor& x, Shape s) { return ttnn::experimental::view(x, s); }
    static Tensor l1(const Tensor& x) { return ttnn::to_memory_config(x, L1); }
    static Tensor rows(const Tensor& x, int a, int b) {                  // tile rows [a, b) of [1, 1, R, C]
        const auto s = x.logical_shape();
        return cut(x, sh(0, 0, a * 32, 0), sh(1, 1, b * 32, s[3]));
    }
    static Tensor cut(const Tensor& x, Shape a, Shape b, MemoryConfig m = L1) {
        ttsl::SmallVector<U32> u, v, one(4, 1);
        for (int i = 0; i < 4; i++) u.push_back(a[i]), v.push_back(b[i]);
        return ttnn::slice<U32>(x, u, v, one, m);
    }
    static Tensor tile(const Tensor& x, int n, int dim = 2) {            // n copies along a dimension, in DRAM
        ttsl::SmallVector<U32> r(4, 1);
        r[dim] = (U32)n;
        return ttnn::repeat(x, r, DRAM);
    }

    struct Trace { std::optional<ttnn::MeshTraceId> id; };
    // The first call runs fn twice (to compile it, then its trace): Engine::warm makes that call while the caches are empty,
    // because a compaction overwrites what it read.
    template <class F> void run(Trace& t, const F& fn) {
        if (!traced) return fn();                                        // the simulator has no fast dispatch
        const ttnn::QueueId q(0);
        if (!t.id) {
            fn();                                                        // compiles the programs
            t.id = ttnn::operations::trace::begin_trace_capture(dev.get(), q);
            fn();
            ttnn::operations::trace::end_trace_capture(dev.get(), *t.id, q);
        }
        ttnn::operations::trace::execute_trace(dev.get(), *t.id, q, false);
    }
};

// K and V of one layer: [1, KV, slots, hd], and the same buffers as tile-row blocks for paged_fill_cache
struct Cache {
    Tensor k, v, kb, vb;
    int kv, rows, hd;
    Cache(Card& c, int kv_, int rows_, int hd_) : kv(kv_), rows(rows_), hd(hd_) {
        const V zero((size_t)kv * rows * 32 * hd);                       // masked slots are still read: no NaN there
        k = c.put(zero, sh(1, kv, rows * 32, hd)), v = c.put(zero, sh(1, kv, rows * 32, hd));
        kb = Card::view(k, sh(kv * rows, 1, 32, hd)), vb = Card::view(v, sh(kv * rows, 1, 32, hd));
    }
    static void fill(const Tensor& block, const Tensor& x, const Tensor& table) {                 // x [1, 1, rows, hd]
        ttnn::experimental::paged_fill_cache(block, x, table, std::nullopt, 0, std::nullopt, std::nullopt);
    }
};

struct Attn { int H, KV, hd; float scale; };

// q [1, 1, H * 32, hd] (a tile row per head) against a cache under mask [1, 1, 32 * H / KV, slots] -> [1, 1, 32, H * hd]
static Tensor attend(const Attn& a, const Tensor& q, const Cache& c, const Tensor& mask) {
    ttnn::operations::transformer::SDPAProgramConfig pc{.compute_with_storage_grid_size = a.H >= 32 ? CoreCoord(8, 4) : CoreCoord(a.H, 1), .q_chunk_size = 32, .k_chunk_size = 256};
    pc.exp_approx_mode = false;
    Tensor y = ttnn::transformer::scaled_dot_product_attention(Card::view(q, sh(1, a.KV, a.H / a.KV * 32, a.hd)), c.k, c.v, mask, false,
                                                               a.scale, std::nullopt, L1, pc, Card::ck(MathFidelity::HiFi2, false, true));
    return Card::view(y, sh(1, 1, 32, a.H * a.hd));
}

struct RopeIn { Tensor cos, sin; };                                      // [1, 1, 32, hd] for the positions of a pass

struct Options {
    std::string model, draft, ids, log, force;                          // force (tests): the tokens to emit, drafted with every 5th wrong
    int n = 256, ctx = 8192, bits = 4, attn_bits = 4, top_k = 64;
    float temp = 0, top_p = 0.95f;
    uint64_t seed = 0;
    bool sim = false;
};

// ---------------------------------------------------------------- the model
struct Engine {
    static constexpr int TOPK = 64;
    struct Layer { Tensor n1, n2, n3, n4; Mat qkvg, o, gate, up, down; std::unique_ptr<Cache> c; bool local; };
    struct Conv { Mat proj; Tensor base; };
    struct DLayer { Tensor n1, n2, qkw; Mat qkv, o, gate, up, down; Conv ca, cm; std::unique_ptr<Cache> c; };
    struct Top { V val; std::vector<U32> id; };

    Options opt;
    Card card;
    Snapshot ts;
    std::unique_ptr<Snapshot> ds;
    std::string pre;
    int d, vocab;
    float eps, post_eps, mult, cap;
    double theta;
    int window;
    Attn ta, da;
    std::vector<Layer> layers;
    std::vector<DLayer> dlayers;
    std::vector<int> taps;
    int block = 1, mask_id = 0, dwindow = 0, groups = 0, cand = 0, rank = 0;
    float deps = 0;
    Tensor fnorm, dnorm, hnorm, trans, dkw, expand, stack2, merge2;
    Mat lm, dkv, hproj;
    std::vector<Mat> fc;                                                  // a part per tap
    std::unique_ptr<Slots> slots;
    int nc;                                                               // caches: local, global, drafter

    // inputs of the traces
    Tensor emb, bemb, row_map, bpt;
    RopeIn rp, brp;
    std::vector<Tensor> mask, pt, cpt;                                    // per cache kind
    // outputs
    Tensor hidden, xf, bx, bgate;
    std::vector<Tensor> ttop, dtop;
    Card::Trace t_body, t_head, t_ctx, t_block, t_dhead, t_compact;

    V codes_p, codes_s;
    std::vector<V> mask_embed;
    std::set<int> stop;
    std::mt19937_64 rng;
    FILE* log = nullptr;
    long passes = 0, kept = 0;

    explicit Engine(const Options& o) : opt(o), card(!o.sim), ts(o.model), rng(o.seed) {
        const auto t0 = Clock::now();
        const Json& top = ts.config;
        const Json& c = top.has("text_config") ? top["text_config"] : top;
        pre = ts.has("model.language_model.norm") ? "model.language_model." : "";
        d = c["hidden_size"].i(), vocab = c["vocab_size"].i(), eps = c["rms_norm_eps"].f(), post_eps = c["post_norm_eps"].f();
        mult = c["output_multiplier"].f(), cap = c["final_logit_softcapping"].f(), window = c["sliding_window"].i();
        theta = c["rope_parameters"]["rope_theta"].f();
        ta = {c["num_attention_heads"].i(), c["num_key_value_heads"].i(), c["head_dim"].i(), 0};
        ta.scale = c["qk_scale_factor"].f() / std::sqrt((float)ta.hd);
        for (const Json* j : {&top, &c})
            if (j->has("eos_token_id")) {
                const Json& e = (*j)["eos_token_id"];
                if (e.kind == Json::array) for (auto& x : e.arr) stop.insert(x.i()); else stop.insert(e.i());
            }
        if (!o.log.empty() && !(log = fopen(o.log.c_str(), "w"))) throw std::runtime_error("cannot write " + o.log);
        if (!o.draft.empty()) ds = std::make_unique<Snapshot>(o.draft);

        // a local layer needs the window before the pass: window / 32 full rows and one that is partly out
        const int rl = Slots::fit(window / 32 + 1, 8), rg = Slots::fit((o.ctx + 31) / 32, 8);
        std::vector<int> rings{rl, rg};
        if (ds) dwindow = ds->config["sliding_window"].i(), rings.push_back(Slots::fit(dwindow / 32 + 1, 8));
        slots = std::make_unique<Slots>(rings);
        nc = (int)rings.size();

        const int L = c["num_hidden_layers"].i();
        for (int l = 0; l < L; l++) {
            const std::string p = pre + "layers." + std::to_string(l) + ".", a = p + "self_attn.", m = p + "mlp.";
            Layer y;
            y.local = c["layer_types"][l].str == "sliding_attention";
            if (y.local != (c["layer_rope_theta"][l].f() != 0)) throw std::runtime_error("layer " + std::to_string(l) + ": rope and window differ");
            y.n1 = card.norm_weight(ts, p + "input_layernorm", 1), y.n2 = card.norm_weight(ts, p + "post_attention_layernorm", 1);
            y.n3 = card.norm_weight(ts, p + "pre_feedforward_layernorm", 1), y.n4 = card.norm_weight(ts, p + "post_feedforward_layernorm", 1);
            y.qkvg = card.matrix({{&ts, a + "q_proj", ta.hd}, {&ts, a + "k_proj", ta.hd}, {&ts, a + "v_proj"}, {&ts, a + "gate_proj"}}, o.attn_bits);
            y.o = card.matrix({{&ts, a + "o_proj"}}, o.attn_bits);
            y.gate = card.matrix({{&ts, m + "gate_proj"}}, o.bits), y.up = card.matrix({{&ts, m + "up_proj"}}, o.bits);
            y.down = card.matrix({{&ts, m + "down_proj"}}, o.bits);
            y.c = std::make_unique<Cache>(card, ta.KV, Slots::rows(rings[y.local ? 0 : 1]), ta.hd);
            layers.push_back(std::move(y));
            if (!o.sim) fprintf(stderr, "\rlayer %d / %d on the card, %.0f s", l + 1, L, since(t0));
        }
        fnorm = card.norm_weight(ts, pre + "norm", 0);
        lm = card.matrix({{&ts, "lm_head"}}, o.bits);

        emb = zeros(32, d), rp = {zeros(32, ta.hd), zeros(32, ta.hd)};
        V tr(1024);
        for (int i = 0; i < 32; i += 2) tr[i * 32 + i + 1] = 1, tr[(i + 1) * 32 + i] = -1;
        trans = card.put(tr, sh(1, 1, 32, 32));
        row_map = zeros((Slots::O + 1) * 32, (Slots::S + 1) * 32);
        if (ds) drafter();
        for (int k = 0; k < nc; k++) {
            const int R = Slots::rows(rings[k]), kv = k == 2 ? da.KV : ta.KV;
            mask.push_back(card.put(V((size_t)32 * R * 32), sh(1, 1, 32, R * 32), DataType::BFLOAT4_B));
            pt.push_back(card.ints(Shape({1, (U32)kv})));
            cpt.push_back(card.ints(Shape({1, (U32)(kv * (Slots::O + 1))})));
        }
        warm();
        if (!o.sim) fprintf(stderr, "\rmodel on the card in %.0f s              \n", since(t0));
    }
    // every stage once on zeros: compiled and captured before the first token, and before anything lies in the caches
    void warm() {
        card.run(t_body, [&] { body(); });
        card.run(t_head, [&] { ttop = head(xf); });
        if (ds) {
            card.run(t_ctx, [&] { ctx(); });
            card.run(t_block, [&] { draft_block(); });
            card.run(t_dhead, [&] { dtop = head(bx); });
        }
        card.run(t_compact, [&] { gather(); });
        read(ttop);                                                      // wait for all of it
    }
    ~Engine() { if (log) fclose(log); }

    Tensor zeros(int r, int c) { return card.put(V((size_t)r * c), sh(1, 1, r, c)); }

    void drafter() {
        const Json &c = ds->config, &f = c["dflash_config"];
        const int L = c["num_hidden_layers"].i();
        da = {c["num_attention_heads"].i(), c["num_key_value_heads"].i(), c["head_dim"].i(), 0};
        da.scale = 1 / std::sqrt((float)da.hd), deps = c["rms_norm_eps"].f();
        if (da.hd != ta.hd || c["rope_parameters"]["rope_theta"].f() != theta) throw std::runtime_error("the drafter's rotary tables differ");
        if (f["conv_kernel_size"].i() != 2) throw std::runtime_error("drafter: only two-tap convolutions");
        block = f["block_size"].i(), mask_id = f["mask_token_id"].i(), cand = f["selector_top_k"].i(), rank = f["selector_rank"].i();
        groups = d / f["conv_group_size"].i();
        for (auto& x : f["target_layer_ids"].arr) taps.push_back(x.i());
        for (size_t i = 0; i < taps.size(); i++) fc.push_back(card.matrix({{ds.get(), "fc", 0, (int)i * d, d}}, opt.bits));
        hnorm = card.norm_weight(*ds, "hidden_norm", 0), dnorm = card.norm_weight(*ds, "norm", 0);
        hproj = card.matrix({{ds.get(), "candidate_selector.hidden_projection"}}, 8);
        std::vector<Part> kv;
        V ckw;                                                            // k_norm of every layer, a tile row per head
        auto weights = [&](const std::string& n, int heads, V& out) {
            const V w = ds->all(n);
            for (int r = 0; r < heads * 32; r++) for (int i = 0; i < da.hd; i++) out.push_back(w[rope_row(i, da.hd)]);
        };
        for (int l = 0; l < L; l++) {
            const std::string p = "layers." + std::to_string(l) + ".", a = p + "self_attn.", m = p + "mlp.";
            DLayer y;
            y.n1 = card.norm_weight(*ds, p + "input_layernorm", 0), y.n2 = card.norm_weight(*ds, p + "post_attention_layernorm", 0);
            y.qkv = card.matrix({{ds.get(), a + "q_proj", da.hd}, {ds.get(), a + "k_proj", da.hd}, {ds.get(), a + "v_proj"}}, opt.attn_bits);
            y.o = card.matrix({{ds.get(), a + "o_proj"}}, opt.attn_bits);
            y.gate = card.matrix({{ds.get(), m + "gate_proj"}}, opt.bits), y.up = card.matrix({{ds.get(), m + "up_proj"}}, opt.bits);
            y.down = card.matrix({{ds.get(), m + "down_proj"}}, opt.bits);
            V w;
            weights(a + "q_norm", da.H, w), weights(a + "k_norm", da.KV, w);
            y.qkw = card.put(w, sh(1, 1, (da.H + da.KV) * 32, da.hd));
            weights(a + "k_norm", da.KV, ckw);
            y.ca = conv(p + "attention_conv"), y.cm = conv(p + "mlp_conv");
            y.c = std::make_unique<Cache>(card, da.KV, Slots::rows(slots->ring[2]), da.hd);
            dlayers.push_back(std::move(y));
        }
        for (const char* n : {"k_proj", "v_proj"})                        // the context's k and v of all layers: one product
            for (int l = 0; l < L; l++) kv.push_back({ds.get(), "layers." + std::to_string(l) + ".self_attn." + n, n[0] == 'k' ? da.hd : 0});
        dkv = card.matrix(kv, opt.attn_bits);
        dkw = card.put(ckw, sh(1, 1, L * da.KV * 32, da.hd));
        V e((size_t)groups * d), s2(64 * 32), m2(32 * 64);
        for (int i = 0; i < d; i++) e[(size_t)(i / (d / groups)) * d + i] = 1;
        for (int i = 0; i < 32; i++) {
            s2[i * 32 + i] = 1, m2[i * 64 + i] = m2[i * 64 + 32 + i] = 1;
            if (i) s2[(32 + i) * 32 + i - 1] = 1;
        }
        expand = card.put(e, sh(1, 1, groups, d)), stack2 = card.put(s2, sh(1, 1, 64, 32)), merge2 = card.put(m2, sh(1, 1, 32, 64));
        bemb = zeros(32, d), brp = {zeros(32, da.hd), zeros(32, da.hd)};
        bpt = card.ints(Shape({1, (U32)da.KV}));
        codes_p = ds->all("candidate_selector.predecessor_codebook"), codes_s = ds->all("candidate_selector.successor_codebook");
    }
    Conv conv(const std::string& n) {                                     // base [sides * taps * 32, d]: a tile row per tap
        const V b = ds->all(n + ".base_kernel");
        V w((size_t)4 * 32 * d);
        for (int k = 0; k < 4 * 32; k++) std::copy_n(&b[(size_t)(k / 32) * d], d, &w[(size_t)k * d]);
        return {card.matrix({{ds.get(), n + ".kernel_projection"}}, 8), card.put(w, sh(1, 1, 128, d))};
    }

    // ------------------------------------------------------------ on the card
    Tensor rotate(const Tensor& x, const RopeIn& r) {                     // x: tile rows of heads
        const int n = x.logical_shape()[2] / 32;
        return ttnn::experimental::rotary_embedding_llama(x, Card::tile(r.cos, n), Card::tile(r.sin, n), trans, false, L1, Card::ck(MathFidelity::HiFi2));
    }
    Tensor act_mul(const Tensor& a, const Tensor& b, UOp op, const MemoryConfig& m, DataType t = BF16) {  // a * op(b)
        const std::vector<Unary> act{op == UOp::SIGMOID ? Unary(op, {4.f, 0.f}) : Unary(op)};
        return ttnn::multiply(a, b, t, m, std::nullopt, {}, {}, act);
    }
    Tensor mlp(const Tensor& h, const Mat& gate, const Mat& up, const Mat& down) {
        // bfp8: every core of the next product holds all 624 tiles of its input, which in bf16 is most of its L1
        auto inner = [&] {
            Tensor g = card.linear(h, gate), u = card.linear(h, up);
            return act_mul(u, g, UOp::SILU, u.memory_config(), DataType::BFLOAT8_B);
        };
        return card.linear(inner(), down);
    }
    Tensor heads(const Tensor& y, int hd) {                               // a sharded product as one tile row per head
        const int N = y.logical_shape()[3];
        return Card::view(Card::l1(y), sh(1, 1, N / hd * 32, hd));
    }

    void body() {
        const int H = ta.H, KV = ta.KV;
        Tensor x = ttnn::to_memory_config(emb, card.ws(d));
        const RopeIn r{Card::tile(rp.cos, H + KV), Card::tile(rp.sin, H + KV)};
        const Tensor m[2] = {Card::tile(mask[0], H / KV), Card::tile(mask[1], H / KV)};
        std::optional<Tensor> tap;
        size_t nt = 0;
        for (size_t l = 0; l < layers.size(); l++) {
            Layer& y = layers[l];
            {
                Tensor a = heads(card.linear(card.norm(x, y.n1, eps), y.qkvg), ta.hd);
                Tensor qk = Card::row_norm(Card::rows(a, 0, H + KV), eps);
                if (y.local) qk = ttnn::experimental::rotary_embedding_llama(qk, r.cos, r.sin, trans, false, L1, Card::ck(MathFidelity::HiFi2));
                Cache::fill(y.c->kb, Card::rows(qk, H, H + KV), pt[!y.local]);
                Cache::fill(y.c->vb, Card::rows(a, H + KV, H + 2 * KV), pt[!y.local]);
                Tensor o = attend(ta, Card::rows(qk, 0, H), *y.c, m[!y.local]);
                Tensor g = Card::view(Card::rows(a, H + 2 * KV, 2 * H + 2 * KV), sh(1, 1, 32, H * ta.hd));
                o = card.linear(act_mul(o, g, UOp::SIGMOID, card.ws(H * ta.hd)), y.o);
                x = ttnn::add(x, card.norm(o, y.n2, post_eps), BF16, x.memory_config());
            }
            x = ttnn::add(x, card.norm(mlp(card.norm(x, y.n3, eps), y.gate, y.up, y.down), y.n4, post_eps), BF16, x.memory_config());
            if (nt < taps.size() && taps[nt] == (int)l) {                 // fc of the concatenated taps, one tap at a time
                Tensor f = card.linear(x, fc[nt++]);
                tap = tap ? ttnn::add(*tap, f, BF16, f.memory_config()) : f;
            }
        }
        if (tap) hidden = card.norm(*tap, hnorm, deps);
        xf = card.norm(x, fnorm, eps);
    }
    std::vector<Tensor> head(const Tensor& x) {                           // the TOPK largest products with the LM head per row
        return ttnn::topk(Card::cut(card.linear(x, lm), sh(0, 0, 0, 0), sh(1, 1, 32, vocab), DRAM), TOPK, -1, true, true);
    }
    void ctx() {                                                          // the drafter's k and v of the pass just verified
        const int n = (int)dlayers.size() * da.KV;
        Tensor a = heads(card.linear(hidden, dkv), da.hd);
        Tensor k = rotate(ttnn::multiply(Card::row_norm(Card::rows(a, 0, n), deps), dkw, BF16, L1), rp);
        for (size_t l = 0; l < dlayers.size(); l++) {
            const int i = (int)l * da.KV;
            Cache::fill(dlayers[l].c->kb, Card::rows(k, i, i + da.KV), pt[2]);
            Cache::fill(dlayers[l].c->vb, Card::rows(a, n + i, n + i + da.KV), pt[2]);
        }
    }
    // y = (base0 + c0) x + (base1 + c1) x_prev for both sides of a sublayer: the taps come from its normed input
    Tensor taps_of(const Tensor& h, const Conv& c) {
        Tensor g = Card::cut(card.linear(h, c.proj), sh(0, 0, 0, 0), sh(1, 1, 32, 4 * groups));
        return ttnn::add(card.matmul(Card::view(g, sh(1, 1, 128, groups)), expand), c.base, BF16, L1);
    }
    Tensor convolve(const Tensor& x, const Tensor& t, int side) {
        Tensor two = card.matmul(stack2, Card::l1(x));                    // x over x one row earlier
        return ttnn::to_memory_config(card.matmul(merge2, ttnn::multiply(Card::rows(t, 2 * side, 2 * side + 2), two, BF16, L1)), card.ws(d));
    }
    void draft_block() {
        const int H = da.H, KV = da.KV;
        Tensor x = ttnn::to_memory_config(bemb, card.ws(d));
        const RopeIn r{Card::tile(brp.cos, H + KV), Card::tile(brp.sin, H + KV)};
        const Tensor m = Card::tile(mask[2], H / KV);
        for (DLayer& y : dlayers) {
            {
                Tensor h = card.norm(x, y.n1, deps), t = taps_of(h, y.ca);
                Tensor a = heads(card.linear(convolve(h, t, 0), y.qkv), da.hd);
                Tensor qk = ttnn::multiply(Card::row_norm(Card::rows(a, 0, H + KV), deps), y.qkw, BF16, L1);
                qk = ttnn::experimental::rotary_embedding_llama(qk, r.cos, r.sin, trans, false, L1, Card::ck(MathFidelity::HiFi2));
                Cache::fill(y.c->kb, Card::rows(qk, H, H + KV), bpt);
                Cache::fill(y.c->vb, Card::rows(a, H + KV, H + 2 * KV), bpt);
                Tensor o = ttnn::to_memory_config(attend(da, Card::rows(qk, 0, H), *y.c, m), card.ws(H * da.hd));
                x = ttnn::add(x, convolve(card.linear(o, y.o), t, 1), BF16, x.memory_config());
            }
            Tensor h = card.norm(x, y.n2, deps), t = taps_of(h, y.cm);
            x = ttnn::add(x, convolve(mlp(convolve(h, t, 0), y.gate, y.up, y.down), t, 1), BF16, x.memory_config());
        }
        bx = card.norm(x, dnorm, deps);
        bgate = card.linear(bx, hproj);
    }
    void gather() {                                                       // slots.h: compaction of every cache
        auto one = [&](Cache& c, const Tensor& map, const Tensor& table) {
            for (auto [t, b] : {std::pair{&c.k, &c.kb}, {&c.v, &c.vb}}) {
                Tensor s = Card::cut(*t, sh(0, 0, 0, 0), sh(1, c.kv, (Slots::S + 1) * 32, c.hd));
                Cache::fill(*b, Card::view(card.matmul(map, s), sh(1, 1, c.kv * (Slots::O + 1) * 32, c.hd)), table);
            }
        };
        const Tensor m = Card::tile(row_map, ta.KV, 1);
        for (auto& y : layers) one(*y.c, m, cpt[!y.local]);
        if (ds) {
            const Tensor n = Card::tile(row_map, da.KV, 1);
            for (auto& y : dlayers) one(*y.c, n, cpt[2]);
        }
    }

    // ------------------------------------------------------------ on the host
    void put_rope(RopeIn& r, int p0) {
        const int hd = ta.hd;
        V c(32 * hd), s(32 * hd);
        for (int i = 0; i < hd / 2; i++) {
            const double f = std::pow(theta, -2.0 * i / hd);
            for (int k = 0; k < 32; k++) {
                c[k * hd + 2 * i] = c[k * hd + 2 * i + 1] = (float)std::cos((p0 + k) * f);
                s[k * hd + 2 * i] = s[k * hd + 2 * i + 1] = (float)std::sin((p0 + k) * f);
            }
        }
        card.write(r.cos, c), card.write(r.sin, s);
    }
    void put_mask(int c, int n, int own, bool causal, int win) {
        std::vector<U32> b(slots->pos[c].size() / 32 * 144);
        mask_tiles(slots->pos[c], slots->t, n, own, causal, win, (uint8_t*)b.data());
        card.write(mask[c], HostBuffer(std::move(b)));
    }
    void put_table(Tensor& t, int c, const std::vector<int>& dest) {      // tile rows of every head
        const int kv = c == 2 ? da.KV : ta.KV, R = Slots::rows(slots->ring[c]);
        std::vector<int32_t> v;
        for (int h = 0; h < kv; h++) for (int r : dest) v.push_back(h * R + r);
        card.write(t, v);
    }
    void put_embed(Tensor& t, const std::vector<int>& ids, bool normed) {
        V x((size_t)32 * d);
        for (size_t i = 0; i < ids.size(); i++) {
            float* r = &x[i * d];
            if (ids[i] < 0 || ids[i] >= vocab) throw std::runtime_error("token id " + std::to_string(ids[i]) + " is not in the vocabulary");
            ts.rows(pre + "embed_tokens", ids[i], 1, r);
            if (!normed) continue;
            double s = 0;
            for (int j = 0; j < d; j++) s += (double)r[j] * r[j];
            const float k = (float)(1 / std::sqrt(s / d + eps));
            for (int j = 0; j < d; j++) r[j] *= k;
        }
        card.write(t, x);
    }
    Top read(const std::vector<Tensor>& t) {
        Top r;
        r.val = t[0].to_vector<float>();
        if (t[1].dtype() == DataType::UINT16) {
            const auto v = t[1].to_vector<uint16_t>();
            r.id.assign(v.begin(), v.end());
        } else r.id = t[1].to_vector<U32>();
        return r;
    }

    // ids at positions t..: afterwards the card holds their residuals and k/v; commit(n, j) says how many stay
    void pass(const std::vector<int>& ids) {
        const int n = (int)ids.size();
        if (slots->t + n > opt.ctx) throw std::runtime_error("the context is full (--ctx " + std::to_string(opt.ctx) + ")");
        if (slots->must_compact(n)) {
            std::vector<std::vector<int>> dest;
            const auto map = slots->compact(dest);
            V p((size_t)(Slots::O + 1) * 32 * (Slots::S + 1) * 32);
            for (size_t i = 0; i < map.size(); i++) if (map[i] >= 0) p[i * (Slots::S + 1) * 32 + map[i]] = 1;
            card.write(row_map, p);
            for (int c = 0; c < nc; c++) put_table(cpt[c], c, dest[c]);
            card.run(t_compact, [&] { gather(); });
        }
        put_embed(emb, ids, true), put_rope(rp, slots->t);
        for (int c = 0; c < nc; c++) {
            put_table(pt[c], c, {slots->row(c, n)});
            if (c < 2) put_mask(c, n, slots->row(c, n), true, c ? 0 : window);
        }
        card.run(t_body, [&] { body(); });
        if (ds) card.run(t_ctx, [&] { ctx(); });
    }
    Top logits() {
        card.run(t_head, [&] { ttop = head(xf); });
        return read(ttop);
    }
    std::vector<int> propose(int anchor) {                                // greedy walk over the drafter's lattice
        std::vector<int> ids(block, mask_id);
        ids[0] = anchor;
        const int own = slots->scratch(2);
        put_embed(bemb, ids, false), put_rope(brp, slots->t), put_table(bpt, 2, {own}), put_mask(2, block, own, false, dwindow);
        card.run(t_block, [&] { draft_block(); });
        card.run(t_dhead, [&] { dtop = head(bx); });
        const Top top = read(dtop);
        const V gate = bgate.to_vector<float>();
        const int w = (int)(gate.size() / 32);
        std::vector<int> out;
        int prev = anchor;
        for (int i = 1; i < block; i++) {
            const float *p = &codes_p[(size_t)prev * rank], *g = &gate[(size_t)i * w];
            float best = -INFINITY;
            for (int k = 0; k < cand; k++) {
                const U32 id = top.id[i * TOPK + k];
                const float* s = &codes_s[(size_t)id * rank];
                float e = top.val[i * TOPK + k];
                for (int r = 0; r < rank; r++) e += p[r] * g[r] * s[r];
                if (e > best) best = e, prev = (int)id;
            }
            out.push_back(prev);
        }
        return out;
    }
    int pick(const Top& t, int row) {
        const float* z = &t.val[(size_t)row * TOPK];
        const U32* id = &t.id[(size_t)row * TOPK];
        if (opt.temp <= 0) return (int)id[0];
        const int k = std::min(opt.top_k, TOPK);
        std::vector<double> p(k);
        double sum = 0, keep = 0;
        for (int i = 0; i < k; i++) sum += p[i] = std::exp((cap * std::tanh(z[i] * mult / cap) - cap * std::tanh(z[0] * mult / cap)) / opt.temp);
        int m = 0;
        while (m < k && keep < opt.top_p * sum) keep += p[m++];
        double u = std::uniform_real_distribution<double>(0, keep)(rng);
        for (int i = 0; i < m; i++) if ((u -= p[i]) <= 0) return (int)id[i];
        return (int)id[m - 1];
    }

    // continues the conversation with the prompt; emit(token) for every new one. The last token is not in the caches yet:
    // it goes in front of the next prompt.
    std::vector<int> last, force;
    void generate(std::vector<int> prompt, int n, const std::function<void(int)>& emit) {
        prompt.insert(prompt.begin(), last.begin(), last.end());
        last.clear();
        if (prompt.empty()) throw std::runtime_error("an empty prompt");
        auto t0 = Clock::now();
        int m = 0;
        for (size_t i = 0; i < prompt.size(); i += m) {
            m = (int)std::min<size_t>(prompt.size() - i, 32 - slots->t % 32);      // so that whole rows go straight to the ring
            pass({prompt.begin() + i, prompt.begin() + i + m});
            slots->commit(m, m);
        }
        int made = 0;
        auto next = [&](const Top& t, int row) {
            const int x = made < (int)force.size() ? force[made] : pick(t, row);
            emit(x), made++;
            return x;
        };
        int tok = next(logits(), m - 1);
        const double tp = since(t0);
        t0 = Clock::now();
        const long p0 = passes;
        while (made < n && !stop.count(tok) && slots->t + block <= opt.ctx) {
            std::vector<int> ids{tok};
            if (ds) for (int x : propose(tok)) ids.push_back(x);
            for (size_t i = 1, k = made; i < ids.size() && k < force.size(); i++, k++) ids[i] = k % 5 == 4 ? (force[k] + 1) % vocab : force[k];
            pass(ids);
            const Top top = logits();
            int j = 0;
            if (log) note(ids, top);
            do tok = next(top, j++);                                      // the target's own choice at every row; go on while it was drafted
            while (j < (int)ids.size() && ids[j] == tok && made < n && !stop.count(tok));
            slots->commit((int)ids.size(), j);
            passes++, kept += j;
        }
        last = {tok};
        const double td = since(t0);
        fprintf(stderr, "prompt %zu tokens in %.2f s; %d tokens in %.2f s = %.1f tokens/s, %.2f per pass\n", prompt.size(), tp, made - 1, td,
                (made - 1) / td, passes > p0 ? (double)(made - 1) / (passes - p0) : 0.0);
    }
    void note(const std::vector<int>& ids, const Top& t) {                // one JSON line per pass, for glimmer/test_sim.py
        fprintf(log, "{\"t\": %d, \"ids\": [", slots->t);
        for (size_t i = 0; i < ids.size(); i++) fprintf(log, "%s%d", i ? ", " : "", ids[i]);
        fprintf(log, "], \"top\": [");
        for (size_t i = 0; i < ids.size(); i++) {
            fprintf(log, "%s[", i ? ", " : "");
            for (int k = 0; k < 4; k++) fprintf(log, "%s[%u, %.6g]", k ? ", " : "", t.id[i * TOPK + k], t.val[i * TOPK + k]);
            fprintf(log, "]");
        }
        fprintf(log, "]}\n");
        fflush(log);
    }
};

}  // namespace glimmer

int main(int argc, char** argv) {
    glimmer::Options o;
    try {
        for (int i = 1; i < argc; i++) {
            const std::string a = argv[i];
            if (a == "--sim") { o.sim = true; continue; }
            if (i + 1 >= argc) throw std::runtime_error("usage: glimmer --model DIR [--draft DIR] [--ids \"1 2 3\"] [-n 256] [--ctx 8192] [--temp 0] "
                                                        "[--top-p 0.95] [--top-k 64] [--seed 0] [--bits 4|8] [--attn-bits 4|8] [--log FILE] [--sim]");
            const std::string v = argv[++i];
            if (a == "--model") o.model = v;
            else if (a == "--draft") o.draft = v;
            else if (a == "--ids") o.ids = v;
            else if (a == "--log") o.log = v;
            else if (a == "--force") o.force = v;
            else if (a == "-n") o.n = std::stoi(v);
            else if (a == "--ctx") o.ctx = std::stoi(v);
            else if (a == "--temp") o.temp = std::stof(v);
            else if (a == "--top-p") o.top_p = std::stof(v);
            else if (a == "--top-k") o.top_k = std::stoi(v);
            else if (a == "--seed") o.seed = std::stoull(v);
            else if (a == "--bits") o.bits = std::stoi(v);
            else if (a == "--attn-bits") o.attn_bits = std::stoi(v);
            else throw std::runtime_error("unknown option " + a);
        }
        if (o.model.empty()) throw std::runtime_error("--model DIR is needed");
        for (int b : {o.bits, o.attn_bits}) if (b != 4 && b != 8) throw std::runtime_error("--bits and --attn-bits take 4 or 8");
        glimmer::Engine e(o);
        std::istringstream fs(o.force);
        for (int x; fs >> x;) e.force.push_back(x);
        auto turn = [&](const std::string& line) {
            std::istringstream ss(line);
            std::vector<int> ids;
            for (int x; ss >> x;) ids.push_back(x);
            if (ids.empty()) return;
            e.generate(ids, o.n, [](int t) { printf("%d ", t); fflush(stdout); });
            printf("\n");
            fflush(stdout);
        };
        if (!o.ids.empty()) turn(o.ids);
        else for (std::string line; std::getline(std::cin, line);) turn(line);         // a conversation, one turn per line
    } catch (const std::exception& e) {
        fprintf(stderr, "glimmer: %s\n", e.what());
        return 1;
    }
}
