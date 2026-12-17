// src/ds4/ds4_store.hpp - the RAM expert store (--ssd-cache; opt-in): the CPU lane's experts that are read in place (a
// GGUF's routed experts the GPUs do not hold, --mmap-experts) kept whole in RAM slots of the store's own instead of the
// OS page cache - which knows nothing of which experts are hot, reads a page at a time as the lane faults, and gives
// them up to any other I/O.
//  - a slot holds one expert: its three matrices, each in a region of whole 4096-byte pages, read from the model's
//    files past the page cache (Linux: O_DIRECT - Pack's dfds; elsewhere, or where the file system refuses it, through
//    the buffered handles).  To keep zero-copy PCIe / L2 cache-line reads and SIMD loads aligned even on 32-byte-aligned
//    GGUF packs, each matrix is placed at (file offset % 4096) rounded down to kMatAlign (128 B): unbuffered reads read
//    at the page boundary and memmove down in place only when raw_lead != aligned, while buffered reads and put() write
//    straight to the aligned offset (zero extra RAM; aligned + ceil(bytes/16)*16 <= room - 113)
//  - layers are grouped into exact page-aligned size classes so mixed-quant models do not pad smaller layers to the
//    largest layer's slot size
//  - which expert gives way: lru (the least recently asked for) or lfu (the lowest heat - its asks, decayed layer by
//    layer), never one a window is computing (pinned) or one still being read
//  - reads queue by kind: a demand read (the CPU lane waits for it) always before a guess (the lookahead's); a guess
//    asked for becomes a demand read, and a guess still queued once the token is past its layer is dropped unread
//  - the slots come in chunks as they are first needed, while `grow_room` of RAM stays free beside them; watch() gives
//    chunks back from the end when the free RAM falls below `floor`
//  - optional GPU zero-copy pinning (map_chunk / unmap_chunk / pin_budget): chunks are pinned synchronously during load
//    preload, then set_runtime_mode() defers any runtime pins/unmaps to drain_gpu_work() at GPU-idle quiescent points so
//    watch()/shrink() never calls cudaHostUnregister while holding mu_ or while a GPU kernel spins on the CPU lane
//  - put(): an expert whose bytes are in memory already (one the VRAM cache gives back to the CPU lane) copied into a
//    slot - no read
// Host code only (no GPU runtime): tests/ds4_store_test.cpp runs it over a file of fake experts.
#pragma once

#include "ds4_os.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace maya::ds4 {

/// --ssd-cache auto's size: the RAM free now less `room` (the system's and the owner's programs), at most `cap` (every
/// expert it could hold); 0 below `min` (too little to be worth a store)
inline uint64_t store_auto_bytes(uint64_t avail, uint64_t room, uint64_t cap, uint64_t min) {
    if (avail == ~uint64_t{0} || avail <= room) return 0;
    const uint64_t b = std::min(avail - room, cap);
    return b >= min ? b : 0;
}

class ExpertStore {
public:
    static constexpr uint64_t kAlign = os::kDirectAlign;
    static constexpr uint64_t kMatAlign = 128;   // 64B CPU/PCIe + 128B GPU L2 cache-line alignment inside each region
    static constexpr size_t kMaxVictimScan = 64; // max nodes scanned per list in victim() once an eligible slot is seen
    static_assert((kMatAlign & (kMatAlign - 1)) == 0 && kMatAlign <= kAlign && (kAlign % kMatAlign) == 0,
                  "kMatAlign must be a power of two dividing kAlign");
    /// a layer's experts in the files: expert e's matrix r (0 gate, 1 up, 2 down) is bytes[r] at off[r] + e stride[r]
    /// of file file[r] (n_exp 0: a layer the store does not cover)
    struct Geo {
        int n_exp = 0;
        int file[3] = {-1, -1, -1};
        uint64_t off[3] = {0, 0, 0}, stride[3] = {0, 0, 0}, bytes[3] = {0, 0, 0};
    };
    /// the model's files: each one's handle for buffered reads from any thread (os::open_par), its unbuffered one
    /// (os::open_direct; kBadFd: none) and its path (for `unbuffered`)
    struct Files {
        std::vector<os::fd_t> buf, direct;
        std::vector<std::string> paths;
    };
    enum Policy { kLru = 0, kLfu = 1 };
    enum GuessEvict {
        kGuessEvictAny = 0,    // legacy: may evict any unpinned ready slot
        kGuessNoEvict = 1,     // only take a free slot or grow (never evict)
        kGuessEvictCold = 2,   // free/grow, else oldest unpinned ready unused guess or heat==0 (plus guess_reserve cap)
    };
    /// (tests) a read about to start
    struct ReadNote {
        int layer, e, r;
        bool guess;
        const uint8_t* dst;   // (where the aligned read starts: a page boundary)
        uint64_t off, len;
    };
    struct Cfg {
        size_t budget = 0;                     // bytes at most (whole slots)
        size_t floor = (size_t) 4 << 30;       // free RAM below this: watch() gives chunks back
        size_t grow_room = (size_t) 8 << 30;   // a new chunk only while this much RAM stays free beside it
        size_t chunk_slots = 32;               // slots a chunk (the unit of growing and of giving back)
        Policy policy = kLru;
        int readers = 8;                       // reading threads
        float decay = 0.9f;                    // lfu: a layer's heats x decay every `decay_every` asks of the layer
        int decay_every = 256;
        // (Windows) each reader its own FILE_FLAG_NO_BUFFERING handles (os::open_unbuffered) - Windows' unbuffered
        // reads of a mapped file take a slow path (ds4_os.hpp), so off by default there: the buffered handles
        bool unbuffered = false;
        std::function<uint64_t()> ram_avail;   // the RAM this process can still get (null or ~0: unknown)
        std::function<void(const ReadNote&)> before_read;   // (tests) called by a reader before each read
        std::function<uint8_t*(void*, size_t)> map_chunk;   // optional: pin & map chunk for GPU zero-copy -> device ptr
        std::function<void(void*)> unmap_chunk;             // optional: unpin chunk before os::anon_free
        size_t pin_budget = 0;                              // optional max bytes to pin (0: unlimited)
        // Optional profile-weighted class budgets (empty: legacy uniform split by total_exps * slot_bytes).
        // [layer][e] positive weight (e.g. per-layer normalized share; <= 0 excluded for VRAM-resident/unseen).
        std::vector<std::vector<float>> expert_weight;
        std::vector<int> layer_resident;   // optional [layer] VRAM-resident expert count (subtracted from total_exps)
        std::vector<size_t> layer_reserve;   // optional [layer] minimum reserved slots (allocated before greedy/split)
        // When pin_budget > 0 && pin_budget < budget_bytes(), prioritize classes by max layer_pin_prio (or slot_bytes
        // when layer_pin_prio is empty and pin_large_first is true) via per-class whole-chunk pin caps.
        bool pin_large_first = false;
        std::vector<float> layer_pin_prio;
        int wait_spin_us = 150;         // bounded spin in next() before done_cv_.wait_for (0: disable)
        size_t guess_reserve = 0;       // max slots/class kGuessEvictCold may fill by evicting LFU victim
        size_t guess_max_queued = 0;    // cap on queued lookahead guesses in experts (0: unlimited)
        // Optional prior-seeded LFU heat from expert_weight[l][e] / median_nz_l in init() (0: legacy all-zero start).
        float prior_heat_scale = 0.0f;
        float prior_heat_cap = 4.0f;    // max seeded heat (0: uncapped)
        // Optional S3-FIFO probation fraction per class (0: disabled; e.g. 0.10 reserves ~10% of class slots for 1-hit
        // scan probation, promoting on a 2nd real ask and tracking evicted untouched slots in a per-expert ghost window).
        float prob_frac = 0.0f;
    };
    /// counters (any thread): asks served from a slot, asks read (or not: no_slot), the lookahead's guesses (asked for
    /// later, given up unasked, dropped unread), slots given up for another expert, reads failed, experts put, bytes
    /// read (of them unbuffered), the CPU lane's waits for reads, chunks given back
    struct Counts {
        std::atomic<int64_t> hits{0}, misses{0}, no_slot{0}, guesses{0}, guess_used{0}, guess_wasted{0}, cancelled{0},
            evicted{0}, failed{0}, put{0}, bytes{0}, direct_bytes{0}, wait_ns{0}, shrunk{0}, warmed{0},
            warm_cancelled{0};
        std::atomic<int64_t> direct_off{0};   // files whose unbuffered reads failed where buffered ones worked
    };
    /// a window's experts of one layer from begin() to release(): st[i] kHit (in its slot, pinned - mat() reads it),
    /// kMiss (its read under way, the slot pinned), kNone (no slot to be had, or its read failed: read it in place)
    static constexpr uint8_t kHit = 0, kMiss = 1, kNone = 2;
    struct Hold {
        int layer = -1;
        std::vector<int> e, slot;
        std::vector<uint8_t> st;
        std::vector<char> given;   // (next) handed out already
    };

    ExpertStore() = default;
    ExpertStore(const ExpertStore&) = delete;
    ExpertStore& operator=(const ExpertStore&) = delete;
    ~ExpertStore() {
        {
            std::lock_guard<std::mutex> lk(w_mu_);
            w_quit_ = true;
        }
        w_cv_.notify_all();
        if (w_th_.joinable()) w_th_.join();
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            quit_ = true;
            demand_q_.clear();
            guess_q_.clear();
            warm_q_.clear();
        }
        q_cv_.notify_all();
        reopen_cv_.notify_all();
        for (std::thread& t : th_) t.join();   // (a read under way ends first: it writes into a chunk)
        for (const Chunk& c : retired_pinned_) {
            if (c.dev_ptr != nullptr && cfg_.unmap_chunk) cfg_.unmap_chunk(c.ptr);
            os::anon_free(c.ptr, c.bytes);
        }
        retired_pinned_.clear();
        for (const SClass& sc : classes_) {
            for (const Chunk& c : sc.chunks) {
                if (c.dev_ptr != nullptr && cfg_.unmap_chunk) cfg_.unmap_chunk(c.ptr);
                os::anon_free(c.ptr, c.bytes);
            }
        }
    }

    /// a single layer's page-aligned slot bytes, region offsets (tr), and region sizes (room)
    static size_t layer_slot_bytes(const Geo& g, size_t* tr = nullptr, size_t* room = nullptr) {
        size_t off = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t rm = (size_t) ((g.bytes[r] + 2 * kAlign - 1) / kAlign * kAlign);
            if (tr != nullptr) tr[r] = off;
            if (room != nullptr) room[r] = rm;
            off += rm;
        }
        return off;
    }

    /// a slot's bytes for these layers, and where matrix r's region starts in it (tr): each region holds the aligned
    /// read's span of the layers' largest matrix r - the matrix and its lead, whole pages
    static size_t slot_layout(const std::vector<Geo>& geo, size_t* tr = nullptr) {
        size_t off = 0;
        for (int r = 0; r < 3; ++r) {
            size_t room = 0;
            for (const Geo& g : geo)
                if (g.n_exp > 0) room = std::max<size_t>(room, (size_t) ((g.bytes[r] + 2 * kAlign - 1) / kAlign * kAlign));
            if (tr != nullptr) tr[r] = off;
            off += room;
        }
        return off;
    }

    bool init(const Cfg& c, const std::vector<Geo>& geo, const Files& files, std::string& err) {
        cfg_ = c;
        geo_ = geo;
        files_ = files;
        for (const Geo& g : geo_)
            for (int r = 0; r < 3 && g.n_exp > 0; ++r)
                if (g.file[r] < 0 || (size_t) g.file[r] >= files_.buf.size() || g.bytes[r] == 0) {
                    err = "the RAM store: a layer's expert matrix in no file";
                    return false;
                }
        slot_bytes_ = slot_layout(geo_, tr_);
        if (slot_bytes_ == 0) {
            err = "the RAM store: no layer of experts to hold";
            return false;
        }
        // Group layers into exact page-aligned size classes so smaller layers do not waste padding RAM.
        cls_of_.assign(geo_.size(), -1);
        classes_.clear();
        uint64_t total_cap = 0, non_res_cap = 0;
        for (size_t l = 0; l < geo_.size(); ++l) {
            const Geo& g = geo_[l];
            if (g.n_exp <= 0) continue;
            size_t tr[3] = {}, rm[3] = {};
            const size_t sb = layer_slot_bytes(g, tr, rm);
            int ci = -1;
            for (size_t k = 0; k < classes_.size(); ++k) {
                if (classes_[k].room[0] == rm[0] && classes_[k].room[1] == rm[1] && classes_[k].room[2] == rm[2]) {
                    ci = (int) k;
                    break;
                }
            }
            if (ci < 0) {
                SClass sc;
                for (int r = 0; r < 3; ++r) { sc.tr[r] = tr[r]; sc.room[r] = rm[r]; }
                sc.slot_bytes = sb;
                sc.chunk_slots = std::max<size_t>(1, cfg_.chunk_slots);
                classes_.push_back(sc);
                ci = (int) classes_.size() - 1;
            }
            cls_of_[l] = ci;
            SClass& sc = classes_[(size_t) ci];
            sc.total_exps += (size_t) g.n_exp;
            const size_t res = l < cfg_.layer_resident.size()
                                   ? (size_t) std::max(0, std::min(g.n_exp, cfg_.layer_resident[l]))
                                   : 0;
            const size_t nr = (size_t) g.n_exp - res;
            sc.non_res_exps += nr;
            if (l < cfg_.layer_reserve.size()) sc.reserve += std::min(nr, cfg_.layer_reserve[l]);
            total_cap += (uint64_t) g.n_exp * (uint64_t) sb;
            non_res_cap += (uint64_t) nr * (uint64_t) sb;
            if (l < cfg_.layer_pin_prio.size()) {
                const float pr = cfg_.layer_pin_prio[l];
                if (pr == pr && (!sc.has_pin_prio || pr > sc.pin_prio)) {
                    sc.pin_prio = pr;
                    sc.has_pin_prio = true;
                }
            }
        }
        if (classes_.empty() || total_cap == 0) {
            err = "the RAM store: no layer of experts to hold";
            return false;
        }
        const bool have_res = !cfg_.layer_resident.empty();
        struct Cand {
            double hpb;
            float w;
            int ci;
        };
        std::vector<Cand> cands;
        for (size_t l = 0; l < geo_.size() && l < cfg_.expert_weight.size(); ++l) {
            const int ci = cls_of_[l];
            if (ci < 0) continue;
            const auto& lw = cfg_.expert_weight[l];
            const size_t ne = std::min((size_t) geo_[l].n_exp, lw.size());
            const double inv_sb = 1.0 / (double) classes_[(size_t) ci].slot_bytes;
            for (size_t e = 0; e < ne; ++e)
                if (lw[e] > 0.0f) cands.push_back({(double) lw[e] * inv_sb, lw[e], ci});
        }
        size_t used_b = 0;
        if (!cands.empty()) {
            // Greedy hits-per-byte (weight / slot_bytes) allocation across size classes.
            std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
                if (a.hpb != b.hpb) return a.hpb > b.hpb;
                if (a.w != b.w) return a.w > b.w;
                return a.ci < b.ci;
            });
            for (SClass& sc : classes_) sc.nmax = 0;
            // Reserve per-class floor slots (or 1 slot per active class with non-resident capacity so none starves to
            // 0), clamped against cfg_.budget.  Explicit layer_reserve slots do not skip CPU-lane greedy candidates.
            std::vector<size_t> skip(classes_.size(), 0);
            for (size_t k = 0; k < classes_.size(); ++k) {
                SClass& sc = classes_[k];
                const size_t cap_c = (have_res && non_res_cap > 0) ? sc.non_res_exps : sc.total_exps;
                const size_t want_init = sc.reserve > 0 ? std::min(cap_c, sc.reserve) : (cap_c > 0 ? 1 : 0);
                const size_t fit = used_b < cfg_.budget ? (cfg_.budget - used_b) / sc.slot_bytes : 0;
                const size_t init_n = std::min(want_init, fit);
                if (init_n > 0) {
                    sc.nmax = init_n;
                    skip[k] = (sc.reserve == 0) ? init_n : 0;
                    used_b += init_n * sc.slot_bytes;
                }
            }
            for (const Cand& x : cands) {
                SClass& sc = classes_[(size_t) x.ci];
                const size_t cap_c = (have_res && non_res_cap > 0) ? sc.non_res_exps : sc.total_exps;
                if (skip[(size_t) x.ci] > 0) {
                    --skip[(size_t) x.ci];
                    continue;
                }
                if (sc.nmax < cap_c && used_b + sc.slot_bytes <= cfg_.budget) {
                    ++sc.nmax;
                    used_b += sc.slot_bytes;
                }
            }
        } else {
            // Split budget proportionally across size classes by each class's non-resident bytes (legacy: total_exps),
            // honoring any per-class `reserve` slots first (clamped against cfg_.budget).
            uint64_t denom = 0;
            for (SClass& sc : classes_) {
                sc.nmax = 0;
                const size_t ex = (have_res && non_res_cap > 0) ? sc.non_res_exps : sc.total_exps;
                const size_t fit = used_b < cfg_.budget ? (cfg_.budget - used_b) / sc.slot_bytes : 0;
                const size_t init_n = std::min(std::min(ex, sc.reserve), fit);
                sc.nmax = init_n;
                used_b += init_n * sc.slot_bytes;
                denom += (uint64_t) (ex - init_n) * (uint64_t) sc.slot_bytes;
            }
            const size_t rem_b = cfg_.budget > used_b ? cfg_.budget - used_b : 0;
            if (denom > 0 && rem_b > 0) {
                for (SClass& sc : classes_) {
                    const size_t ex = (have_res && non_res_cap > 0) ? sc.non_res_exps : sc.total_exps;
                    const size_t rem_ex = ex > sc.nmax ? ex - sc.nmax : 0;
                    const double share = (double) ((uint64_t) rem_ex * (uint64_t) sc.slot_bytes) / (double) denom;
                    const size_t want = (size_t) ((double) rem_b * share / (double) sc.slot_bytes);
                    const size_t fit = used_b < cfg_.budget ? (cfg_.budget - used_b) / sc.slot_bytes : 0;
                    const size_t add = std::min(rem_ex, std::min(want, fit));
                    sc.nmax += add;
                    used_b += add * sc.slot_bytes;
                }
            }
        }
        // Distribute remaining budget round-robin: first up to non-resident capacity, then up to total_exps.
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 0 && !(have_res && non_res_cap > 0)) continue;
            for (bool added = true; added;) {
                added = false;
                for (SClass& sc : classes_) {
                    const size_t lim = pass == 0 ? sc.non_res_exps : sc.total_exps;
                    if (sc.nmax < lim && used_b + sc.slot_bytes <= cfg_.budget) {
                        ++sc.nmax;
                        used_b += sc.slot_bytes;
                        added = true;
                    }
                }
            }
        }
        nmax_ = 0;
        max_chunk_bytes_ = 0;
        for (SClass& sc : classes_) {
            sc.first = nmax_;
            nmax_ += sc.nmax;
            max_chunk_bytes_ =
                std::max(max_chunk_bytes_, std::min(sc.chunk_slots, std::max<size_t>(1, sc.nmax)) * sc.slot_bytes);
        }
        budget_bytes_ = used_b;
        pin_order_.resize(classes_.size());
        for (size_t k = 0; k < classes_.size(); ++k) pin_order_[k] = k;
        pin_prio_on_ = cfg_.pin_budget > 0 && cfg_.pin_budget < used_b && classes_.size() > 1 &&
                       (!cfg_.layer_pin_prio.empty() || cfg_.pin_large_first);
        if (pin_prio_on_) {
            for (SClass& sc : classes_)
                if (!sc.has_pin_prio) sc.pin_prio = (float) sc.slot_bytes;
            std::stable_sort(pin_order_.begin(), pin_order_.end(), [&](size_t a, size_t b) {
                if (classes_[a].pin_prio != classes_[b].pin_prio) return classes_[a].pin_prio > classes_[b].pin_prio;
                return classes_[a].slot_bytes > classes_[b].slot_bytes;
            });
            size_t rem = cfg_.pin_budget;
            for (size_t k : pin_order_) {
                SClass& sc = classes_[k];
                size_t cap = 0, left = sc.nmax;
                while (left > 0) {
                    const size_t n = std::min(sc.chunk_slots, left);
                    const size_t cb = n * sc.slot_bytes;
                    if (cb > rem) break;
                    cap += cb;
                    rem -= cb;
                    left -= n;
                }
                sc.pin_cap = cap;
            }
        }
        if (nmax_ == 0) {
            err = "the RAM store: its size holds no expert";
            return false;
        }
        chunk_slots_ = std::max<size_t>(1, cfg_.chunk_slots);
        no_direct_.reset(new std::atomic<bool>[files_.buf.size() + 1]);
        for (size_t i = 0; i <= files_.buf.size(); ++i) no_direct_[i].store(false, std::memory_order_relaxed);
        slots_.reset(new Slot[nmax_]);
        const float pf =
            (cfg_.prob_frac > 0.0f && cfg_.prob_frac == cfg_.prob_frac) ? std::min(0.9f, cfg_.prob_frac) : 0.0f;
        for (size_t k = 0; k < classes_.size(); ++k) {
            SClass& sc = classes_[k];
            sc.prob_cap = pf > 0.0f && sc.nmax >= 2
                              ? std::min(sc.nmax - 1, std::max<size_t>(1, (size_t) ((double) sc.nmax * (double) pf + 0.5)))
                              : 0;
            for (size_t i = 0; i < sc.nmax; ++i) slots_[sc.first + i].cls = (int) k;
        }
        where_.resize(geo_.size());
        heat_.resize(geo_.size());
        ghost_.resize(geo_.size());
        asks_.assign(geo_.size(), 0);
        const bool seed_prior = cfg_.prior_heat_scale > 0.0f && cfg_.prior_heat_scale == cfg_.prior_heat_scale;
        const float p_cap = cfg_.prior_heat_cap > 0.0f ? cfg_.prior_heat_cap : 1e9f;
        std::vector<float> nz_tmp;
        for (size_t l = 0; l < geo_.size(); ++l) {
            const size_t ne = (size_t) std::max(0, geo_[l].n_exp);
            where_[l].assign(ne, -1);
            heat_[l].assign(ne, 0.0f);
            ghost_[l].assign(ne, 0u);
            if (seed_prior && l < cfg_.expert_weight.size()) {
                const auto& lw = cfg_.expert_weight[l];
                const size_t wn = std::min(ne, lw.size());
                nz_tmp.clear();
                for (size_t e = 0; e < wn; ++e)
                    if (lw[e] > 0.0f && lw[e] == lw[e]) nz_tmp.push_back(lw[e]);
                if (!nz_tmp.empty()) {
                    const size_t mid = nz_tmp.size() / 2;
                    std::nth_element(nz_tmp.begin(), nz_tmp.begin() + (std::ptrdiff_t) mid, nz_tmp.end());
                    const float med = nz_tmp[mid];
                    if (med > 0.0f) {
                        const float scale = cfg_.prior_heat_scale / med;
                        for (size_t e = 0; e < wn; ++e)
                            if (lw[e] > 0.0f && lw[e] == lw[e]) heat_[l][e] = std::min(p_cap, lw[e] * scale);
                    }
                }
            }
        }
        for (int i = 0; i < std::max(1, cfg_.readers); ++i) th_.emplace_back([this] { reader(); });
        return true;
    }

    /// Synchronously close every reader thread's cached per-thread file handles (e.g. before unmapping views on Windows
    /// so the OS handle count drops to zero and NTFS tears down the mapped section).
    void flush_handles() {
        std::unique_lock<std::mutex> lk(q_mu_);
        if (quit_ || th_.empty()) return;
        reopen_ack_ = 0;
        reopen_gen_.fetch_add(1, std::memory_order_release);
        q_cv_.notify_all();
        reopen_cv_.wait(lk, [&] { return quit_ || reopen_ack_ >= th_.size(); });
    }
    void set_buf_fds(const std::vector<os::fd_t>& buf, const std::vector<os::fd_t>& direct = {}) {
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            files_.buf = buf;
            if (!direct.empty()) files_.direct = direct;
        }
        flush_handles();
    }

    size_t slot_bytes() const { return slot_bytes_; }
    size_t budget_bytes() const { return budget_bytes_; }
    size_t num_classes() const { return classes_.size(); }
    bool pinned() const { return pinned_bytes_.load(std::memory_order_relaxed) > 0; }
    size_t pinned_bytes() const { return pinned_bytes_.load(std::memory_order_relaxed); }
    /// Switch to runtime mode after startup preload: never invoke GPU pin/unpin callbacks while holding mu_ or from
    /// background/service threads (where cudaHostUnregister would deadlock with GPU spin-wait kernels).
    void set_runtime_mode() {
        std::lock_guard<std::mutex> lk(mu_);
        runtime_mode_ = true;
    }
    /// Unpin every pinned chunk immediately (only call when the GPU is idle, e.g. load-time lane teardown).
    void unpin_all() {
        std::vector<uint8_t*> ptrs;
        {
            std::lock_guard<std::mutex> lk(mu_);
            pin_ok_ = false;
            pending_pin_n_.store(0, std::memory_order_release);
            for (SClass& sc : classes_) {
                for (Chunk& ch : sc.chunks) {
                    if (ch.dev_ptr != nullptr) {
                        ptrs.push_back(ch.ptr);
                        ch.dev_ptr = nullptr;
                    }
                }
                for (size_t i = 0; i < sc.nalloc; ++i) slots_[sc.first + i].dev_base = nullptr;
                sc.pinned_bytes = 0;
            }
            pinned_bytes_.store(0, std::memory_order_relaxed);
        }
        if (cfg_.unmap_chunk)
            for (uint8_t* p : ptrs) cfg_.unmap_chunk(p);
    }
    /// deferred pins / unpins wait for drain_gpu_work (any thread; lock-free)
    bool gpu_work_pending() const {
        return retired_n_.load(std::memory_order_acquire) != 0 || pending_pin_n_.load(std::memory_order_acquire) != 0;
    }
    /// Execute deferred GPU unmaps/frees and runtime chunk pins at a GPU-idle quiescent point (main thread, after
    /// stream sync). Fast path is a single atomic check with zero locking.
    void drain_gpu_work() {
        if (!gpu_work_pending()) return;
        std::vector<Chunk> unmap_list;
        {
            std::lock_guard<std::mutex> lk(mu_);
            unmap_list.swap(retired_pinned_);
            retired_n_.store(0, std::memory_order_release);
        }
        for (const Chunk& ch : unmap_list) {
            if (ch.dev_ptr != nullptr && cfg_.unmap_chunk) cfg_.unmap_chunk(ch.ptr);
            os::anon_free(ch.ptr, ch.bytes);
        }
        while (pending_pin_n_.load(std::memory_order_acquire) > 0) {
            uint8_t* ptr = nullptr;
            size_t bytes = 0;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!pin_ok_ || !cfg_.map_chunk) {
                    pending_pin_n_.store(0, std::memory_order_release);
                    break;
                }
                bool found = false;
                for (size_t k : pin_order_) {
                    SClass& sc = classes_[k];
                    for (Chunk& ch : sc.chunks) {
                        if (ch.dev_ptr == nullptr && can_pin_chunk(sc, ch.bytes)) {
                            ptr = ch.ptr;
                            bytes = ch.bytes;
                            pinning_ptr_ = ptr;
                            found = true;
                            break;
                        }
                    }
                    if (found) break;
                }
                if (!found) {
                    pending_pin_n_.store(0, std::memory_order_release);
                    break;
                }
            }
            uint8_t* dp = cfg_.map_chunk(ptr, bytes);
            {
                std::lock_guard<std::mutex> lk(mu_);
                pinning_ptr_ = nullptr;
                if (dp == nullptr) {
                    pin_ok_ = false;
                    pending_pin_n_.store(0, std::memory_order_release);
                    break;
                }
                bool attached = false;
                for (SClass& sc : classes_) {
                    size_t off = 0;
                    for (Chunk& ch : sc.chunks) {
                        const size_t c_slots = ch.bytes / sc.slot_bytes;
                        if (ch.ptr == ptr) {
                            ch.dev_ptr = dp;
                            const size_t base_idx = sc.first + off;
                            for (size_t i = 0; i < c_slots; ++i)
                                slots_[base_idx + i].dev_base = dp + i * sc.slot_bytes;
                            sc.pinned_bytes += bytes;
                            pinned_bytes_.fetch_add(bytes, std::memory_order_relaxed);
                            attached = true;
                            break;
                        }
                        off += c_slots;
                    }
                    if (attached) break;
                }
                if (!attached) {
                    retired_pinned_.push_back({ptr, bytes, dp});
                    retired_n_.store(retired_pinned_.size(), std::memory_order_release);
                }
            }
        }
    }
    size_t slots_max() const { return nmax_; }
    size_t slots_now() const {   // (allocated)
        std::lock_guard<std::mutex> lk(mu_);
        return nalloc_;
    }
    size_t held() const {   // (slots holding an expert, or reading one)
        std::lock_guard<std::mutex> lk(mu_);
        size_t f = 0;
        for (const SClass& sc : classes_) f += sc.free.size();
        return nalloc_ - f;
    }
    const Counts& counts() const { return counts_; }
    bool covers(int layer) const { return layer >= 0 && layer < (int) geo_.size() && geo_[(size_t) layer].n_exp > 0; }
    /// where expert e's matrix r lies in its slot: the region's start + its file offset's lead rounded down to kMatAlign
    uint64_t lead(int layer, int e, int r) const {
        const Geo& g = geo_[(size_t) layer];
        return ((g.off[r] + (uint64_t) e * g.stride[r]) % kAlign) & ~(kMatAlign - 1);
    }

    /// The window's experts es[0..n) of `layer` (distinct): the ones held pinned, the others' reads started as demand
    /// reads (a guess under way for one becomes a demand read).  next() hands them out as they can be computed;
    /// release() ends the hold.
    void begin(int layer, const int* es, int n, Hold& h) {
        h.layer = layer;
        h.e.assign(es, es + n);
        h.slot.assign((size_t) n, -1);
        h.st.assign((size_t) n, kNone);
        h.given.assign((size_t) n, 0);
        if (!covers(layer)) return;
        std::vector<Job> batch;
        size_t wake_n = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (int i = 0; i < n; ++i) {
                const int e = es[i];
                if (e < 0 || e >= geo_[(size_t) layer].n_exp) continue;
                ask(layer, e);
                int s = where_[(size_t) layer][(size_t) e];
                if (s >= 0) {
                    settle(s);   // (a failed read lets its slot go)
                    s = where_[(size_t) layer][(size_t) e];
                }
                if (s >= 0) {
                    Slot& sp = slots_[(size_t) s];
                    if (sp.guess) {
                        counts_.guess_used.fetch_add(1, std::memory_order_relaxed);
                        sp.guess = false;
                        --classes_[(size_t) sp.cls].n_guess;
                        if (sp.state == kLoading) wake_n += promote(s, false);
                    } else if (sp.warm) {
                        sp.warm = false;
                        if (sp.state == kLoading) wake_n += promote(s, true);
                        else if (sp.state == kReady) counts_.hits.fetch_add(1, std::memory_order_relaxed);
                    } else if (sp.state == kReady) {
                        counts_.hits.fetch_add(1, std::memory_order_relaxed);
                    }
                    ++sp.pin;
                    move_to_main_back(s);
                    h.slot[(size_t) i] = s;
                    h.st[(size_t) i] = sp.state == kReady ? kHit : kMiss;
                    continue;
                }
                counts_.misses.fetch_add(1, std::memory_order_relaxed);
                const int ci = cls_of_[(size_t) layer];
                const bool prob_on = ci >= 0 && classes_[(size_t) ci].prob_cap > 0;
                const bool in_ghost = prob_on && is_ghost(layer, e);
                const bool admit_prob = prob_on && !in_ghost && heat_[(size_t) layer][(size_t) e] < 2.0f;
                s = take_slot(ci, true, layer, admit_prob);
                if (s < 0) {
                    counts_.no_slot.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                if (in_ghost) ghost_[(size_t) layer][(size_t) e] = 0u;
                fill(s, layer, e, false, 1, false, &batch, admit_prob);
                h.slot[(size_t) i] = s;
                h.st[(size_t) i] = kMiss;
            }
            if (!batch.empty()) {
                std::lock_guard<std::mutex> qk(q_mu_);
                for (const Job& j : batch) demand_q_.push_back(j);
                wake_n += batch.size();
            }
        }
        wake_readers(wake_n);
    }
    /// The hold's experts not handed out yet that can be computed now, into `out`: the held ones and the ones without
    /// a slot at once, a miss once its read has landed (failed: kNone, read it in place).  wait: until there is at least
    /// one.  False: none left.
    bool next(Hold& h, std::vector<int>& out, bool wait) {
        out.clear();
        std::chrono::steady_clock::time_point t0{};
        bool waited = false;
        for (;;) {
            // (before the look: a read landing after it increments done_ and wakes the wait)
            const uint64_t seen = done_.load(std::memory_order_acquire);
            bool pending = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (size_t i = 0; i < h.st.size(); ++i) {
                    if (h.given[i]) continue;
                    if (h.st[i] == kMiss) {
                        const int s = h.slot[i];
                        Slot& sp = slots_[(size_t) s];
                        if (sp.left.load(std::memory_order_acquire) > 0) {
                            pending = true;
                            continue;
                        }
                        settle(s);
                        if (sp.state == kReady && sp.layer == h.layer && sp.e == h.e[i]) {
                            h.st[i] = kHit;
                        } else {   // (failed: its slot went)
                            h.st[i] = kNone;
                            h.slot[i] = -1;
                        }
                    }
                    h.given[i] = 1;
                    out.push_back((int) i);
                }
            }
            if (!out.empty() || !pending || !wait) break;
            if (!waited) {
                waited = true;
                t0 = std::chrono::steady_clock::now();
            }
            // Short bounded spin avoids ~0.3-0.5 ms Windows CV wakeup latency on fast NVMe miss completions.
            bool changed = false;
            if (cfg_.wait_spin_us > 0) {
                const auto spin_t0 = std::chrono::steady_clock::now();
                const auto spin_lim = std::chrono::microseconds(cfg_.wait_spin_us);
                for (int sp = 0; sp < (1 << 20); ++sp) {
                    if (done_.load(std::memory_order_acquire) != seen) {
                        changed = true;
                        break;
                    }
                    cpu_pause();
                    if ((sp & 0xff) == 0xff && std::chrono::steady_clock::now() - spin_t0 >= spin_lim) break;
                }
            }
            if (changed) continue;
            wait_done(seen, 2);
        }
        if (waited)
            counts_.wait_ns.fetch_add(
                (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(),
                std::memory_order_relaxed);
        return !out.empty();
    }
    /// expert i's matrix r in its slot (kHit), else null (read it in place)
    const uint8_t* mat(const Hold& h, int i, int r) const {
        if (h.st[(size_t) i] != kHit) return nullptr;
        const Slot& sp = slots_[(size_t) h.slot[(size_t) i]];
        return sp.base + classes_[(size_t) sp.cls].tr[r] + lead(h.layer, h.e[(size_t) i], r);
    }
    void release(Hold& h) {
        if (!covers(h.layer)) return;
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < h.slot.size(); ++i) {
            const int s = h.slot[i];
            if (s < 0) continue;
            Slot& sp = slots_[(size_t) s];
            if (sp.layer == h.layer && sp.e == h.e[i] && sp.pin > 0) --sp.pin;
            h.slot[i] = -1;
        }
    }

    /// The lookahead's guess: (layer, e) read behind every demand read, unpinned, unless it is here or on its way.
    bool guess(int layer, int e, GuessEvict mode = kGuessEvictAny) {
        if (!covers(layer) || e < 0 || e >= geo_[(size_t) layer].n_exp) return false;
        size_t wake_n = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (where_[(size_t) layer][(size_t) e] >= 0) return false;
            if (cfg_.guess_max_queued > 0) {
                std::lock_guard<std::mutex> qk(q_mu_);
                if (guess_q_.size() / 3 >= cfg_.guess_max_queued) return false;
            }
            const int k = cls_of_[(size_t) layer];
            int s = -1;
            if (mode == kGuessEvictAny) {
                s = take_slot(k, true);
            } else if (mode == kGuessNoEvict) {
                s = take_slot(k, false);
            } else {   // kGuessEvictCold
                s = take_slot(k, false);
                if (s < 0 && k >= 0 && (size_t) k < classes_.size()) {
                    SClass& sc = classes_[(size_t) k];
                    int v = victim_cold(k, layer);
                    if (v < 0 && sc.free.empty() && cfg_.guess_reserve > 0 && sc.n_guess < cfg_.guess_reserve)
                        v = victim(k, layer);
                    if (v >= 0) {
                        record_evict(v);
                        drop(v);
                    }
                    if (!sc.free.empty()) {
                        s = sc.free.back();
                        sc.free.pop_back();
                    }
                }
            }
            if (s < 0) return false;
            std::vector<Job> batch;
            batch.reserve(3);
            fill(s, layer, e, true, 0, mode != kGuessEvictAny, &batch);
            {
                std::lock_guard<std::mutex> qk(q_mu_);
                for (const Job& j : batch) guess_q_.push_back(j);
            }
            wake_n = batch.size();
            counts_.guesses.fetch_add(1, std::memory_order_relaxed);
        }
        wake_readers(wake_n);
        return true;
    }
    /// The guesses for layers up to `layer` (the token is past them) still all queued: dropped unread, their slots
    /// free; one being read already finishes.  Returns how many.
    size_t cancel_stale(int layer) {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<std::pair<int, int>> n;   // (slot, its jobs queued)
        {
            std::lock_guard<std::mutex> qk(q_mu_);
            if (guess_q_.empty()) return 0;
            for (const Job& j : guess_q_) {
                if (j.layer > layer) continue;
                auto it = std::find_if(n.begin(), n.end(), [&](const std::pair<int, int>& x) { return x.first == j.slot; });
                if (it == n.end()) n.push_back({j.slot, 1});
                else ++it->second;
            }
            n.erase(std::remove_if(n.begin(), n.end(),
                                   [&](const std::pair<int, int>& x) {
                                       const Slot& sp = slots_[(size_t) x.first];
                                       return x.second < 3 || !sp.guess || sp.pin > 0;
                                   }),
                    n.end());
            if (n.empty()) return 0;
            guess_q_.erase(std::remove_if(guess_q_.begin(), guess_q_.end(),
                                          [&](const Job& j) {
                                              return std::find_if(n.begin(), n.end(), [&](const std::pair<int, int>& x) {
                                                         return x.first == j.slot;
                                                     }) != n.end();
                                          }),
                           guess_q_.end());
        }
        for (const auto& x : n) {
            slots_[(size_t) x.first].left.store(0, std::memory_order_release);
            drop(x.first);
        }
        counts_.cancelled.fetch_add((int64_t) n.size(), std::memory_order_relaxed);
        return n.size();
    }
    /// Enqueue background low-priority reads (drained strictly after demand_q_ and guess_q_, and untouched by
    /// cancel_stale()) for absent experts in `list` (hottest first), capped at `max_bytes` total (0: unlimited) and
    /// `max_class_frac` of each class's `nmax` (0: unlimited).  Reuses existing slots via take_slot (0 extra RAM).
    size_t warm_async(const std::vector<std::pair<int, int>>& list, size_t max_bytes = 0, float max_class_frac = 0.0f) {
        if (list.empty()) return 0;
        const float mcf =
            (max_class_frac > 0.0f && max_class_frac == max_class_frac) ? std::min(1.0f, max_class_frac) : 0.0f;
        std::vector<Job> batch;
        std::vector<size_t> cls_cnt(classes_.size(), 0);
        size_t queued = 0, used_bytes = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& x : list) {
                const int layer = x.first, e = x.second;
                if (!covers(layer) || e < 0 || e >= geo_[(size_t) layer].n_exp) continue;
                int ws = where_[(size_t) layer][(size_t) e];
                if (ws >= 0) {
                    settle(ws);
                    ws = where_[(size_t) layer][(size_t) e];
                }
                if (ws >= 0) continue;
                const int ci = cls_of_[(size_t) layer];
                if (ci < 0 || (size_t) ci >= classes_.size()) continue;
                if (mcf > 0.0f) {
                    const size_t clim =
                        std::max<size_t>(1, (size_t) ((double) classes_[(size_t) ci].nmax * (double) mcf + 1e-6));
                    if (cls_cnt[(size_t) ci] >= clim) continue;
                }
                const Geo& g = geo_[(size_t) layer];
                const size_t eb = (size_t) (g.bytes[0] + g.bytes[1] + g.bytes[2]);
                if (max_bytes > 0 && used_bytes + eb > max_bytes) continue;
                const int s = take_slot(ci, true, layer, false);
                if (s < 0) continue;
                fill(s, layer, e, false, 0, false, &batch);
                ghost_[(size_t) layer][(size_t) e] = 0u;
                slots_[(size_t) s].warm = true;
                used_bytes += eb;
                ++cls_cnt[(size_t) ci];
                ++queued;
            }
            if (!batch.empty()) {
                std::lock_guard<std::mutex> qk(q_mu_);
                for (const Job& j : batch) warm_q_.push_back(j);
            }
        }
        if (queued > 0) {
            counts_.warmed.fetch_add((int64_t) queued, std::memory_order_relaxed);
            wake_readers(batch.size());
        }
        return queued;
    }
    /// Drop all warm_async experts still fully queued in warm_q_ (any whose read already started finishes).
    size_t cancel_warm() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<std::pair<int, int>> n;
        {
            std::lock_guard<std::mutex> qk(q_mu_);
            if (warm_q_.empty()) return 0;
            for (const Job& j : warm_q_) {
                auto it = std::find_if(n.begin(), n.end(), [&](const std::pair<int, int>& x) { return x.first == j.slot; });
                if (it == n.end()) n.push_back({j.slot, 1});
                else ++it->second;
            }
            n.erase(std::remove_if(n.begin(), n.end(),
                                   [&](const std::pair<int, int>& x) {
                                       const Slot& sp = slots_[(size_t) x.first];
                                       return x.second < 3 || !sp.warm || sp.pin > 0;
                                   }),
                    n.end());
            if (n.empty()) return 0;
            warm_q_.erase(std::remove_if(warm_q_.begin(), warm_q_.end(),
                                         [&](const Job& j) {
                                             return std::find_if(n.begin(), n.end(), [&](const std::pair<int, int>& x) {
                                                        return x.first == j.slot;
                                                    }) != n.end();
                                         }),
                          warm_q_.end());
        }
        for (const auto& x : n) {
            slots_[(size_t) x.first].left.store(0, std::memory_order_release);
            drop(x.first);
        }
        counts_.warm_cancelled.fetch_add((int64_t) n.size(), std::memory_order_relaxed);
        return n.size();
    }

    /// Reads the experts of `list` (layer, expert; hottest first) into free slots - none given up for them - and
    /// returns once they are in: the first ones that fit, `leave` slots left over.  Each later one is put before the
    /// earlier ones in the policy's order, so the coldest is the first to give way.  Returns how many were read.
    size_t preload(const std::vector<std::pair<int, int>>& list, size_t leave) {
        std::vector<int> mine;
        std::vector<Job> batch;
        auto push_batch_locked = [&]() -> size_t {
            if (batch.empty()) return 0;
            const size_t nq = batch.size();
            std::lock_guard<std::mutex> qk(q_mu_);
            for (const Job& j : batch) demand_q_.push_back(j);
            batch.clear();
            return nq;
        };
        size_t tail_wake = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t room = nmax_ > leave ? nmax_ - leave : 0;
            for (size_t k = 0; k < list.size() && mine.size() < room; ++k) {
                const int layer = list[k].first, e = list[k].second;
                if (!covers(layer) || e < 0 || e >= geo_[(size_t) layer].n_exp) continue;
                if (where_[(size_t) layer][(size_t) e] >= 0) continue;
                // Flush pending jobs before grow() so NVMe reads overlap with cudaHostRegister of the next chunk.
                const int ci = cls_of_[(size_t) layer];
                if (!batch.empty() && ci >= 0 && (size_t) ci < classes_.size() && classes_[(size_t) ci].free.empty())
                    wake_readers(push_batch_locked());
                const int s = take_slot(ci, false);
                if (s < 0) continue;
                fill(s, layer, e, false, 0, true, &batch);
                mine.push_back(s);
            }
            tail_wake = push_batch_locked();
        }
        wake_readers(tail_wake);
        for (;;) {
            const uint64_t seen = done_.load(std::memory_order_acquire);
            bool busy = false;
            for (int s : mine) busy = busy || slots_[(size_t) s].left.load(std::memory_order_acquire) > 0;
            if (!busy) break;
            wait_done(seen, 5);
        }
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (int s : mine) {
            settle(s);
            n += slots_[(size_t) s].state == kReady ? 1 : 0;
        }
        return n;
    }

    /// An expert whose bytes are in memory already (src[r]: its matrix r) copied into a slot - one given up for it if
    /// need be - and held from now on.  False: it is here already, or no slot could be had.
    bool put(int layer, int e, const uint8_t* const src[3], bool protect = false) {
        if (!covers(layer) || e < 0 || e >= geo_[(size_t) layer].n_exp) return false;
        int s;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (where_[(size_t) layer][(size_t) e] >= 0) return false;
            s = take_slot(cls_of_[(size_t) layer], true, layer, false);
            if (s < 0) return false;
            Slot& sp = slots_[(size_t) s];   // (loading, pinned: nothing takes it while the copy runs)
            SClass& sc = classes_[(size_t) sp.cls];
            sp.layer = layer;
            sp.e = e;
            sp.pin = 1;
            sp.guess = false;
            sp.prob = false;
            sp.warm = false;
            sp.keep = protect && (sc.n_keep + 1 < sc.nalloc);
            if (sp.keep) ++sc.n_keep;
            sp.state = kLoading;
            sp.bad.store(false, std::memory_order_relaxed);
            sp.left.store(1, std::memory_order_relaxed);
            where_[(size_t) layer][(size_t) e] = s;
            link_back(s);
        }
        const Geo& g = geo_[(size_t) layer];
        const Slot& sp_put = slots_[(size_t) s];
        const SClass& sc_put = classes_[(size_t) sp_put.cls];
        for (int r = 0; r < 3; ++r) std::memcpy(sp_put.base + sc_put.tr[r] + lead(layer, e, r), src[r], (size_t) g.bytes[r]);
        {
            std::lock_guard<std::mutex> lk(mu_);
            Slot& sp = slots_[(size_t) s];
            sp.left.store(0, std::memory_order_release);
            --sp.pin;
            settle(s);
        }
        counts_.put.fetch_add(1, std::memory_order_relaxed);
        landed();   // (a window waiting for it as a miss)
        return true;
    }

    /// (layer, e) here and read: its slot pinned, else -1.  mat_of() reads it until unpin().  When `touch_policy` is
    /// false (e.g. speculative prefetch or chunked prefill), policy state (heat/LRU/guess/prob/counters) is untouched.
    /// When `pinned_only` is true, unpinned slots return -1 without mutating policy state or pinning.
    int acquire(int layer, int e, bool touch_policy = true, bool pinned_only = false) {
        if (!covers(layer) || e < 0 || e >= geo_[(size_t) layer].n_exp) return -1;
        std::lock_guard<std::mutex> lk(mu_);
        const int s = where_[(size_t) layer][(size_t) e];
        if (s < 0) return -1;
        settle(s);
        Slot& sp = slots_[(size_t) s];
        if (sp.state != kReady || sp.layer != layer || sp.e != e) return -1;
        if (pinned_only && sp.dev_base == nullptr) return -1;
        if (touch_policy) {
            ask(layer, e);
            if (sp.guess) {
                counts_.guess_used.fetch_add(1, std::memory_order_relaxed);
                sp.guess = false;
                --classes_[(size_t) sp.cls].n_guess;
            } else {
                if (sp.warm) sp.warm = false;
                counts_.hits.fetch_add(1, std::memory_order_relaxed);
            }
            move_to_main_back(s);
        }
        ++sp.pin;
        return s;
    }
    /// Record a real use of (layer, e) without pinning (e.g. when an acquire(touch=false) slot is actually consumed).
    void touch(int layer, int e) {
        if (!covers(layer) || e < 0 || e >= geo_[(size_t) layer].n_exp) return;
        std::lock_guard<std::mutex> lk(mu_);
        ask(layer, e);
        const int s = where_[(size_t) layer][(size_t) e];
        if (s < 0) return;
        settle(s);
        Slot& sp = slots_[(size_t) s];
        if (sp.state != kReady || sp.layer != layer || sp.e != e) return;
        if (sp.guess) {
            counts_.guess_used.fetch_add(1, std::memory_order_relaxed);
            sp.guess = false;
            --classes_[(size_t) sp.cls].n_guess;
        } else {
            if (sp.warm) sp.warm = false;
            counts_.hits.fetch_add(1, std::memory_order_relaxed);
        }
        move_to_main_back(s);
    }
    /// Add finite positive `delta` to (layer, e)'s LFU heat without incrementing `asks_` (no layer decay) or pinning.
    void note_heat(int layer, int e, float delta) {
        if (!covers(layer) || e < 0 || e >= geo_[(size_t) layer].n_exp) return;
        if (!(delta > 0.0f && delta < 1e9f)) return;
        std::lock_guard<std::mutex> lk(mu_);
        heat_[(size_t) layer][(size_t) e] += delta;
    }
    /// Mark or unmark a ready slot as eviction-protected (`keep`).  Returns false if (layer, e) is absent/not ready or
    /// if enabling protection would leave zero evictable slots in its class (`n_keep + 1 >= nalloc`).  `shrink()` still
    /// reclaims protected chunks under low-RAM pressure.
    bool set_protect(int layer, int e, bool on) {
        if (!covers(layer) || e < 0 || e >= geo_[(size_t) layer].n_exp) return false;
        std::lock_guard<std::mutex> lk(mu_);
        const int s = where_[(size_t) layer][(size_t) e];
        if (s < 0) return false;
        settle(s);
        Slot& sp = slots_[(size_t) s];
        if (sp.state != kReady || sp.layer != layer || sp.e != e) return false;
        SClass& sc = classes_[(size_t) sp.cls];
        if (on) {
            if (!sp.keep) {
                if (sc.n_keep + 1 >= sc.nalloc) return false;
                sp.keep = true;
                ++sc.n_keep;
                move_to_main_back(s);
            }
        } else if (sp.keep) {
            sp.keep = false;
            if (sc.n_keep > 0) --sc.n_keep;
        }
        return true;
    }
    /// current LFU heat for (layer, e) (0 if uncovered)
    float heat(int layer, int e) const {
        if (!covers(layer) || e < 0 || e >= geo_[(size_t) layer].n_exp) return 0.0f;
        std::lock_guard<std::mutex> lk(mu_);
        return heat_[(size_t) layer][(size_t) e];
    }
    const uint8_t* mat_of(int s, int r) const {
        const Slot& sp = slots_[(size_t) s];
        return sp.base + classes_[(size_t) sp.cls].tr[r] + lead(sp.layer, sp.e, r);
    }
    uint64_t dev_mat_of(int s, int r) const {
        const Slot& sp = slots_[(size_t) s];
        if (sp.dev_base == nullptr) return 0ull;
        return (uint64_t) (sp.dev_base + classes_[(size_t) sp.cls].tr[r] + lead(sp.layer, sp.e, r));
    }
    bool is_pinned_slot(int s) const {
        return s >= 0 && slots_[(size_t) s].dev_base != nullptr;
    }
    void unpin(int s) {
        std::lock_guard<std::mutex> lk(mu_);
        if (slots_[(size_t) s].pin > 0) --slots_[(size_t) s].pin;
    }
    /// Snapshot which experts of `layer` are ready in the store (one lock for the whole layer):
    /// 0 = absent, 1 = ready (unpinned), 2 = ready (GPU-pinned).
    void has_layer(int layer, std::vector<uint8_t>& out) const {
        if (!covers(layer)) {
            out.clear();
            return;
        }
        const int ne = geo_[(size_t) layer].n_exp;
        out.assign((size_t) ne, 0);
        std::lock_guard<std::mutex> lk(mu_);
        const auto& w = where_[(size_t) layer];
        for (int e = 0; e < ne; ++e) {
            const int s = w[(size_t) e];
            if (s < 0) continue;
            const Slot& sp = slots_[(size_t) s];
            if (sp.state == kReady ||
                (sp.state == kLoading && sp.left.load(std::memory_order_acquire) == 0 && !sp.bad.load(std::memory_order_acquire)))
                out[(size_t) e] = sp.dev_base != nullptr ? 2 : 1;
        }
    }
    /// (layer, e) here and read now (no pin: the answer may change at once - for estimates)
    bool has(int layer, int e) const {
        if (!covers(layer) || e < 0 || e >= geo_[(size_t) layer].n_exp) return false;
        std::lock_guard<std::mutex> lk(mu_);
        const int s = where_[(size_t) layer][(size_t) e];
        if (s < 0) return false;
        const Slot& sp = slots_[(size_t) s];
        return sp.state == kReady ||
               (sp.state == kLoading && sp.left.load(std::memory_order_acquire) == 0 && !sp.bad.load(std::memory_order_acquire));
    }
    /// (layer, e) here, ready, and in a GPU-pinned chunk (zero-copy PCIe streamable)
    bool has_pinned(int layer, int e) const {
        if (!covers(layer) || e < 0 || e >= geo_[(size_t) layer].n_exp) return false;
        std::lock_guard<std::mutex> lk(mu_);
        const int s = where_[(size_t) layer][(size_t) e];
        if (s < 0) return false;
        const Slot& sp = slots_[(size_t) s];
        return sp.dev_base != nullptr &&
               (sp.state == kReady ||
                (sp.state == kLoading && sp.left.load(std::memory_order_acquire) == 0 && !sp.bad.load(std::memory_order_acquire)));
    }

    /// The free RAM looked at: below `floor` chunks are given back from the end (stopping at one with a slot in use -
    /// pinned or reading) until it is back above it; a new chunk is allowed again once grow_room beside it is free.
    /// Returns the chunks given back.
    size_t watch() {
        const uint64_t av = cfg_.ram_avail ? cfg_.ram_avail() : ~uint64_t{0};
        std::vector<Chunk> free_unpinned, free_pinned;
        size_t gave = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const SClass& sc : classes_) {
                for (int s = sc.main_head; s >= 0;) {   // (the reads that landed: a failed one's slot back)
                    const int nx = slots_[(size_t) s].next;
                    settle(s);
                    s = nx;
                }
                for (int s = sc.prob_head; s >= 0;) {
                    const int nx = slots_[(size_t) s].next;
                    settle(s);
                    s = nx;
                }
            }
            if (av == ~uint64_t{0}) return 0;
            const size_t cb = std::max<size_t>(1, max_chunk_bytes_);
            if (av < cfg_.floor) {
                size_t pending_free = 0;
                for (const Chunk& ch : retired_pinned_) pending_free += ch.bytes;
                const size_t want = (size_t) (cfg_.floor - av);
                if (want > pending_free) gave = shrink(want - pending_free, free_unpinned, free_pinned);
                grow_ok_ = false;
            } else {
                grow_ok_ = av >= (uint64_t) cfg_.grow_room + cb;
            }
        }
        for (const Chunk& ch : free_pinned) {
            if (ch.dev_ptr != nullptr && cfg_.unmap_chunk) cfg_.unmap_chunk(ch.ptr);
            os::anon_free(ch.ptr, ch.bytes);
        }
        for (const Chunk& ch : free_unpinned) os::anon_free(ch.ptr, ch.bytes);
        return gave;
    }

    /// watch() every `ms` on a thread of its own until the store ends (so the free RAM is never read on the CPU lane's
    /// way)
    void watch_every(int ms) {
        if (ms <= 0 || w_th_.joinable()) return;
        w_th_ = std::thread([this, ms] {
            std::unique_lock<std::mutex> lk(w_mu_);
            while (!w_cv_.wait_for(lk, std::chrono::milliseconds(ms), [&] { return w_quit_; })) {
                lk.unlock();
                watch();
                lk.lock();
            }
        });
    }

private:
    static constexpr uint8_t kFree = 0, kLoading = 1, kReady = 2;
    struct Chunk {
        uint8_t* ptr = nullptr;
        size_t bytes = 0;
        uint8_t* dev_ptr = nullptr;
    };
    struct SClass {
        size_t tr[3] = {0, 0, 0};
        size_t room[3] = {0, 0, 0};
        size_t slot_bytes = 0;
        size_t chunk_slots = 32;
        size_t first = 0, nmax = 0, nalloc = 0;
        size_t total_exps = 0, non_res_exps = 0;
        size_t pin_cap = 0, pinned_bytes = 0, n_guess = 0, n_prob = 0, prob_cap = 0, reserve = 0, n_keep = 0;
        uint32_t ghost_seq = 0;
        float pin_prio = 0.0f;
        bool has_pin_prio = false;
        std::vector<Chunk> chunks;
        std::vector<int> free;
        int main_head = -1, main_tail = -1;
        int prob_head = -1, prob_tail = -1;
    };
    struct Slot {
        uint8_t* base = nullptr;            // (page-aligned; null: its chunk is not allocated)
        uint8_t* dev_base = nullptr;        // (GPU-mapped device address when chunk is pinned, else null)
        int cls = -1;
        int layer = -1, e = -1, pin = 0;
        uint8_t state = kFree;              // (mu_)
        bool guess = false;                 // read on a guess, not asked for since
        bool prob = false;                  // S3-FIFO probation (1-hit scan filter; promoted on 2nd real ask)
        bool warm = false;                  // queued by warm_async (not yet asked for; lives in warm_q_)
        int prev = -1, next = -1;           // the policy's order (oldest first): every slot not free
        std::atomic<int> left{0};           // its matrices' reads still to land
        std::atomic<bool> bad{false};       // a read failed
        bool keep = false;                  // eviction-protected (e.g. lent VRAM mirror); shrink() may still reclaim
    };
    static_assert(sizeof(Slot) <= 64, "Slot should fit in one 64-byte cache line");

public:
    static constexpr size_t slot_struct_bytes() { return sizeof(Slot); }

private:
    struct Job {
        int slot = -1, layer = -1, e = -1, r = 0, file = -1;
        uint64_t off = 0, len = 0;
        uint8_t* dst = nullptr;
        bool guess = false;
    };

    static void cpu_pause() {
#if defined(_MSC_VER)
        _mm_pause();
#elif defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#elif defined(__powerpc64__) || defined(__ppc64__) || defined(__PPC64__)
        __asm__ __volatile__("or 27,27,27" ::: "memory");
#endif
    }
    bool can_pin_chunk(const SClass& sc, size_t bytes) const {
        if (!pin_ok_ || !cfg_.map_chunk) return false;
        if (cfg_.pin_budget != 0 && pinned_bytes_.load(std::memory_order_relaxed) + bytes > cfg_.pin_budget) return false;
        if (pin_prio_on_ && sc.pinned_bytes + bytes > sc.pin_cap) return false;
        return true;
    }
    void wake_readers(size_t n) {
        if (n == 0) return;
        if (n >= th_.size()) q_cv_.notify_all();
        else for (size_t i = 0; i < n; ++i) q_cv_.notify_one();
    }
    void wait_done(uint64_t seen, int ms) {
        done_waiters_.fetch_add(1, std::memory_order_seq_cst);
        {
            std::unique_lock<std::mutex> lk(done_mu_);
            done_cv_.wait_for(lk, std::chrono::milliseconds(ms),
                              [&] { return done_.load(std::memory_order_seq_cst) != seen; });
        }
        done_waiters_.fetch_sub(1, std::memory_order_release);
    }
    void link_back(int s) {
        Slot& sp = slots_[(size_t) s];
        SClass& sc = classes_[(size_t) sp.cls];
        int& hd = sp.prob ? sc.prob_head : sc.main_head;
        int& tl = sp.prob ? sc.prob_tail : sc.main_tail;
        sp.prev = tl;
        sp.next = -1;
        if (tl >= 0) slots_[(size_t) tl].next = s;
        else hd = s;
        tl = s;
    }
    void link_front(int s) {
        Slot& sp = slots_[(size_t) s];
        SClass& sc = classes_[(size_t) sp.cls];
        int& hd = sp.prob ? sc.prob_head : sc.main_head;
        int& tl = sp.prob ? sc.prob_tail : sc.main_tail;
        sp.next = hd;
        sp.prev = -1;
        if (hd >= 0) slots_[(size_t) hd].prev = s;
        else tl = s;
        hd = s;
    }
    void unlink(int s) {
        Slot& sp = slots_[(size_t) s];
        SClass& sc = classes_[(size_t) sp.cls];
        int& hd = sp.prob ? sc.prob_head : sc.main_head;
        int& tl = sp.prob ? sc.prob_tail : sc.main_tail;
        if (sp.prev >= 0) slots_[(size_t) sp.prev].next = sp.next;
        else if (hd == s) hd = sp.next;
        if (sp.next >= 0) slots_[(size_t) sp.next].prev = sp.prev;
        else if (tl == s) tl = sp.prev;
        sp.prev = sp.next = -1;
    }
    void ask(int layer, int e) {   // (lfu's heat)
        heat_[(size_t) layer][(size_t) e] += 1.0f;
        if (cfg_.policy == kLfu && cfg_.decay_every > 0 && ++asks_[(size_t) layer] % (uint64_t) cfg_.decay_every == 0)
            for (float& x : heat_[(size_t) layer]) x *= cfg_.decay;
    }
    // Caller must unlink `s` before clearing `sp.prob` so list membership (main vs prob) stays synchronized.
    void promote_prob_unlinked(int s) {
        Slot& sp = slots_[(size_t) s];
        if (sp.prob) {
            sp.prob = false;
            --classes_[(size_t) sp.cls].n_prob;
        }
    }
    void move_to_main_back(int s) {
        unlink(s);
        promote_prob_unlinked(s);
        link_back(s);
    }
    bool is_ghost(int layer, int e) const {
        const uint32_t g = ghost_[(size_t) layer][(size_t) e];
        if (g == 0u) return false;
        const SClass& sc = classes_[(size_t) cls_of_[(size_t) layer]];
        const uint32_t win = (uint32_t) std::min<size_t>(std::max<size_t>(1, sc.nmax), 0x7fffffffu);
        return (sc.ghost_seq - g) < win;
    }
    void record_evict(int v) {
        Slot& sp = slots_[(size_t) v];
        if (sp.guess) counts_.guess_wasted.fetch_add(1, std::memory_order_relaxed);
        if (sp.prob && sp.layer >= 0 && sp.e >= 0) {
            SClass& sc = classes_[(size_t) sp.cls];
            if (++sc.ghost_seq == 0u) {
                for (size_t l = 0; l < ghost_.size(); ++l)
                    if (cls_of_[l] == sp.cls) std::fill(ghost_[l].begin(), ghost_[l].end(), 0u);
                sc.ghost_seq = 1u;
            }
            ghost_[(size_t) sp.layer][(size_t) sp.e] = sc.ghost_seq;
        }
        counts_.evicted.fetch_add(1, std::memory_order_relaxed);
    }
    // the slot empty again (its expert forgotten, its place in the order gone)
    void drop(int s) {
        Slot& sp = slots_[(size_t) s];
        if (sp.layer >= 0 && sp.e >= 0 && where_[(size_t) sp.layer][(size_t) sp.e] == s)
            where_[(size_t) sp.layer][(size_t) sp.e] = -1;
        unlink(s);
        sp.layer = sp.e = -1;
        sp.pin = 0;
        if (sp.guess) {
            --classes_[(size_t) sp.cls].n_guess;
            sp.guess = false;
        }
        promote_prob_unlinked(s);
        if (sp.keep) {
            if (classes_[(size_t) sp.cls].n_keep > 0) --classes_[(size_t) sp.cls].n_keep;
            sp.keep = false;
        }
        sp.warm = false;
        sp.state = kFree;
        classes_[(size_t) sp.cls].free.push_back(s);
    }
    // a slot whose reads have all landed: read (whole) or empty again (a read failed)
    void settle(int s) {
        Slot& sp = slots_[(size_t) s];
        if (sp.state != kLoading || sp.left.load(std::memory_order_acquire) > 0) return;
        if (!sp.bad.load(std::memory_order_acquire)) {
            sp.state = kReady;
            return;
        }
        counts_.failed.fetch_add(1, std::memory_order_relaxed);
        drop(s);
    }
    // a guess's or warm_async's queued reads now demand reads (mu_ held); returns how many jobs moved
    size_t promote(int s, bool from_warm = false) {
        size_t moved = 0;
        std::lock_guard<std::mutex> qk(q_mu_);
        std::deque<Job>& src = from_warm ? warm_q_ : guess_q_;
        for (auto it = src.begin(); it != src.end();) {
            if (it->slot == s) {
                Job j = *it;
                j.guess = false;
                demand_q_.push_back(j);
                it = src.erase(it);
                ++moved;
            } else {
                ++it;
            }
        }
        return moved;
    }
    // slot s takes (layer, e): its three reads appended to `batch` (or queued directly when null) (mu_ held).
    // front: first in the policy's order (preload / safe guesses)
    void fill(int s, int layer, int e, bool guess, int pin, bool front, std::vector<Job>* batch = nullptr,
              bool prob = false) {
        Slot& sp = slots_[(size_t) s];
        SClass& sc = classes_[(size_t) sp.cls];
        sp.layer = layer;
        sp.e = e;
        sp.pin = pin;
        sp.guess = guess;
        sp.prob = prob;
        sp.warm = false;
        sp.keep = false;
        if (guess) ++sc.n_guess;
        if (prob) ++sc.n_prob;
        sp.state = kLoading;
        sp.bad.store(false, std::memory_order_relaxed);
        sp.left.store(3, std::memory_order_release);
        where_[(size_t) layer][(size_t) e] = s;
        if (front) link_front(s);
        else link_back(s);
        const Geo& g = geo_[(size_t) layer];
        auto make_job = [&](int r) {
            Job j;
            j.slot = s;
            j.layer = layer;
            j.e = e;
            j.r = r;
            j.file = g.file[r];
            j.off = g.off[r] + (uint64_t) e * g.stride[r];
            j.len = g.bytes[r];
            j.dst = sp.base + sc.tr[r];
            j.guess = guess;
            return j;
        };
        if (batch != nullptr) {
            for (int r = 0; r < 3; ++r) batch->push_back(make_job(r));
        } else {
            {
                std::lock_guard<std::mutex> qk(q_mu_);
                std::deque<Job>& q = guess ? guess_q_ : demand_q_;
                for (int r = 0; r < 3; ++r) q.push_back(make_job(r));
            }
            wake_readers(3);
        }
        counts_.bytes.fetch_add((int64_t) (g.bytes[0] + g.bytes[1] + g.bytes[2]), std::memory_order_relaxed);
    }
    // a chunk more for class k, while the budget and the free RAM allow (mu_ held)
    bool grow(int k) {
        if (k < 0 || (size_t) k >= classes_.size()) return false;
        SClass& sc = classes_[(size_t) k];
        if (!grow_ok_ || sc.nalloc >= sc.nmax) return false;
        const size_t n = std::min(sc.chunk_slots, sc.nmax - sc.nalloc), bytes = n * sc.slot_bytes;
        const uint64_t av = cfg_.ram_avail ? cfg_.ram_avail() : ~uint64_t{0};
        if (av != ~uint64_t{0} && av < (uint64_t) bytes + cfg_.grow_room) {
            grow_ok_ = false;   // (until watch() sees the room)
            return false;
        }
        uint8_t* p = (uint8_t*) os::anon_alloc(bytes, -1, 1);
        if (p == nullptr) {
            grow_ok_ = false;
            return false;
        }
        uint8_t* dp = nullptr;
        if (can_pin_chunk(sc, bytes)) {
            if (!runtime_mode_) {
                dp = cfg_.map_chunk(p, bytes);
                if (dp != nullptr) {
                    sc.pinned_bytes += bytes;
                    pinned_bytes_.fetch_add(bytes, std::memory_order_relaxed);
                } else {
                    pin_ok_ = false;
                }
            } else {
                pending_pin_n_.fetch_add(1, std::memory_order_release);
            }
        }
        sc.chunks.push_back({p, bytes, dp});
        const size_t base_idx = sc.first + sc.nalloc;
        for (size_t i = n; i-- > 0;) {   // (the lowest first out of free)
            Slot& sp = slots_[base_idx + i];
            sp.base = p + i * sc.slot_bytes;
            sp.dev_base = dp != nullptr ? dp + i * sc.slot_bytes : nullptr;
            sc.free.push_back((int) (base_idx + i));
        }
        sc.nalloc += n;
        nalloc_ += n;
        return true;
    }
    // protect unpinned ready guesses for the current layer (not yet pinned by begin()) and the layer being prefetched
    static bool is_live_guess(const Slot& sp, int for_layer) {
        return for_layer >= 0 && sp.guess && (sp.layer == for_layer || (for_layer > 0 && sp.layer == for_layer - 1));
    }
    // the slot to give up in class k: when S3-FIFO probation is at/above cap, pop the oldest unpinned probation slot
    // from prob_head in O(1); otherwise scan main_head (capped at kMaxVictimScan once an eligible slot is seen, so
    // eviction never fails spuriously when the head is pinned).  -1: none - or a failed read freed a slot (mu_ held).
    int victim(int k, int for_layer = -1, bool for_prob = false) {
        SClass& sc = classes_[(size_t) k];
        const size_t pcap = sc.prob_cap > 0 && sc.nalloc > 1 ? std::min(sc.prob_cap, sc.nalloc - 1) : 0;
        const bool prefer_prob = pcap > 0 && (for_prob ? sc.n_prob >= pcap : sc.n_prob > pcap);
        if (prefer_prob) {
            for (int s = sc.prob_head; s >= 0;) {
                Slot& sp = slots_[(size_t) s];
                const int nx = sp.next;
                if (sp.state == kLoading) {
                    settle(s);
                    if (!sc.free.empty()) return -1;
                }
                if (sp.state == kReady && sp.pin == 0 && !sp.keep && !is_live_guess(sp, for_layer)) return s;
                s = nx;
            }
        }
        const bool zero_min = cfg_.decay >= 0.0f;
        auto scan_list = [&](int head, int& best, float& bh) -> bool {
            size_t seen = 0;
            for (int s = head; s >= 0;) {
                Slot& sp = slots_[(size_t) s];
                const int nx = sp.next;
                if (sp.state == kLoading) {
                    settle(s);
                    if (!sc.free.empty()) return true;   // failed read freed a slot
                }
                if (sp.state == kReady && sp.pin == 0 && !sp.keep && !is_live_guess(sp, for_layer)) {
                    if (cfg_.policy == kLru) {
                        if (best < 0) best = s;
                        return false;
                    }
                    const float h = heat_[(size_t) sp.layer][(size_t) sp.e];
                    if (best < 0 || h < bh) {
                        best = s;
                        bh = h;
                        if (h == 0.0f && zero_min) return false;   // (heat_ is non-negative: 0 is the global minimum)
                    }
                }
                if (++seen >= kMaxVictimScan && best >= 0) return false;
                s = nx;
            }
            return false;
        };
        int best = -1;
        float bh = 0.0f;
        if (scan_list(sc.main_head, best, bh)) return -1;
        // When admitting to probation below cap, keep growing prob instead of immediately evicting an unripe prob slot
        // (fall back to prob only if all main slots are pinned/ineligible).  When admitting to main below/at cap, also
        // allow a colder LFU probation slot to be evicted before a hotter main slot.
        if (!prefer_prob && sc.prob_head >= 0 &&
            (best < 0 || (!for_prob && cfg_.policy == kLfu && !(bh == 0.0f && zero_min)))) {
            if (scan_list(sc.prob_head, best, bh)) return -1;
        }
        return best;
    }
    // oldest unpinned ready slot holding an unused stale guess or zero-heat expert (mu_ held); -1: none (or a failed
    // read freed a slot).  Skips live guesses for `for_layer` and `for_layer - 1` so lookahead cannot self-evict.
    int victim_cold(int k, int for_layer) {
        SClass& sc = classes_[(size_t) k];
        const bool zero_min = cfg_.decay >= 0.0f;
        auto scan_cold = [&](int head) -> int {
            for (int s = head; s >= 0;) {
                Slot& sp = slots_[(size_t) s];
                const int nx = sp.next;
                if (sp.state == kLoading) {
                    settle(s);
                    if (!sc.free.empty()) return -2;   // freed a slot
                }
                if (sp.state == kReady && sp.pin == 0 && !sp.keep && !is_live_guess(sp, for_layer) &&
                    (sp.guess || (zero_min && heat_[(size_t) sp.layer][(size_t) sp.e] == 0.0f)))
                    return s;
                s = nx;
            }
            return -1;
        };
        const int mv = scan_cold(sc.main_head);
        if (mv != -1) return mv == -2 ? -1 : mv;
        if (zero_min && sc.prob_head >= 0) {
            const int pv = scan_cold(sc.prob_head);
            if (pv != -1) return pv == -2 ? -1 : pv;
        }
        return -1;
    }
    // a slot for a new expert of class k: a free one, a new chunk's, or (evict) one given up (mu_ held); -1: none
    int take_slot(int k, bool evict, int for_layer = -1, bool for_prob = false) {
        if (k < 0 || (size_t) k >= classes_.size()) return -1;
        SClass& sc = classes_[(size_t) k];
        if (sc.free.empty()) grow(k);
        if (sc.free.empty() && evict) {
            const int v = victim(k, for_layer, for_prob);
            if (v >= 0) {
                record_evict(v);
                drop(v);
            }
        }
        if (sc.free.empty()) return -1;
        const int s = sc.free.back();
        sc.free.pop_back();
        return s;
    }
    // chunks detached from the end across classes until `want_bytes` is reclaimed (mu_ held);
    // caller unmaps/frees `free_pinned` and `free_unpinned` outside mu_
    size_t shrink(size_t want_bytes, std::vector<Chunk>& free_unpinned, std::vector<Chunk>& free_pinned) {
        size_t done = 0, reclaimed = 0;
        while (reclaimed < want_bytes) {
            int pick = -1;
            size_t best_chunks = 0;
            for (size_t k = 0; k < classes_.size(); ++k) {
                SClass& sc = classes_[k];
                if (sc.chunks.empty()) continue;
                const size_t c = sc.chunks.size() - 1;
                if (sc.chunks[c].ptr == pinning_ptr_) continue;
                const size_t c_slots = sc.chunks[c].bytes / sc.slot_bytes;
                const size_t first_off = sc.nalloc - c_slots;
                bool busy = false;
                for (size_t i = first_off; i < sc.nalloc && !busy; ++i) {
                    const int sid = (int) (sc.first + i);
                    settle(sid);
                    busy = slots_[(size_t) sid].state == kLoading || slots_[(size_t) sid].pin > 0;
                }
                if (!busy && sc.chunks.size() > best_chunks) {
                    best_chunks = sc.chunks.size();
                    pick = (int) k;
                }
            }
            if (pick < 0) break;
            SClass& sc = classes_[(size_t) pick];
            const size_t c = sc.chunks.size() - 1;
            const Chunk ch = sc.chunks[c];
            const size_t c_slots = ch.bytes / sc.slot_bytes;
            const size_t first_off = sc.nalloc - c_slots;
            const size_t first_sid = sc.first + first_off;
            const size_t end_sid = sc.first + sc.nalloc;
            for (size_t sid = first_sid; sid < end_sid; ++sid)
                if (slots_[sid].state != kFree) {
                    counts_.evicted.fetch_add(1, std::memory_order_relaxed);
                    drop((int) sid);
                }
            sc.free.erase(std::remove_if(sc.free.begin(), sc.free.end(), [&](int s) { return (size_t) s >= first_sid; }),
                          sc.free.end());
            for (size_t sid = first_sid; sid < end_sid; ++sid) {
                slots_[sid].base = nullptr;
                slots_[sid].dev_base = nullptr;
            }
            if (ch.dev_ptr != nullptr && cfg_.unmap_chunk) {
                sc.pinned_bytes = sc.pinned_bytes >= ch.bytes ? sc.pinned_bytes - ch.bytes : 0;
                pinned_bytes_.fetch_sub(ch.bytes, std::memory_order_relaxed);
                if (runtime_mode_) {
                    retired_pinned_.push_back(ch);
                    retired_n_.store(retired_pinned_.size(), std::memory_order_release);
                } else {
                    free_pinned.push_back(ch);
                }
            } else {
                free_unpinned.push_back(ch);
            }
            sc.chunks.pop_back();
            sc.nalloc = first_off;
            nalloc_ -= c_slots;
            reclaimed += ch.bytes;
            ++done;
            counts_.shrunk.fetch_add(1, std::memory_order_relaxed);
        }
        return done;
    }
    void landed() {
        done_.fetch_add(1, std::memory_order_seq_cst);
        if (done_waiters_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(done_mu_);
            done_cv_.notify_all();
        }
    }
    // one matrix into its region at aligned = (off % kAlign) & ~(kMatAlign - 1): unbuffered reads the page-aligned span
    // into dst and shifts down in place only when raw_lead != aligned (0 overhead for already-aligned packs), else
    // buffered reads straight to dst + aligned.  A file whose unbuffered read fails where the buffered one then works (a
    // file system or a USB bridge that opens with O_DIRECT but refuses its reads) is read buffered from then on
    bool read(const Job& j, std::vector<os::fd_t>& own, std::vector<char>& tried) {
        const size_t f = (size_t) j.file;
        const uint64_t raw_lead = j.off % kAlign;
        const uint64_t aligned = raw_lead & ~(kMatAlign - 1);
        auto finish_direct = [&]() -> bool {
            if (raw_lead != aligned) std::memmove(j.dst + aligned, j.dst + raw_lead, (size_t) j.len);
            counts_.direct_bytes.fetch_add((int64_t) j.len, std::memory_order_relaxed);
            return true;
        };
        bool direct_failed = false;
        if (f < files_.direct.size() && files_.direct[f] != os::kBadFd && !no_direct_[f].load(std::memory_order_relaxed)) {
            if (os::pread_direct(files_.direct[f], j.dst, j.len, j.off)) return finish_direct();
            direct_failed = true;
        }
        if (cfg_.unbuffered && f < files_.paths.size()) {
            if (own.size() <= f) {
                own.resize(f + 1, os::kBadFd);
                tried.resize(f + 1, 0);
            }
            if (!tried[f]) {
                tried[f] = 1;
                own[f] = os::open_unbuffered(files_.paths[f]);
            }
            if (own[f] != os::kBadFd && os::pread_unbuffered(own[f], j.dst, j.len, j.off)) return finish_direct();
        }
        const bool ok = f < files_.buf.size() && files_.buf[f] != os::kBadFd &&
                        os::pread_par(files_.buf[f], j.dst + aligned, j.len, j.off);
        if (ok && direct_failed && !no_direct_[f].exchange(true)) {
            counts_.direct_off.fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr, "ds4: RAM store: unbuffered reads of file %zu fail - it is read through the page cache\n", f);
        }
        return ok;
    }
    void reader() {
        std::vector<os::fd_t> own;   // (unbuffered: this reader's own handles, opened as first needed)
        std::vector<char> tried;
        uint32_t my_gen = 0;
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(q_mu_);
                q_cv_.wait(lk, [&] {
                    return quit_ || reopen_gen_.load(std::memory_order_acquire) != my_gen || !demand_q_.empty() ||
                           !guess_q_.empty() || !warm_q_.empty();
                });
                const uint32_t g = reopen_gen_.load(std::memory_order_acquire);
                if (g != my_gen) {
                    lk.unlock();
                    for (os::fd_t f : own) os::close_fd(f);
                    own.clear();
                    tried.clear();
                    my_gen = g;
                    lk.lock();
                    if (++reopen_ack_ >= th_.size()) reopen_cv_.notify_all();
                    continue;
                }
                if (quit_) break;
                std::deque<Job>& q = !demand_q_.empty() ? demand_q_ : (!guess_q_.empty() ? guess_q_ : warm_q_);
                j = q.front();
                q.pop_front();
            }
            if (cfg_.before_read) cfg_.before_read(ReadNote{j.layer, j.e, j.r, j.guess, j.dst, j.off, j.len});
            const bool ok = read(j, own, tried);
            Slot& sp = slots_[(size_t) j.slot];
            if (!ok) sp.bad.store(true, std::memory_order_release);
            if (sp.left.fetch_sub(1, std::memory_order_acq_rel) == 1) landed();
        }
        for (os::fd_t f : own) os::close_fd(f);
    }

    Cfg cfg_;
    std::vector<Geo> geo_;
    Files files_;
    size_t tr_[3] = {0, 0, 0};   // max layout (legacy)
    size_t slot_bytes_ = 0, budget_bytes_ = 0, max_chunk_bytes_ = 0, nmax_ = 0, nalloc_ = 0, chunk_slots_ = 1;
    std::vector<SClass> classes_;
    std::vector<size_t> pin_order_;
    std::vector<int> cls_of_;
    std::unique_ptr<Slot[]> slots_;
    std::vector<std::vector<int>> where_;      // [layer][e]: its slot, -1
    std::vector<std::vector<float>> heat_;
    std::vector<std::vector<uint32_t>> ghost_; // [layer][e]: class ghost_seq when evicted untouched from probation (0: none)
    std::vector<uint64_t> asks_;
    bool grow_ok_ = true;
    bool pin_ok_ = true;
    bool pin_prio_on_ = false;
    bool runtime_mode_ = false;
    uint8_t* pinning_ptr_ = nullptr;
    std::vector<Chunk> retired_pinned_;
    std::atomic<size_t> retired_n_{0};
    std::atomic<size_t> pending_pin_n_{0};
    std::atomic<size_t> pinned_bytes_{0};
    mutable std::mutex mu_;   // (the slots' bookkeeping; before q_mu_ when both)
    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<Job> demand_q_, guess_q_, warm_q_;
    bool quit_ = false;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
    std::atomic<uint64_t> done_{0};
    std::atomic<int> done_waiters_{0};
    std::unique_ptr<std::atomic<bool>[]> no_direct_;   // [file]: unbuffered reads fail there
    std::atomic<uint32_t> reopen_gen_{0};
    size_t reopen_ack_ = 0;
    std::condition_variable reopen_cv_;
    std::vector<std::thread> th_;
    std::mutex w_mu_;   // (watch_every's thread)
    std::condition_variable w_cv_;
    bool w_quit_ = false;
    std::thread w_th_;
    Counts counts_;
};

}  // namespace maya::ds4
