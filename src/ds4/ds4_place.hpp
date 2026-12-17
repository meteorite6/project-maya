// src/ds4/ds4_place.hpp - the DeepSeek engine's trunk expert placement as pure host arithmetic: how many VRAM slots
// each layer's experts get (the per-byte queue with a profile, the even split without), and how a layer's slots split
// into statics, recent slots and the expert cache's spare - shared by ds4_model.cu (place_experts) and
// tests/ds4_place_test.cpp.
//
// fit 0 is the engine's own rule at 3589d6f (place_experts, ds4_model.cu: the queue, the even split, the split); the
// engine keeps its inline code for it, and these functions at fit 0 are what the test checks against a real load and
// what DS4_RECENT_FIT's load line counts against.  DS4_RECENT_FIT (MAYA_DS4_RECENT_FIT, off by default):
//   1: the split only - a layer whose slots cannot hold the whole recent set beside a static and the spare keeps as
//      many recent slots as leave one static and the spare (today: none, so a layer under DS4_RECENT + 2 slots has no
//      recency cache at all - the 2.5-bit layers of the 2.25bpw EXL3 pack, 18-31 slots, a quarter of the picks);
//   2: also the queue - each layer first takes its recent set, a static and the spare (the floor; over the budget:
//      the queue as at 1), then each further slot is priced at the share of the static it adds (the split keeps
//      recent_n + 1 of a layer's slots for the cache, so its k-th slot is static k - 1 - recent_n), not the k-th
//      expert's share.
// Only where the slots go changes: the CPU lane and the GPU compute the same experts (rounding-level, as #644).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <queue>
#include <string>
#include <utility>
#include <vector>

namespace maya::ds4::place {

// DS4_RECENT_FIT's value: unset, empty, 0, negative or not a number -> 0 (off); 1; 2 and above -> 2
inline int recent_fit_of(const char* v) {
    if (v == nullptr || *v == 0) return 0;
    return std::clamp(std::atoi(v), 0, 2);
}

// a layer's routing shares, largest first: its profile counts smoothed a tenth toward even (a layer the profile barely
// saw is not left without) - the queue's prices, a share a byte
inline std::vector<double> shares(const uint32_t* p, int n_exp) {
    double sum = 0;
    for (int e = 0; e < n_exp; ++e) sum += p[e];
    std::vector<double> s;
    s.reserve((size_t) n_exp);
    for (int e = 0; e < n_exp; ++e) s.push_back(0.9 * (sum > 0 ? p[e] / sum : 1.0 / n_exp) + 0.1 / n_exp);
    std::sort(s.begin(), s.end(), std::greater<double>());
    return s;
}

// a layer the queue gives slots to (one of a group's trunk layers with one expert layout)
struct QLayer {
    int il = 0;                  // the layer's index (a tie goes to the larger, as the engine's queue)
    int n_exp = 0;
    double unit = 0;             // bytes a slot (a member's mean part, a group's)
    std::vector<double> share;   // shares(), largest first
};

// the slots the recent set's floor takes in a layer (fit 2): the set, a static and the spare, at most every expert
inline int fit_floor(int n_exp, int recent_n) { return std::min(n_exp, std::max(0, recent_n) + 2); }

// the per-byte queue: one slot at a time to the layer whose next slot's share a byte is the largest, while the budget
// holds it (a layer whose next one does not fit drops out; smaller ones may still).  slots[i] for q[i].  fit < 2:
// the engine's queue.  fit 2: the floor first, then the split's prices; false (slots untouched) when the floor's
// bytes are over the budget - the caller then places as at fit 1
inline bool queue(const std::vector<QLayer>& q, double budget, int recent_n, int fit, std::vector<int>& slots) {
    std::vector<int> s(q.size(), 0);
    double used = 0;
    if (fit >= 2) {
        for (size_t i = 0; i < q.size(); ++i) {
            s[i] = fit_floor(q[i].n_exp, recent_n);
            used += q[i].unit * s[i];
        }
        if (used > budget) return false;
    }
    int il_max = -1;
    for (const QLayer& x : q) il_max = std::max(il_max, x.il);
    std::vector<int> at((size_t) (il_max + 1), -1);   // layer -> its place in q
    for (size_t i = 0; i < q.size(); ++i) at[(size_t) q[i].il] = (int) i;
    // the price of layer i's slot k + 1 (it holds k): the k-th expert's share, or (fit 2) the share of the static it
    // adds, k - 1 - recent_n (a layer at its floor or above holds at least one)
    auto price = [&](size_t i, int k) {
        const int j = fit >= 2 ? std::clamp(k - 1 - std::max(0, recent_n), 0, q[i].n_exp - 1) : k;
        return q[i].share[(size_t) j] / q[i].unit;
    };
    using Top = std::pair<double, int>;   // (the next slot's share a byte, layer)
    std::priority_queue<Top> pq;
    for (size_t i = 0; i < q.size(); ++i)
        if (fit < 2 || s[i] < q[i].n_exp) pq.push({price(i, s[i]), q[i].il});
    while (!pq.empty()) {
        const size_t i = (size_t) at[(size_t) pq.top().second];
        pq.pop();
        if (used + q[i].unit > budget) continue;   // (this layer's experts no longer fit; smaller ones may)
        used += q[i].unit;
        if (++s[i] < q[i].n_exp) pq.push({price(i, s[i]), q[i].il});
    }
    slots = std::move(s);
    return true;
}

// without a profile (or DS4_PLACE_UNIFORM): each layer the same share of its experts, then what the floors left, whole
// experts layer by layer
inline void even(const std::vector<QLayer>& q, double budget, std::vector<int>& slots) {
    double want = 0;
    for (const QLayer& x : q) want += x.unit * x.n_exp;
    const double frac = want > 0 ? std::min(1.0, budget / want) : 0.0;
    std::vector<int> s(q.size(), 0);
    for (size_t i = 0; i < q.size(); ++i) {
        s[i] = std::min(q[i].n_exp, (int) std::floor(frac * q[i].n_exp));
        while (s[i] > 0 && q[i].unit * s[i] > budget) --s[i];   // (the floors can still round the total up)
    }
    double used = 0;
    for (size_t i = 0; i < q.size(); ++i) used += q[i].unit * s[i];
    for (size_t i = 0; i < q.size(); ++i)
        while (s[i] < q[i].n_exp && used + q[i].unit <= budget) {
            ++s[i];
            used += q[i].unit;
        }
    slots = std::move(s);
}

// a layer's recent slots out of its n_slots (2 or more, fewer than its experts, the expert cache on - a layer with a
// spare): the whole set where a static is left beside it and the spare, else none (fit 0, the engine's rule) or (fit
// 1 or 2, 3 slots or more) as many as leave one static and the spare.  eligible: a trunk layer of a load whose recent
// slots can fill (the engine's !mtp && (!file_experts || (gguf && DS4_LAND)))
inline int recent_slots(int n_slots, int recent_n, bool eligible, int fit) {
    if (recent_n <= 0 || !eligible) return 0;
    if (n_slots - 1 - recent_n >= 1) return recent_n;
    return fit >= 1 && n_slots >= 3 ? std::min(recent_n, n_slots - 2) : 0;
}

// a layer's slots: statics [0, statics), recent slots [statics, statics + recent), the spare last
struct Split {
    int slots = 0, statics = 0, recent = 0, spare = 0;
};

// the split of a layer the queue gave n_vram slots: every expert in VRAM, the cache off or one slot -> every slot a
// static; else the recent slots and the spare out of them
inline Split split(int n_vram, int n_exp, bool cache, int recent_n, bool eligible, int fit) {
    Split s;
    s.slots = std::min(n_vram, n_exp);
    if (cache && s.slots >= 2 && s.slots < n_exp) {
        s.recent = recent_slots(s.slots, recent_n, eligible, fit);
        s.spare = 1;
        s.statics = s.slots - 1 - s.recent;
    } else {
        s.statics = s.slots;
    }
    return s;
}

// ---- DS4_PLACE_JOINT=1: joint trunk + DSpark MTP VRAM placement (pure host arithmetic)

// Dirichlet-smoothed per-expert routing probabilities (in expert index order 0..n_exp-1):
//   p_hat[e] = (p[e] + alpha * n_exp * g_e) / (sum(p) + alpha * n_exp)
// where g_e = gate_l2[e] / sum(gate_l2) (or 1 / n_exp if gate_l2 is null/short or has non-positive sum).
// Non-finite or negative gate_l2 entries are treated as 0.
inline std::vector<double> dirichlet_shares(const uint32_t* p, int n_exp, const float* gate_l2 = nullptr,
                                            size_t gate_n = 0, double alpha = 10.0) {
    std::vector<double> out;
    if (n_exp <= 0) return out;
    out.resize((size_t) n_exp, 0.0);
    const double a = std::isfinite(alpha) ? std::max(0.0, alpha) : 0.0;
    double gsum = 0.0;
    if (gate_l2 != nullptr && gate_n >= (size_t) n_exp) {
        for (int e = 0; e < n_exp; ++e) {
            const double v = (double) gate_l2[e];
            if (std::isfinite(v) && v > 0.0) {
                out[(size_t) e] = v;
                gsum += v;
            }
        }
    }
    const double unif = 1.0 / (double) n_exp;
    for (int e = 0; e < n_exp; ++e) out[(size_t) e] = gsum > 0.0 ? out[(size_t) e] / gsum : unif;
    double psum = 0.0;
    if (p != nullptr)
        for (int e = 0; e < n_exp; ++e) psum += (double) p[e];
    const double prior_tot = a * (double) n_exp;
    const double den = psum + prior_tot;
    for (int e = 0; e < n_exp; ++e) {
        const double pe = p != nullptr ? (double) p[e] : 0.0;
        out[(size_t) e] = den > 0.0 ? (pe + prior_tot * out[(size_t) e]) / den : unif;
    }
    return out;
}

// Effective per-pick miss latency (ms) for a trunk layer given expert blob bytes and whether it uses IQ1_S.
inline double trunk_ceff_ms(double blob_bytes, bool is_iq1s) {
    const double b_mb = std::isfinite(blob_bytes) ? std::max(0.0, blob_bytes) / 1e6 : 0.0;
    const double c_cpu = 0.017 * b_mb + (is_iq1s ? 0.115 : 0.100);
    const double c_pcie = b_mb / 40.0;
    const double c_disk = 0.0756 * b_mb;
    const double c_ram = (c_cpu + c_pcie) > 0.0 ? (c_cpu * c_pcie) / (c_cpu + c_pcie) : 0.0;
    const double p_cold = 0.03 + (b_mb > 9.0 ? 0.04 : 0.0);
    return c_ram + p_cold * c_disk;
}

// Effective per-pick miss latency (ms) for a DSpark MTP layer.
inline double mtp_ceff_ms(bool mtp_stream, double mtp_w = 1.0) {
    const double w = std::isfinite(mtp_w) ? std::max(0.0, mtp_w) : 1.0;
    return w * (mtp_stream ? 0.109 : 0.21);
}

struct JLayer {
    int il = 0;                  // layer index (tie-break: larger il, matching place::queue)
    int n_exp = 0;               // total routed experts in this layer
    int k_exp = 0;               // experts routed per token (e.g. 6 trunk, 3 MTP)
    int cap = -1;                // optional upper bound on slots (< 0: n_exp; e.g. explicit DS4_DRAFT_VRAM)
    bool mtp = false;            // true for DSpark MTP block, false for trunk layer
    double unit = 0.0;           // bytes per VRAM slot (ucount(l))
    double tail_unit = 0.0;      // 256-aligned bytes per lendable trunk tail slot (0: ceil(unit/256)*256)
    double c_eff = 0.0;          // effective per-pick miss latency (ms)
    std::vector<double> share;   // routing probabilities (size n_exp; sorted descending internally)
};

struct JointCfg {
    double t_trunk = 3.0;        // effective window size T_eff for trunk layers
    double t_mtp = 4.2;          // effective window size T_eff for MTP layers
    int trunk_floor = 4;         // minimum VRAM slots per trunk layer (clamped to cap / n_exp)
    double need_with_ring = 0.0; // minimum lendable trunk tail bytes (sum_{!mtp} max(0, s_l - 1) * tail_unit)
    bool reserve_spare = false;  // when true, slot k >= 2 prices static expert index k - 1 (expert_cache spare)
};

inline double joint_tail_unit(const JLayer& x) {
    if (x.tail_unit > 0.0) return x.tail_unit;
    return x.unit > 0.0 ? std::ceil(x.unit / 256.0) * 256.0 : 0.0;
}

// Total lendable trunk tail bytes matching place_experts' var_tail (at most min(slots, n_exp) - 1 slots per trunk layer).
inline double joint_tail_bytes(const std::vector<JLayer>& q, const std::vector<int>& slots) {
    double bytes = 0.0;
    const size_t n = std::min(q.size(), slots.size());
    for (size_t i = 0; i < n; ++i) {
        if (q[i].mtp) continue;
        const int lend = std::max(0, std::min(slots[i], q[i].n_exp) - 1);
        bytes += (double) lend * joint_tail_unit(q[i]);
    }
    return bytes;
}

// Unified greedy max-heap over trunk and MTP layers maximizing marginal expected latency saved per byte:
//   score(l, k) = c_eff * (1 - pow(1 - min(1.0, k_exp * s_hat), T_eff)) / unit
// Enforces >= trunk_floor slots per trunk layer, optional per-layer cap, and the var_tail >= need_with_ring safety
// invariant (deferring MTP slots while trunk_lend < need_with_ring if accepting them could starve trunk below
// need_with_ring, then re-queuing them once trunk_lend >= need_with_ring). Returns false (leaving slots untouched)
// only if the trunk floor itself exceeds budget.
inline bool joint_queue(const std::vector<JLayer>& q, double budget, const JointCfg& cfg, std::vector<int>& slots) {
    const size_t n = q.size();
    std::vector<int> s(n, 0), lim(n, 0);
    std::vector<std::vector<double>> sorted(n);
    std::vector<double> tu(n, 0.0);
    const int tf = std::max(std::max(0, cfg.trunk_floor), cfg.need_with_ring > 0.0 ? 1 : 0);
    double used = 0.0, trunk_lend = 0.0, trunk_headroom = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const JLayer& x = q[i];
        if (x.n_exp <= 0 || !(x.unit > 0.0) || !std::isfinite(x.unit)) continue;
        lim[i] = std::max(0, std::min(x.n_exp, x.cap >= 0 ? x.cap : x.n_exp));
        tu[i] = joint_tail_unit(x);
        if (lim[i] == 0) continue;
        sorted[i].assign((size_t) x.n_exp, 0.0);
        const size_t copy_n = std::min((size_t) x.n_exp, x.share.size());
        for (size_t e = 0; e < copy_n; ++e)
            sorted[i][e] = std::isfinite(x.share[e]) && x.share[e] > 0.0 ? x.share[e] : 0.0;
        std::sort(sorted[i].begin(), sorted[i].end(), std::greater<double>());
        if (!x.mtp) {
            s[i] = std::min(lim[i], tf);
            used += (double) s[i] * x.unit;
            trunk_lend += (double) std::max(0, s[i] - 1) * tu[i];
            trunk_headroom += (double) std::max(0, lim[i] - std::max(1, s[i])) * tu[i];
        }
    }
    if (used > budget) return false;
    const double t_trunk = std::max(0.0, cfg.t_trunk);
    const double t_mtp = std::max(0.0, cfg.t_mtp);
    auto score = [&](size_t i, int k) -> double {
        const JLayer& x = q[i];
        const int j = cfg.reserve_spare ? std::clamp(k - 1, 0, x.n_exp - 1) : std::clamp(k, 0, x.n_exp - 1);
        const double p_one = std::clamp((double) std::max(0, x.k_exp) * sorted[i][(size_t) j], 0.0, 1.0);
        const double t_eff = x.mtp ? t_mtp : t_trunk;
        const double p_win = 1.0 - std::pow(1.0 - p_one, t_eff);
        return std::max(0.0, x.c_eff) * p_win / x.unit;
    };
    auto max_avail_trunk_unit = [&]() -> double {
        double mu = 0.0;
        for (size_t i = 0; i < n; ++i)
            if (!q[i].mtp && s[i] < lim[i] && q[i].unit > mu) mu = q[i].unit;
        return mu;
    };
    using Top = std::pair<double, std::pair<int, size_t>>;   // (score, (il, index in q))
    std::priority_queue<Top> pq;
    for (size_t i = 0; i < n; ++i)
        if (s[i] < lim[i]) pq.push({score(i, s[i]), {q[i].il, i}});
    std::vector<size_t> deferred_mtp;
    while (!pq.empty()) {
        const size_t i = pq.top().second.second;
        pq.pop();
        if (s[i] >= lim[i] || used + q[i].unit > budget) continue;
        if (q[i].mtp && cfg.need_with_ring > 0.0 && trunk_lend < cfg.need_with_ring) {
            const double deficit = cfg.need_with_ring - trunk_lend;
            const double rem_after = budget - used - q[i].unit;
            const double guard = max_avail_trunk_unit();
            if (trunk_headroom < deficit || rem_after < deficit + guard) {
                deferred_mtp.push_back(i);
                continue;
            }
        }
        const int prev = s[i]++;
        used += q[i].unit;
        if (!q[i].mtp && prev >= 1) {
            const double was = trunk_lend;
            trunk_lend += tu[i];
            trunk_headroom = std::max(0.0, trunk_headroom - tu[i]);
            if (was < cfg.need_with_ring && trunk_lend >= cfg.need_with_ring && !deferred_mtp.empty()) {
                for (size_t mi : deferred_mtp)
                    if (s[mi] < lim[mi]) pq.push({score(mi, s[mi]), {q[mi].il, mi}});
                deferred_mtp.clear();
            }
        }
        if (s[i] < lim[i]) pq.push({score(i, s[i]), {q[i].il, i}});
    }
    slots = std::move(s);
    return true;
}

// ---- DS4_SPLIT: the group that runs each trunk layer
// "a,b,..": the layers each group takes, in the groups' order - a count past the last group is left out, the layers
// past the last count go to the last group (both as ever).  "n@g": the next n layers on group g, whichever its turn.
// False: an n@g that names no group.
inline bool layer_groups(const char* text, int n_groups, int n_layers, std::vector<int>& grp, std::string& err) {
    grp.assign((size_t) std::max(0, n_layers), std::max(0, n_groups - 1));
    int il = 0, gi = 0;
    for (const char* q = text; q != nullptr && *q;) {
        const int n = std::atoi(q);
        int at = -1;
        while (*q && *q != ',' && *q != '@') ++q;
        if (*q == '@') {
            char* e = nullptr;
            const long v = std::strtol(q + 1, &e, 10);
            if (e == q + 1 || (*e != 0 && *e != ',') || v < 0 || v >= n_groups) {
                err = "DS4_SPLIT: n@g names a group, 0.." + std::to_string(n_groups - 1);
                return false;
            }
            at = (int) v;
            q = e;
        }
        if (*q == ',') ++q;
        if (at < 0 && gi >= n_groups) continue;
        const int to = at >= 0 ? at : gi++;
        for (int j = 0; j < n && il < n_layers; ++j) grp[(size_t) il++] = to;
    }
    return true;
}

// The layers that go back to a group that ran earlier ones (an n@g): `at` their first, -1 where every group's layers
// are one run.  A device's thread puts its layers on its stream in order and hands a window (or a prompt's chunk) on
// once, so what runs is one group in two runs of layers, the second the trunk's last layers.  False: anything else.
inline bool layers_back(const std::vector<int>& grp, int n_groups, int& at, std::string& err) {
    std::vector<int> runs((size_t) std::max(0, n_groups), 0);
    at = -1;
    for (size_t il = 0; il < grp.size(); ++il) {
        const int gi = grp[il];
        if (il > 0 && grp[il - 1] == gi) continue;
        if (++runs[(size_t) gi] == 1) continue;
        if (at >= 0) {
            err = "DS4_SPLIT: one group takes layers a second time, and only the trunk's last ones (a,b,..,n@g)";
            return false;
        }
        at = (int) il;
    }
    for (size_t il = at < 0 ? grp.size() : (size_t) at; il < grp.size(); ++il)
        if (grp[il] != grp[(size_t) at]) {
            err = "DS4_SPLIT: the layers that go back to a group (n@g) are the trunk's last ones";
            return false;
        }
    return true;
}

}  // namespace maya::ds4::place
