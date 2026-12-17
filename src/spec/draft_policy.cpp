// src/spec/draft_policy.cpp - see include/maya/spec/draft_policy.hpp.
#include "maya/spec/draft_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace maya::spec {
namespace {

// The shape of a round's cost by window size, relative to one token, used only for sizes not measured yet (the
// measured round times replace it). Between the RTX 5070's measured curves: +10 ms per token with every missed expert
// on the CPU (bench/results/2026-09-27-spec/window-cost), flatter with the default CPU/DMA split; past 8 tokens the
// last slope, extrapolated.
constexpr double kShape[DraftPolicy::kMaxT + 1] = {0.0,  1.0,  1.35, 1.7, 2.05, 2.45, 2.85, 3.25, 3.6,
                                                   3.95, 4.3,  4.65, 5.0, 5.35, 5.7,  6.05, 6.4};
constexpr double kCostAlpha = 0.1;    // EMA weight of a new round time
constexpr double kTokAlpha = 0.05;    // EMA weight of a new MTP window outcome
constexpr double kDecay = 0.97;       // lookup counts: older windows fade
// Before a bucket has data: the longer the match, the likelier its continuation (llama.cpp's lookup decoding gates
// on the same thing); worth 4 observations, so a few real windows override it
constexpr double kPriorQ[DraftPolicy::kBuckets] = {0.75, 0.88, 0.93, 0.96};
constexpr double kPriorN = 4.0;
constexpr int kProbes = 3;       // a lookup window size is tried this often before its guessed cost can veto it

// The cost-aware window
constexpr long long kBandEdge[DraftPolicy::kBands - 1] = {8192, 65536};   // (a band from each edge on)
constexpr double kOutlier = 2.0;      // a round time counts as at most this x what its size is known to cost,
constexpr double kOutlierW = 0.25;    // and then as this much of a round
constexpr double kStale = 256.0;      // rounds without a measurement after which a size's cost is taken again
constexpr double kTryOdds = 0.5;      // a size not known well enough is tried while its drafts all hold this often
constexpr double kOddsDecay = 0.995;  // the block drafts' acceptance table: older drafts fade (per cell)

double unit(double c) { return c > 0.0 ? std::min(c, 1.0) : 0.0; }   // (NaN: 0)

double platt(double c, double intercept, double slope) {
    c = unit(c);
    if (intercept == 0.0 && slope == 1.0) return c;
    if (c <= 1e-6) return 0.0;
    if (c >= 1.0 - 1e-6) return 1.0;
    const double z = intercept + slope * std::log(c / (1.0 - c));
    return z >= 0.0 ? 1.0 / (1.0 + std::exp(-z)) : std::exp(z) / (1.0 + std::exp(z));
}

// Concave coupon-collector basis for the coupled renewal-reward cost model.
double basis_x(int t, double gamma) { return t > 1 ? std::pow((double) (t - 1), gamma) : 0.0; }

// Weighted Pool-Adjacent-Violators (non-decreasing) over n <= kMaxT + 1 blocks.
void pava(const double* num, const double* wt, int n, double* out) {
    struct Blk {
        double sum, w;
        int lo, hi;
    };
    Blk st[DraftPolicy::kMaxT + 1];
    int top = 0;
    for (int i = 0; i < n; ++i) {
        st[top++] = {num[i], wt[i], i, i};
        while (top >= 2) {
            const Blk& a = st[top - 2];
            const Blk& b = st[top - 1];
            if (a.sum * b.w <= b.sum * a.w) break;
            st[top - 2] = {a.sum + b.sum, a.w + b.w, a.lo, b.hi};
            --top;
        }
    }
    for (int k = 0; k < top; ++k) {
        const double v = st[k].w > 0.0 ? st[k].sum / st[k].w : 0.0;
        for (int i = st[k].lo; i <= st[k].hi; ++i) out[i] = v;
    }
}

}  // namespace

DraftPolicy::DraftPolicy(int max_t, double margin)
    : max_t_(std::clamp(max_t, 1, kMaxT)), margin_(margin) {}

void DraftPolicy::set_renewal(const RenewalCfg& cfg) {
    renewal_ = cfg;
    renewal_.cost_rho = std::clamp(renewal_.cost_rho, 0.5, 0.9999);
    renewal_.basis_gamma = std::isfinite(renewal_.basis_gamma) ? std::clamp(renewal_.basis_gamma, 0.1, 2.0) : 0.85;
    renewal_.slope_prior = std::isfinite(renewal_.slope_prior) ? std::max(0.01, renewal_.slope_prior) : 0.22;
    renewal_.slope_kappa = std::isfinite(renewal_.slope_kappa) ? std::max(0.0, renewal_.slope_kappa) : 1.0;
    renewal_.resid_alpha = std::clamp(renewal_.resid_alpha, 0.001, 1.0);
    renewal_.resid_prior = std::max(0.0, renewal_.resid_prior);
    renewal_.resid_clip = std::clamp(renewal_.resid_clip, 0.0, 0.9);
    renewal_.outlier = std::max(1.05, renewal_.outlier);
    renewal_.outlier_warmup = std::max(renewal_.outlier, renewal_.outlier_warmup);
    renewal_.outlier_lo = std::max(1.05, renewal_.outlier_lo);
    renewal_.outlier_w = std::clamp(renewal_.outlier_w, 0.01, 1.0);
    renewal_.prompt_keep = std::clamp(renewal_.prompt_keep, 0.01, 1.0);
    renewal_.prompt_ridge_cap = std::max(0.5, renewal_.prompt_ridge_cap);
    renewal_.prompt_lam_cap = std::max(0.0, renewal_.prompt_lam_cap);
    renewal_.lam_prior = std::isfinite(renewal_.lam_prior) ? std::max(1e-6, renewal_.lam_prior) : 0.030;
    renewal_.lam_alpha = std::clamp(renewal_.lam_alpha, 0.001, 1.0);
    renewal_.odds_decay = std::clamp(renewal_.odds_decay, 0.5, 1.0);
    renewal_.platt_intercept = std::isfinite(renewal_.platt_intercept) ? renewal_.platt_intercept : 0.0;
    renewal_.platt_slope = std::isfinite(renewal_.platt_slope) ? std::max(0.1, renewal_.platt_slope) : 1.0;
    renewal_.prior_pool = std::max(1e-6, renewal_.prior_pool);
    renewal_.prior_pos = std::max(1e-6, renewal_.prior_pos);
    renewal_.probe_frac = std::clamp(renewal_.probe_frac, 0.0, 2.0);
    renewal_.probe_ridge_n = std::max(0.0, renewal_.probe_ridge_n);
    renewal_.stale_rounds = std::max(1.0, renewal_.stale_rounds);
    renewal_.warmup_rounds = std::max(0, renewal_.warmup_rounds);
    if (renewal_.enabled) {
        double tot = 0.0;
        for (int p = 0; p < kOddsPos; ++p)
            for (int b = 0; b < kOddsBins; ++b) tot += seen_[(size_t) p][(size_t) b];
        if (tot > 0.0) rebuild_pool();
        else pool_ready_ = false;
    }
}

void DraftPolicy::on_prompt() {
    if (!renewal_.enabled) return;
    const double pk = renewal_.prompt_keep;
    for (int k = 0; k < kBands; ++k) {
        RBand& rb = rb_[(size_t) k];
        if (rb.s00 > 0.0) {
            double f = std::min(pk, renewal_.prompt_ridge_cap / rb.s00);
            const double floor_n = std::min(rb.s00, 0.5);
            if (rb.s00 * f < floor_n) f = floor_n / rb.s00;
            rb.s00 *= f;
            rb.s01 *= f;
            rb.s11 *= f;
            rb.sy0 *= f;
            rb.sy1 *= f;
        }
        if (rb.lam_n > 0.0 && rb.lam_ms > 0.0) {
            const double shrunk_lam = 0.5 * (rb.lam_tok / rb.lam_ms + renewal_.lam_prior);
            rb.lam_tok = shrunk_lam * rb.lam_ms;
        }
        rb.lam_n = std::min(rb.lam_n * pk, renewal_.prompt_lam_cap);
        for (int t = 1; t <= kMaxT; ++t) rb.rn[t] = std::min(rb.rn[t] * pk, renewal_.prompt_ridge_cap);
        rb.prompt_rounds = 0;
    }
}

double DraftPolicy::lambda() const {
    if (!renewal_.enabled) return 0.0;
    const RBand& rb = rb_[(size_t) band_];
    return rb.lam_n >= (double) renewal_.warmup_rounds && rb.lam_ms > 0.0 ? rb.lam_tok / rb.lam_ms : 0.0;
}

void DraftPolicy::affine_fit(int band, double& a, double& b) const {
    const RBand& rb = rb_[(size_t) band];
    const double sp = renewal_.slope_prior;
    if (!(rb.s00 > 0.0)) {
        a = 1.0;
        b = sp;
        return;
    }
    const double k = renewal_.slope_kappa;
    const double a00 = rb.s00 + k * sp * sp;
    const double a01 = rb.s01 - k * sp;
    const double a11 = rb.s11 + k;
    const double det = a00 * a11 - a01 * a01;
    if (det > 1e-18) {
        a = (a11 * rb.sy0 - a01 * rb.sy1) / det;
        b = (-a01 * rb.sy0 + a00 * rb.sy1) / det;
    } else {
        a = rb.sy0 / rb.s00;
        b = sp * a;
    }
    if (!std::isfinite(a) || !std::isfinite(b)) {
        a = std::max(1e-6, rb.sy0 / rb.s00);
        b = sp * a;
    }
    if (a < 1e-6) a = 1e-6;
    if (b < 0.0) {
        b = 0.0;
        a = std::max(1e-6, rb.sy0 / rb.s00);
    } else if (b > 5.0 * a) {
        b = 5.0 * a;
    }
}

void DraftPolicy::renewal_costs(int band, double out[kMaxT + 1]) const {
    out[0] = 0.0;
    const RBand& rb = rb_[(size_t) band];
    if (!(rb.s00 > 0.0)) {
        for (int t = 1; t <= kMaxT; ++t)
            out[t] = 1.0 + renewal_.slope_prior * basis_x(t, renewal_.basis_gamma);
        return;
    }
    double a = 1.0, b = renewal_.slope_prior;
    affine_fit(band, a, b);
    double num[kMaxT], wt[kMaxT], mono[kMaxT];
    for (int t = 1; t <= kMaxT; ++t) {
        const double aff = a + b * basis_x(t, renewal_.basis_gamma);
        const bool is_stale =
            cost_n_[(size_t) band][t] > 0.0 && rounds_ - last_[(size_t) band][t] > renewal_.stale_rounds;
        const double eff_rn = is_stale ? 0.0 : rb.rn[t];
        const double shrink = eff_rn > 0.0 ? eff_rn / (eff_rn + renewal_.resid_prior) : 0.0;
        const double est = std::max(1e-6, aff * (1.0 + shrink * rb.resid[t]));
        const double w = 1.0 + eff_rn;
        num[t - 1] = est * w;
        wt[t - 1] = w;
    }
    pava(num, wt, kMaxT, mono);
    for (int t = 1; t <= kMaxT; ++t) out[t] = std::max(1e-6, mono[t - 1]);
}

void DraftPolicy::rebuild_pool() {
    static_assert(kOddsBins <= kMaxT + 1, "pava stack fits kOddsBins");
    double num[kOddsBins], wt[kOddsBins];
    for (int b = 0; b < kOddsBins; ++b) {
        double h = 0.0, s = 0.0;
        for (int p = 0; p < kOddsPos; ++p) {
            h += held_[(size_t) p][(size_t) b];
            s += seen_[(size_t) p][(size_t) b];
        }
        const double mid = platt((b + 0.5) / (double) kOddsBins, renewal_.platt_intercept, renewal_.platt_slope);
        num[b] = h + renewal_.prior_pool * mid;
        wt[b] = s + renewal_.prior_pool;
    }
    pava(num, wt, kOddsBins, p_pool_.data());
    pool_ready_ = true;
}

int DraftPolicy::bucket(int match) {
    return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3;
}

double DraftPolicy::lookup_rate(int match) const {
    const int b = bucket(match);
    return (ok_[b] + kPriorN * kPriorQ[b]) / (ok_[b] + bad_[b] + kPriorN);
}

double DraftPolicy::cost_ms(int t) const {
    t = std::clamp(t, 1, kMaxT);
    if (renewal_.enabled) {
        double rc[kMaxT + 1];
        renewal_costs(band_, rc);
        return rc[t];
    }
    const auto& c = cost_[(size_t) band_];
    const auto& cn = cost_n_[(size_t) band_];
    if (cn[t] > 0) return c[t];
    // scale from the measured sizes, weighting each by how often it was seen
    double num = 0.0, den = 0.0;
    for (int u = 1; u <= kMaxT; ++u)
        if (cn[u] > 0) {
            const double w = std::min(cn[u], 20.0);
            num += w * c[u] * kShape[t] / kShape[u];
            den += w;
        }
    return den > 0 ? num / den : kShape[t];
}

double DraftPolicy::mtp_tokens(int t) const {
    if (mtp_n_[t] > 0) return mtp_tok_[t];
    return 1.0 + 0.7 * (t - 1);       // before any MTP window of this size: a typical acceptance
}

DraftPolicy::Pick DraftPolicy::choose(int t_mtp, int lookup_k, int match) const {
    Pick p;
    p.t = std::clamp(t_mtp, 1, max_t_);
    if (lookup_k <= 0) return p;
    const double base = mtp_tokens(p.t) / cost_ms(p.t);
    const double q = lookup_rate(match);
    double e = 1.0, qi = 1.0, best = 0.0;
    int best_t = 0;
    for (int k = 1; k <= std::min(lookup_k, max_t_ - 1); ++k) {
        qi *= q;
        e += qi;
        const double r = e / cost_ms(k + 1);
        if (r > best) { best = r; best_t = k + 1; }
    }
    if (best_t > 0 && best > base * (1.0 + margin_)) {
        p.lookup = true;
        p.t = best_t;
        return p;
    }
    // a guessed cost can keep the policy from ever measuring a size: the first few times a confident lookup would
    // need a size not measured yet, it is tried (verification keeps the output; only the one round's speed is at stake)
    const int t_full = std::min(lookup_k, max_t_ - 1) + 1;
    if (t_full > p.t && cost_n_[(size_t) band_][t_full] < kProbes && q >= 0.85) {
        p.lookup = true;
        p.t = t_full;
    }
    return p;
}

void DraftPolicy::observe(bool lookup, int t, int accepted, int match, double round_ms) {
    t = std::clamp(t, 1, kMaxT);
    if (round_ms > 0) {
        double& c = cost_[(size_t) band_][t];
        double& cn = cost_n_[(size_t) band_][t];
        c = cn > 0 ? (1.0 - kCostAlpha) * c + kCostAlpha * round_ms : round_ms;
        cn += 1.0;
    }
    if (lookup) {
        const int b = bucket(match);
        ok_[b] = kDecay * ok_[b] + accepted;
        bad_[b] = kDecay * bad_[b] + (accepted < t - 1 ? 1.0 : 0.0);
        win_[b] = kDecay * win_[b] + 1.0;
    } else {
        const double got = accepted + 1.0;
        mtp_tok_[t] = mtp_n_[t] > 0 ? (1.0 - kTokAlpha) * mtp_tok_[t] + kTokAlpha * got : got;
        mtp_n_[t] += 1.0;
    }
}

bool DraftPolicy::trust(int t_mtp, int lookup_k, int match) const {
    if (lookup_k < 2 || match < kTrustMatch) return false;
    const int b = bucket(match);
    if (win_[b] < kTrustN || lookup_rate(match) < kTrustQ) return false;   // (measured, not the prior)
    return choose(t_mtp, lookup_k, match).lookup;
}

// ---- the cost-aware window

void DraftPolicy::set_context(long long pos) {
    int b = 0;
    while (b < kBands - 1 && pos >= kBandEdge[b]) ++b;
    if (b == band_) return;
    const auto measured = [&](int k) {
        for (int t = 1; t <= kMaxT; ++t)
            if (cost_n_[(size_t) k][t] > 0) return true;
        return false;
    };
    if (!measured(b))   // (the nearest band that has costs, the shorter first: each size as one round of it)
        for (int d = 1; d < kBands; ++d) {
            const int src = b - d >= 0 && measured(b - d) ? b - d : b + d < kBands && measured(b + d) ? b + d : -1;
            if (src < 0) continue;
            for (int t = 1; t <= kMaxT; ++t)
                if (cost_n_[(size_t) src][t] > 0) {
                    cost_[(size_t) b][t] = cost_[(size_t) src][t];
                    cost_n_[(size_t) b][t] = 1.0;
                    last_[(size_t) b][t] = rounds_;
                }
            if (renewal_.enabled && rb_[(size_t) src].s00 > 0.0 && rb_[(size_t) b].s00 <= 0.0) {
                const RBand& rs = rb_[(size_t) src];
                RBand& rd = rb_[(size_t) b];
                const double f = std::min(1.0, 2.0 / rs.s00);
                rd.s00 = rs.s00 * f;
                rd.s01 = rs.s01 * f;
                rd.s11 = rs.s11 * f;
                rd.sy0 = rs.sy0 * f;
                rd.sy1 = rs.sy1 * f;
                rd.lam_tok = rs.lam_tok;
                rd.lam_ms = rs.lam_ms;
                rd.lam_n = std::min(rs.lam_n, 4.0);
                rd.prompt_rounds = 0;
            }
            break;
        }
    band_ = b;
}

double DraftPolicy::accept_rate(int i, double conf) const {
    conf = unit(conf);
    const int p = std::clamp(i, 0, kOddsPos - 1), b = std::min((int) (conf * kOddsBins), kOddsBins - 1);
    if (renewal_.enabled) {
        if (!pool_ready_) return platt(conf, renewal_.platt_intercept, renewal_.platt_slope);
        const double u = conf * (double) kOddsBins - 0.5;
        double pp = 0.0;
        if (u <= 0.0) {
            pp = p_pool_[0];
        } else if (u >= (double) (kOddsBins - 1)) {
            pp = p_pool_[(size_t) (kOddsBins - 1)];
        } else {
            const int lo = (int) u;
            const double frac = u - (double) lo;
            pp = (1.0 - frac) * p_pool_[(size_t) lo] + frac * p_pool_[(size_t) (lo + 1)];
        }
        return (held_[(size_t) p][(size_t) b] + renewal_.prior_pos * pp) /
               (seen_[(size_t) p][(size_t) b] + renewal_.prior_pos);
    }
    return (held_[(size_t) p][(size_t) b] + kPriorN * conf) / (seen_[(size_t) p][(size_t) b] + kPriorN);
}

void DraftPolicy::chain(const float* conf, int n, double* q) const {
    double all = 1.0;
    for (int i = 0; i < n; ++i) q[i] = all *= accept_rate(i, conf[i]);
}

double DraftPolicy::tokens(const double* q, int k) {
    double e = 1.0;
    for (int i = 0; i < k; ++i) e += q[i];
    return e;
}

bool DraftPolicy::stale(int rows) const {
    const double lim = renewal_.enabled ? renewal_.stale_rounds : kStale;
    return cost_n_[(size_t) band_][rows] > 0 && rounds_ - last_[(size_t) band_][rows] > lim;
}

bool DraftPolicy::unsure(int rows) const {
    if (renewal_.enabled) return rb_[(size_t) band_].s00 < renewal_.probe_ridge_n;
    return cost_n_[(size_t) band_][rows] < kProbes || stale(rows);
}

double DraftPolicy::row_ms(int rows) const {
    rows = std::clamp(rows, 1, kMaxT);
    if (renewal_.enabled) return cost_ms(rows);
    double c = cost_ms(rows);
    // (fewer rows never cost more than a larger size measured lately: an old or unlucky estimate of a small window
    //  does not keep it out)
    for (int u = rows + 1; u <= kMaxT; ++u)
        if (cost_n_[(size_t) band_][u] > 0 && !stale(u)) c = std::min(c, cost_[(size_t) band_][u]);
    return c;
}

double DraftPolicy::sample_cap(int rows) const {
    const auto& c = cost_[(size_t) band_];
    const auto& cn = cost_n_[(size_t) band_];
    if (cn[rows] > 0) return kOutlier * c[rows];
    for (int u = rows + 1; u <= kMaxT; ++u)   // (a size not measured yet: twice a larger one's, else the shape's step up)
        if (cn[u] > 0) return kOutlier * c[u];
    for (int u = rows - 1; u >= 1; --u)
        if (cn[u] > 0) return kOutlier * c[u] * kShape[rows] / kShape[u];
    return std::numeric_limits<double>::infinity();
}

void DraftPolicy::plan(const double* const* q, const int* len, const int* cap, int n, int max_rows, int fixed_rows,
                       double fixed_tokens, int* rows) const {
    max_rows = std::min(max_rows, max_t_);
    std::vector<int> top((size_t) std::max(n, 0)), at((size_t) std::max(n, 0), 1);
    for (int i = 0; i < n; ++i) {
        top[(size_t) i] = std::max(0, std::min(len[i], cap[i] - 1));   // (the most drafts window i can take)
        rows[i] = 1;
    }
    const int base = fixed_rows + n;
    if (base >= max_rows) return;   // (no row left for a draft)
    // the drafts in the order they are likeliest to hold, across the windows (a window's chain only falls, so its
    // own order is kept): for every size of the step, its first drafts are the most tokens that size can commit
    double rc[kMaxT + 1];
    const bool ren = renewal_.enabled;
    if (ren) renewal_costs(band_, rc);
    const auto cost_of = [&](int r) { return ren ? rc[std::clamp(r, 1, kMaxT)] : row_ms(r); };
    const double lam = ren ? lambda() : 0.0;
    const bool use_lam = ren && lam > 0.0;
    const auto score = [&](double tks, int r) { return use_lam ? (tks - lam * cost_of(r)) : (tks / cost_of(r)); };
    std::vector<int> order;
    double tok = fixed_tokens + n, best_v = score(tok, base);
    int best_r = base;
    for (int r = base; r < max_rows;) {
        int bi = -1;
        double bq = -1.0;
        for (int i = 0; i < n; ++i)
            if (at[(size_t) i] - 1 < top[(size_t) i] && q[i][at[(size_t) i] - 1] > bq)
                bq = q[i][at[(size_t) i] - 1], bi = i;
        if (bi < 0) break;
        order.push_back(bi);
        ++at[(size_t) bi];
        tok += bq;
        const double v = score(tok, ++r);
        if (v > best_v) best_v = v, best_r = r;   // (the cost is not convex: every size is weighed)
    }
    const int planned = best_r - base;
    for (int j = 0; j < planned; ++j) ++rows[order[(size_t) j]];
    // a size not known well enough (fewer than kProbes rounds, or none for kStale): the smallest one past the plan is
    // tried, its rows the next drafts in that order, while each of them holds at least kTryOdds of the time - so a
    // cost measured once in a slow stretch, or only guessed, cannot keep a size out for good (the drafts are verified
    // either way: only this round's speed is at stake)
    std::vector<int> probe(rows, rows + n);
    for (int j = planned, r = best_r; j < (int) order.size(); ++j) {
        const int i = order[(size_t) j];
        const double qi = q[i][probe[(size_t) i] - 1];
        const int rn = r + 1;
        if (use_lam) {
            const double dc = std::max(0.0, cost_of(rn) - cost_of(r));
            const double thr = std::clamp(renewal_.probe_frac * lam * dc, 0.20, 0.85);
            if (qi < thr) break;
        } else if (qi < kTryOdds) {
            break;
        }
        ++probe[(size_t) i];
        r = rn;
        if (unsure(r)) {
            std::copy(probe.begin(), probe.end(), rows);
            return;
        }
    }
}

int DraftPolicy::window(const double* q, int n, int cap) const {
    int rows = 1;
    plan(&q, &n, &cap, 1, kMaxT, 0, 0.0, &rows);
    return rows;
}

void DraftPolicy::observe_cost(int rows, double ms, double committed_tokens) {
    rows = std::clamp(rows, 1, kMaxT);
    rounds_ += 1.0;
    if (!(ms > 0)) return;
    double& c = cost_[(size_t) band_][rows];
    double& cn = cost_n_[(size_t) band_][rows];
    if (renewal_.enabled) {
        if (!std::isfinite(ms)) return;
        RBand& rb = rb_[(size_t) band_];
        const double x = basis_x(rows, renewal_.basis_gamma);
        const bool had = rb.s00 > 0.0;
        double pred = ms;
        if (had) {
            double a = 1.0, b = renewal_.slope_prior;
            affine_fit(band_, a, b);
            pred = std::max(1e-6, a + b * x);
        }
        const double hi_mult = rb.prompt_rounds < 4 ? renewal_.outlier_warmup : renewal_.outlier;
        const double hi = had ? hi_mult * pred : std::numeric_limits<double>::infinity();
        const double lo = had ? pred / renewal_.outlier_lo : 0.0;
        const double w = had && (ms > hi || ms < lo) ? renewal_.outlier_w : 1.0;
        const double ms_c = std::clamp(ms, lo, hi);
        // Scale-invariant coupled affine ridge update (downweight leverage for rare T > 6 lookup windows).
        const double x_ref = std::max(1e-6, basis_x(6, renewal_.basis_gamma));
        const double xr = x / x_ref;
        const double wr = xr > 1.0 ? w / (xr * xr * xr) : w;
        const double rho = std::pow(renewal_.cost_rho, w);
        rb.s00 = rho * rb.s00 + wr;
        rb.s01 = rho * rb.s01 + wr * x;
        rb.s11 = rho * rb.s11 + wr * x * x;
        rb.sy0 = rho * rb.sy0 + wr * ms_c;
        rb.sy1 = rho * rb.sy1 + wr * x * ms_c;
        if (had) {
            double a_new = 1.0, b_new = renewal_.slope_prior;
            affine_fit(band_, a_new, b_new);
            const double aff_new = std::max(1e-6, a_new + b_new * x);
            const double rel = std::clamp((ms_c - aff_new) / aff_new, -renewal_.resid_clip, renewal_.resid_clip);
            if (stale(rows)) {
                rb.resid[rows] = rel;
                rb.rn[rows] = w;
            } else {
                const double ar = w * std::max(renewal_.resid_alpha, 1.0 / (rb.rn[rows] + w));
                rb.resid[rows] = rb.rn[rows] > 0.0 ? (1.0 - ar) * rb.resid[rows] + ar * rel : rel;
                rb.rn[rows] = std::min(rb.rn[rows] + w, 1.0 / renewal_.resid_alpha + 4.0);
            }
        }
        if (committed_tokens > 0.0 && std::isfinite(committed_tokens)) {
            const double al = w * std::max(renewal_.lam_alpha, 1.0 / (rb.lam_n + w));
            rb.lam_tok = rb.lam_n > 0.0 ? (1.0 - al) * rb.lam_tok + al * committed_tokens : committed_tokens;
            rb.lam_ms = rb.lam_n > 0.0 ? (1.0 - al) * rb.lam_ms + al * ms_c : ms_c;
            rb.lam_n = std::min(rb.lam_n + w, 1.0 / renewal_.lam_alpha + 4.0);
        }
        ++rb.prompt_rounds;
        const double a_c = w * std::max(kCostAlpha, 1.0 / (cn + w));
        c = cn > 0.0 ? (1.0 - a_c) * c + a_c * ms_c : ms_c;
        cn += w;
        last_[(size_t) band_][rows] = rounds_;
        return;
    }
    // a stall, a cold read: twice what the size is known to cost at most, as a quarter of a round
    const double cap = sample_cap(rows), w = ms > cap ? kOutlierW : 1.0;
    ms = std::min(ms, cap);
    if (stale(rows)) {   // measured again after a long stretch: this round, not the old figure
        c = ms;
        cn = kProbes;
    } else {
        const double a = w * std::max(kCostAlpha, 1.0 / (cn + w));   // (a running mean over the first rounds)
        c = cn > 0 ? (1.0 - a) * c + a * ms : ms;
        cn += w;
    }
    last_[(size_t) band_][rows] = rounds_;
}

void DraftPolicy::observe_drafts(const float* conf, int offered, int accepted) {
    // draft i was verified with every draft before it kept (i <= accepted); it held when i < accepted
    const double decay = renewal_.enabled ? renewal_.odds_decay : kOddsDecay;
    bool any = false;
    for (int i = 0; i < offered && i <= accepted; ++i) {
        const double c = unit(conf[i]);
        const size_t p = (size_t) std::min(i, kOddsPos - 1), b = (size_t) std::min((int) (c * kOddsBins), kOddsBins - 1);
        held_[p][b] = decay * held_[p][b] + (i < accepted ? 1.0 : 0.0);
        seen_[p][b] = decay * seen_[p][b] + 1.0;
        any = true;
    }
    if (renewal_.enabled && any) rebuild_pool();
}

std::string DraftPolicy::cost_text() const {
    static const char* const kName[kBands] = {"ctx<8K:", "ctx<64K:", "ctx>=64K:"};
    std::string s;
    char b[80];
    for (int k = 0; k < kBands; ++k) {
        double rc[kMaxT + 1];
        const bool ren = renewal_.enabled && rb_[(size_t) k].s00 > 0.0;
        if (ren) renewal_costs(k, rc);
        std::string row;
        for (int t = 1; t <= kMaxT; ++t)
            if (cost_n_[(size_t) k][t] > 0) {
                const double shown = ren ? rc[t] : cost_[(size_t) k][t];
                std::snprintf(b, sizeof b, " %d:%.1f(%.0f)", t, shown, cost_n_[(size_t) k][t]);
                row += b;
            }
        if (row.empty()) continue;
        if (ren) {
            double fa = 0.0, fb = 0.0;
            affine_fit(k, fa, fb);
            const RBand& rb = rb_[(size_t) k];
            const double lam = rb.lam_ms > 0.0 ? rb.lam_tok / rb.lam_ms : 0.0;
            std::snprintf(b, sizeof b, " [aff=%.1f+%.1fx lam=%.4f]", fa, fb, lam);
            row += b;
        }
        s += (s.empty() ? "" : " | ") + std::string(kName[k]) + row;
    }
    return s;
}

}  // namespace maya::spec
