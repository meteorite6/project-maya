// include/maya/spec/draft_policy.hpp - per verify round: the MTP's window, or a lookup (suffix) window?
//
// The suffix drafter (prompt lookup) proposes the tokens that followed an earlier repeat of the context. Taken
// whenever it proposes more than the MTP, it lost 2-8% on ordinary text: a long lookup window costs much more to
// verify than the MTP's usual 3-4 tokens, and it is only worth that when enough of it is accepted. llama.cpp's
// lookup decoding answers the same problem with confidence thresholds on its n-gram statistics; here the policy
// learns both sides online and compares expected committed tokens per millisecond:
//
//   MTP     E = the mean tokens a window of that size has committed (EMA), at the measured cost of that size
//   lookup  E(k) = 1 + q + q^2 + ... + q^k for k <= the proposal, q = the acceptance rate of lookup drafts whose
//           match was about as long (4 buckets of match length, decayed counts), at the measured cost of k + 1
//
// and takes the lookup window only when its best E/cost beats the MTP's by `margin`. Costs are the measured round
// times per window size (EMA; sizes not seen yet are scaled from seen ones by a prior shape), so the policy adapts
// to the machine and the context length. It only chooses which drafts to verify: the output is unchanged.
//
// THE COST-AWARE WINDOW (maya-ds4's DS4_DRAFT_COST=1) sizes a block drafter's window (DSpark: its drafts all at
// once, each with a confidence) the same way. Verified up to draft k, a window of k + 1 rows commits
//
//   E(k) = 1 + q_0 + q_1 + ... + q_(k-1),   q_i = a_0 a_1 ... a_i   (the chance drafts 0..i all hold)
//
// tokens on average, a_i = draft i's confidence moved towards what drafts of about that confidence at that position
// did (accept_rate). The window is the k with the best E(k) / cost(k + 1); in a step that verifies other windows
// beside it, the step's tokens in all over the step's cost by its rows in all (plan), so one request's extra rows are
// charged for the time they add to every other request in the step. Its costs are kept apart by context length
// (set_context: a row's attention costs more at 50K than at 1K); a round time far above what its size is known to
// cost (a stall, a cold read) counts as twice that at most, and as a quarter of a round; a size not measured enough,
// or not for a long stretch, is tried when its drafts are likely to hold. The lookup's calls above never touch any of it (band 0, as before).
#pragma once

#include <array>
#include <string>

namespace maya::spec {

class DraftPolicy {
public:
    static constexpr int kMaxT = 16;   // (maya-ds4's verify windows; the GLM paths pass 8 at most)
    static constexpr int kBuckets = 4;
    static constexpr int kBands = 3;   // the cost-aware window's context bands (< 8K, < 64K, longer)

    /// Opt-in renewal-reward mode (maya-ds4's DS4_DRAFT_COST=2). Off by default so DraftPolicy(max_t) stays bit-for-bit
    /// identical to DS4_DRAFT_COST=1 and the lookup policy shared with mm3 / generate.
    struct RenewalCfg {
        bool enabled = false;
        double cost_rho = 0.92;      // per-round forgetting factor for coupled affine ridge stats
        double basis_gamma = 0.85;   // concave coupon-collector exponent: x_t = (t > 1) ? pow(t - 1, gamma) : 0
        double slope_prior = 0.22;   // prior ratio b / a on x_t (post-R9b overlap)
        double slope_kappa = 1.0;    // scale-invariant ridge penalty kappa * (b - slope_prior * a)^2
        double resid_alpha = 0.08;   // EMA step for per-size relative residual around the affine curve
        double resid_prior = 12.0;   // shrinkage pseudo-count pulling per-size residual toward 0
        double resid_clip = 0.25;    // clamp relative residual to [-resid_clip, +resid_clip]
        double outlier = 1.6;        // steady upper cap (x predicted affine cost)
        double outlier_warmup = 2.0; // upper cap during the first 4 rounds after on_prompt()
        double outlier_lo = 2.0;     // lower clamp (predicted affine cost / outlier_lo)
        double outlier_w = 0.25;     // sample weight when clamped
        double prompt_keep = 0.20;   // on_prompt(): retained fraction of ridge / residual / lambda weight
        double prompt_ridge_cap = 1.5; // on_prompt(): cap effective ridge sample weight s00
        double prompt_lam_cap = 2.0;   // on_prompt(): cap effective throughput sample weight lam_n
        double lam_prior = 0.030;      // on_prompt(): shrink lambda halfway toward this tok/ms prior
        double lam_alpha = 0.05;     // steady EMA step for ratio-of-EMAs throughput lambda = E[tok] / E[ms]
        double odds_decay = 0.985;   // per-cell decay for the acceptance table
        double platt_intercept = 0.0;// prior calibration sigmoid(intercept + slope * logit(c)) (0, 1 = identity)
        double platt_slope = 1.0;
        double prior_pool = 2.0;     // pseudo-count anchoring pooled PAVA bins to their midpoints
        double prior_pos = 6.0;      // pseudo-count shrinking (pos, bin) toward the pooled PAVA curve
        double probe_frac = 0.70;    // probe an unsure larger size when q >= probe_frac * lambda * dC
        double probe_ridge_n = 4.0;  // gate exploratory probing on coupled ridge weight s00 < probe_ridge_n
        double stale_rounds = 64.0;  // rounds without a sample after which a size's residual is ignored
        int warmup_rounds = 6;       // rounds of myopic ratio before Dinkelbach lambda activates
    };

    explicit DraftPolicy(int max_t, double margin = 0.03);
    void set_renewal(const RenewalCfg& cfg);
    bool renewal() const { return renewal_.enabled; }
    /// Soft-decay coupled cost, residual, and throughput weights at a new request / prompt boundary (renewal mode only).
    void on_prompt();
    /// Current long-run throughput estimate E[tok] / E[ms] in the active band (0 until warmed up or renewal off).
    double lambda() const;

    struct Pick {
        bool lookup = false;
        int t = 1;                      // window size (1 + drafts)
    };
    /// `t_mtp`: the MTP's window; `lookup_k`: the lookup proposal's length (0 = none); `match`: its match length.
    Pick choose(int t_mtp, int lookup_k, int match) const;
    /// After the round: the window it used, the drafts accepted, and the round's time (verify + commit + draft).
    void observe(bool lookup, int t, int accepted, int match, double round_ms);
    /// A lookup proposal trusted enough to be verified alone, the drafter not run for the round (its draft time
    /// saved; the drafter's context still follows every verified token): its match is kTrustMatch tokens or longer,
    /// lookup windows of that match length were measured (kTrustN, decayed) with their drafts holding at kTrustQ or
    /// more, and choose() takes it over the drafter's window of t_mtp tokens.  The window is choose()'s.
    bool trust(int t_mtp, int lookup_k, int match) const;
    static constexpr int kTrustMatch = 12;
    static constexpr double kTrustQ = 0.9, kTrustN = 4.0;

    double lookup_rate(int match) const;   // current q for a match length
    double cost_ms(int t) const;           // measured or scaled round time of a window of t tokens (this band's)

    // ---- the cost-aware window (above)
    /// The next rounds' context length (the longest of a step's conversations): its band's costs from here. A band
    /// with nothing measured yet starts from the nearest one that has (each size worth one round).
    void set_context(long long pos);
    /// The chance draft i (0-based), of confidence `conf`, holds when the drafts before it did: the confidence, moved
    /// towards what drafts at that position and of about that confidence did (the confidence counts as 4 of them).
    double accept_rate(int i, double conf) const;
    /// q[i] = the chance drafts 0..i all hold, for n drafts of these confidences.
    void chain(const float* conf, int n, double* q) const;
    /// E(k): the tokens a window of k drafts commits on average (1 + q[0] + .. + q[k - 1]).
    static double tokens(const double* q, int k);
    /// One window: its rows (1 + drafts), at most `cap` rows and n + 1, for drafts whose chain is q[0..n).
    int window(const double* q, int n, int cap) const;
    /// Several windows in one step (--parallel): rows[i] = 1 + window i's drafts (at most cap[i] rows and len[i]
    /// drafts), for the most tokens a millisecond in all at this policy's cost by the step's rows; `fixed_rows` rows
    /// that commit `fixed_tokens` go beside them (requests that do not draft, or keep their own cut); at most
    /// `max_rows` in all. The drafts go in the order they are likeliest to hold, across the windows, up to the step
    /// size that pays best. q[i]: window i's chain.
    void plan(const double* const* q, const int* len, const int* cap, int n, int max_rows, int fixed_rows,
              double fixed_tokens, int* rows) const;
    /// After a round or step of the cost-aware window: its rows in all and its time (the drafting included).
    /// `committed_tokens` (> 0): tokens committed in that round/step (updates renewal-reward lambda when enabled).
    void observe_cost(int rows, double ms, double committed_tokens = 0.0);
    /// After a block drafter's window: its drafts' confidences, how many were verified, how many held.
    void observe_drafts(const float* conf, int offered, int accepted);
    /// The measured cost of every size, by band: "ctx<8K: 1:41.8(12) 2:44.0(30) ..." (the log's line; empty: none).
    std::string cost_text() const;

private:
    static int bucket(int match);
    double mtp_tokens(int t) const;
    double row_ms(int rows) const;     // the cost-aware window's cost of a size (never above a larger fresh one's)
    double sample_cap(int rows) const; // a round time counts as this at most (twice what the size is known to cost)
    bool stale(int rows) const;        // measured, but not for kStale rounds
    bool unsure(int rows) const;       // fewer than kProbes rounds, or stale

    static constexpr int kOddsPos = 8, kOddsBins = 10;   // accept_rate's table: draft position x confidence tenth

    struct RBand {
        double s00 = 0.0, s01 = 0.0, s11 = 0.0, sy0 = 0.0, sy1 = 0.0;   // discounted ridge stats on (1, kShape[t]-1)
        double lam_tok = 0.0, lam_ms = 0.0, lam_n = 0.0;                // ratio-of-EMAs throughput estimate
        int prompt_rounds = 0;                                          // rounds observed since last on_prompt()
        std::array<double, kMaxT + 1> resid{}, rn{};                    // relative residual & weight per size
    };
    void affine_fit(int band, double& a, double& b) const;
    void renewal_costs(int band, double out[kMaxT + 1]) const;
    void rebuild_pool();

    int max_t_;
    double margin_;
    RenewalCfg renewal_{};
    int band_ = 0;                                         // (0 unless set_context moved it)
    double rounds_ = 0;                                    // observe_cost() calls so far
    std::array<std::array<double, kMaxT + 1>, kBands> cost_{}, cost_n_{};   // round ms by band and window size
    std::array<std::array<double, kMaxT + 1>, kBands> last_{};              // the round each size was last measured
    std::array<RBand, kBands> rb_{};
    std::array<double, kMaxT + 1> mtp_tok_{}, mtp_n_{};    // tokens committed by MTP windows of that size
    std::array<double, kBuckets> ok_{}, bad_{};            // lookup drafts accepted / windows cut short, decayed
    std::array<double, kBuckets> win_{};                   // lookup windows, decayed (trust())
    std::array<std::array<double, kOddsBins>, kOddsPos> held_{}, seen_{};   // block drafts held / verified, decayed
    std::array<double, kOddsBins> p_pool_{};
    bool pool_ready_ = false;
};

}  // namespace maya::spec
