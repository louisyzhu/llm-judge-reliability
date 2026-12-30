"""Every quantity measured on the real bank in
"Three Ways Classical Test Theory Can Mislead About LLM Judges".

Run `python bank_stats.py` from this directory. It reads judge_item_bank.csv,
writes bank_stats.json and prints the values the paper quotes. Bootstrap
intervals resample the 13 scored question clusters (B = 2000, seed 0), and the two
independence checks also use seed 0, so re-running reproduces the output.
"""
import json
import re
import warnings
import numpy as np
import pandas as pd
from estimators import (kr20, kr21, intra_item_rho, bb_mle, bb_gof, livingston_lewis,
                        phi_lambda, variance_components, classification_accuracy,
                        cluster_bootstrap)

K = 10
CUTS = (4, 5, 6, 7)
GOLD = [f"gold_e{j}" for j in range(1, K + 1)]
JUDGE = [f"judge_e{j}" for j in range(1, K + 1)]


def load(path="judge_item_bank.csv"):
    d = pd.read_csv(path)
    parsed = d[JUDGE].notna().all(axis=1)
    return d, parsed


def implied_reliability(a, b, K=K):
    """Reliability implied by a fitted beta-binomial, K / (alpha + beta + K)."""
    return K / (a + b + K)


def ci(boot):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [float(lo), float(hi)]


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    d, parsed = load()
    s = d[parsed].reset_index(drop=True)
    G = s[GOLD].to_numpy(float)
    J = s[JUDGE].to_numpy(float)
    gt, jt = G.sum(axis=1), J.sum(axis=1)
    cl = s["question_id"].to_numpy()
    gt_all = d[GOLD].to_numpy(float).sum(axis=1)
    out = {}

    # bank and exclusions
    out["items_total"] = int(len(d))
    out["items_scored"] = int(parsed.sum())
    out["items_unparsed"] = int((~parsed).sum())
    out["unparsed_by_question"] = {int(k): int(v) for k, v in
                                   d[~parsed].groupby("question_id").size().items()}
    out["question_clusters_scored"] = int(len(np.unique(cl)))
    out["gold_total_mean_sd_all"] = [float(gt_all.mean()), float(gt_all.std(ddof=1))]
    out["gold_total_mean_sd_scored"] = [float(gt.mean()), float(gt.std(ddof=1))]
    out["gold_total_counts_all"] = np.bincount(gt_all.astype(int), minlength=K + 1).tolist()
    out["gold_total_counts_scored"] = np.bincount(gt.astype(int), minlength=K + 1).tolist()
    out["judge_total_counts_scored"] = np.bincount(jt.astype(int), minlength=K + 1).tolist()

    # judge accuracy against gold
    E = (J != G)
    out["per_element_error"] = float(E.mean())
    out["false_accept_rate"] = float(J[G == 0].mean())
    out["false_reject_rate"] = float(1 - J[G == 1].mean())
    out["leniency_elements"] = float((jt - gt).mean())
    out["r_judge_gold"] = float(np.corrcoef(jt, gt)[0, 1])
    out["error_by_element"] = E.mean(axis=0).tolist()
    out["gold_rate_by_element"] = G.mean(axis=0).tolist()
    out["element1_share_of_error"] = float(E[:, 0].sum() / E.sum())

    def rows(idx):
        return G[idx], J[idx]
    b_fa = cluster_bootstrap(lambda i: rows(i)[1][rows(i)[0] == 0].mean(), cl)
    b_fr = cluster_bootstrap(lambda i: 1 - rows(i)[1][rows(i)[0] == 1].mean(), cl)
    b_err = cluster_bootstrap(lambda i: (J[i] != G[i]).mean(), cl)
    b_e1 = cluster_bootstrap(lambda i: (J[i, 0] != G[i, 0]).mean(), cl)
    out["false_accept_ci"] = ci(b_fa)
    out["false_reject_ci"] = ci(b_fr)
    out["per_element_error_ci"] = ci(b_err)
    out["element1_error_ci"] = ci(b_e1)

    # KR-20 on judge and gold (Section 5.1)
    out["kr20_judge"] = float(kr20(J))
    out["kr20_gold"] = float(kr20(G))
    out["kr20_diff"] = out["kr20_judge"] - out["kr20_gold"]
    out["kr20_diff_ci"] = ci(cluster_bootstrap(lambda i: kr20(J[i]) - kr20(G[i]), cl))
    out["kr21_judge"] = float(kr21(jt, K))
    out["kr21_gold"] = float(kr21(gt, K))
    out["kr20_gold_all_210"] = float(kr20(d[GOLD].to_numpy(float)))
    rho_g = intra_item_rho(G)
    out["inter_element_corr_gold"] = rho_g
    out["inter_element_corr_judge"] = intra_item_rho(J)
    out["error_phi"] = intra_item_rho(E.astype(float))
    out["standardised_alpha_from_gold_corr"] = K * rho_g / (1 + (K - 1) * rho_g)

    # beta-binomial fits
    chi2, df, p, (a, b) = bb_gof(jt, K)
    out["bb_judge"] = dict(alpha=a, beta=b, chi2=chi2, df=df, p=p,
                           implied_reliability=implied_reliability(a, b))
    chi2g, dfg, pg, (ag, bg) = bb_gof(gt, K)
    out["bb_gold"] = dict(alpha=ag, beta=bg, chi2=chi2g, df=dfg, p=pg,
                          implied_reliability=implied_reliability(ag, bg))

    # Sections 5.2 and 5.3: accuracy against gold, Phi(lambda), Livingston-Lewis on judge and gold totals
    per_cut = {}
    for c in CUTS:
        dc_j, ll_j = livingston_lewis(jt, K, c)
        dc_g, ll_g = livingston_lewis(gt, K, c)
        acc = classification_accuracy(jt, gt, c)
        per_cut[c] = dict(
            accuracy_vs_gold=acc,
            phi_judge=phi_lambda(J, c), phi_gold=phi_lambda(G, c),
            ll_ca_judge=ll_j, ll_dc_judge=dc_j,
            ll_ca_gold=ll_g, ll_dc_gold=dc_g,
            accuracy_minus_ll_judge=acc - ll_j,
            error_free_shortfall=1 - ll_g,
            phi_gap=acc - phi_lambda(J, c))
    out["per_cut"] = per_cut
    # pooled p x I variance components, element positions as items (Appendix A.3)
    for name, M in (("gold", G), ("judge", J)):
        s2p, s2i, s2pi = variance_components(M)
        out[f"variance_components_{name}"] = dict(s2_p=s2p, s2_i=s2i, s2_pi=s2pi)

    # accuracy against gold with cluster intervals
    for c in CUTS:
        b = cluster_bootstrap(lambda i, c=c: float(np.mean((jt[i] >= c) == (gt[i] >= c))), cl)
        per_cut[c]["accuracy_ci"] = ci(b)

    # structure of the judge's errors (Section 3, Appendix A.2)
    counts = E.sum(axis=1).astype(float)
    exp_mean = (G == 0) * out["false_accept_rate"] + (G == 1) * out["false_reject_rate"]
    exp_var = float((exp_mean * (1 - exp_mean)).sum(axis=1).mean() + exp_mean.sum(axis=1).var(ddof=1))
    out["error_count_variance_observed"] = float(counts.var(ddof=1))
    out["error_count_variance_independent"] = exp_var
    by_q = pd.Series(counts).groupby(cl).sum().sort_values(ascending=False)
    out["errors_total"] = int(counts.sum())
    out["errors_by_question"] = {int(k): int(v) for k, v in by_q.items()}
    out["errors_top3_questions"] = int(by_q.head(3).sum())
    lines = pd.DataFrame(E.astype(float)).groupby(cl).sum().stack()
    lines = lines[lines > 0].sort_values(ascending=False)
    out["error_lines_nonzero"] = int(len(lines))
    out["error_lines_total"] = int(len(np.unique(cl)) * K)
    out["errors_top5_lines"] = int(lines.head(5).sum())
    out["element1_errors"] = int(E[:, 0].sum())
    out["element1_questions_with_errors"] = int((pd.Series(E[:, 0]).groupby(cl).sum() > 0).sum())
    rng = np.random.default_rng(0)
    sims = []
    for _ in range(2000):
        u = rng.random(G.shape)
        Jsim = np.where(G == 0, (u < out["false_accept_rate"]).astype(float),
                        (u >= out["false_reject_rate"]).astype(float))
        sims.append(kr20(Jsim))
    sims = np.array(sims)
    out["kr20_independent_errors"] = dict(mean=float(sims.mean()), sd=float(sims.std(ddof=1)),
                                          share_at_or_above_observed=float((sims >= out["kr20_judge"]).mean()))

    # independence at each checklist line's own rates (question x element)
    fa_line = np.zeros_like(G); fr_line = np.zeros_like(G)
    for q in np.unique(cl):
        m = cl == q
        for j in range(K):
            g, x = G[m, j], J[m, j]
            fa_line[m, j] = x[g == 0].mean() if (g == 0).any() else 0.0
            fr_line[m, j] = 1 - x[g == 1].mean() if (g == 1).any() else 0.0
    rng = np.random.default_rng(0)
    sims_line = []
    for _ in range(2000):
        u = rng.random(G.shape)
        Jsim = np.where(G == 0, (u < fa_line).astype(float), (u >= fr_line).astype(float))
        sims_line.append(kr20(Jsim))
    sims_line = np.array(sims_line)
    out["kr20_independent_line_rates"] = dict(mean=float(sims_line.mean()), sd=float(sims_line.std(ddof=1)),
                                              share_at_or_above_observed=float((sims_line >= out["kr20_judge"]).mean()))
    pe = np.where(G == 0, fa_line, fr_line)
    out["error_count_variance_line_rates"] = float((pe * (1 - pe)).sum(axis=1).mean() + pe.sum(axis=1).var(ddof=1))

    # independence at each question's own rates
    fa_q = np.zeros_like(G); fr_q = np.zeros_like(G)
    for q in np.unique(cl):
        m = cl == q
        g, x = G[m], J[m]
        fa_q[m] = x[g == 0].mean() if (g == 0).any() else 0.0
        fr_q[m] = 1 - x[g == 1].mean() if (g == 1).any() else 0.0
    rng = np.random.default_rng(0)
    sims_q = []
    for _ in range(2000):
        u = rng.random(G.shape)
        sims_q.append(kr20(np.where(G == 0, (u < fa_q).astype(float), (u >= fr_q).astype(float))))
    sims_q = np.array(sims_q)
    out["kr20_independent_question_rates"] = dict(mean=float(sims_q.mean()), sd=float(sims_q.std(ddof=1)),
                                                  share_at_or_above_observed=float((sims_q >= out["kr20_judge"]).mean()))

    # how much the bank's surface reveals (Appendix A.2)
    n_sent = d["answer"].apply(lambda t: len([x for x in re.split(r"(?<=[.!?])\s+", t) if x.strip()]))
    out["r_sentence_count_gold"] = float(np.corrcoef(n_sent, gt_all)[0, 1])
    out["r_char_count_gold"] = float(np.corrcoef(d["answer"].str.len(), gt_all)[0, 1])

    # parse-failure sensitivity (Appendix A.1)
    n_err = int(E.sum())
    out["per_element_error_unparsed_as_errors"] = (n_err + out["items_unparsed"] * K) / (len(d) * K)
    jt_all = np.full(len(d), np.nan)
    jt_all[parsed.to_numpy()] = jt
    sens = {}
    for c in CUTS:
        truth = gt_all >= c
        closed = np.where(np.isnan(jt_all), False, jt_all >= c)
        opened = np.where(np.isnan(jt_all), True, jt_all >= c)
        scored_correct = np.sum((jt >= c) == (gt >= c))
        sens[c] = dict(unparsed_as_fail=float(np.mean(closed == truth)),
                       unparsed_as_pass=float(np.mean(opened == truth)),
                       unparsed_as_error=float(scored_correct / len(d)))
    out["gate_accuracy_all_210"] = sens

    print(f"accuracy CIs: " + ", ".join(f"cut {c} {v['accuracy_vs_gold']:.3f} [{v['accuracy_ci'][0]:.3f}, {v['accuracy_ci'][1]:.3f}]" for c, v in per_cut.items()))
    print(f"error counts per response: variance {out['error_count_variance_observed']:.3f} observed, "
          f"{out['error_count_variance_independent']:.3f} under independence; errors {out['errors_total']}, "
          f"top three questions {out['errors_top3_questions']}; lines with errors {out['error_lines_nonzero']} of "
          f"{out['error_lines_total']}, top five lines {out['errors_top5_lines']}; element 1 errors "
          f"{out['element1_errors']} in {out['element1_questions_with_errors']} questions")
    ki = out["kr20_independent_errors"]
    print(f"KR-20 under independent errors at the measured rates: mean {ki['mean']:.3f} sd {ki['sd']:.3f}, "
          f"share at or above observed {ki['share_at_or_above_observed']:.3f}")
    kl = out["kr20_independent_line_rates"]
    print(f"KR-20 under independent errors at each line's own rates: mean {kl['mean']:.3f} sd {kl['sd']:.3f}, "
          f"share at or above observed {kl['share_at_or_above_observed']:.3f}; error-count variance expected "
          f"{out['error_count_variance_line_rates']:.3f}")
    kq = out["kr20_independent_question_rates"]
    print(f"KR-20 under independent errors at each question's own rates: mean {kq['mean']:.3f} sd {kq['sd']:.3f}, "
          f"share at or above observed {kq['share_at_or_above_observed']:.3f}")
    print(f"r(sentence count, gold) {out['r_sentence_count_gold']:.3f}; r(characters, gold) {out['r_char_count_gold']:.3f}")
    with open("bank_stats.json", "w") as f:
        json.dump(out, f, indent=1)

    r3 = lambda x: round(float(x), 3)
    print(f"items scored {out['items_scored']} of {out['items_total']}; unparsed by question "
          f"{out['unparsed_by_question']}; clusters {out['question_clusters_scored']}")
    print(f"gold totals: all 210 mean/SD {r3(gt_all.mean())}/{r3(gt_all.std(ddof=1))}, "
          f"scored mean/SD {r3(gt.mean())}/{r3(gt.std(ddof=1))}; at 10: all "
          f"{out['gold_total_counts_all'][10]}, scored {out['gold_total_counts_scored'][10]}; "
          f"at 0: all {out['gold_total_counts_all'][0]}, scored {out['gold_total_counts_scored'][0]}")
    print(f"KR-20 judge {out['kr20_judge']:.4f} gold {out['kr20_gold']:.4f} diff "
          f"{out['kr20_diff']:+.4f} CI [{out['kr20_diff_ci'][0]:+.3f}, {out['kr20_diff_ci'][1]:+.3f}]")
    print(f"inter-element corr gold {rho_g:.4f}; standardised form {out['standardised_alpha_from_gold_corr']:.3f}; "
          f"error phi {out['error_phi']:.4f}")
    print(f"error {out['per_element_error']:.4f} CI {np.round(out['per_element_error_ci'], 3).tolist()}; "
          f"FA {out['false_accept_rate']:.4f} CI {np.round(out['false_accept_ci'], 3).tolist()}; "
          f"FR {out['false_reject_rate']:.4f} CI {np.round(out['false_reject_ci'], 3).tolist()}; "
          f"element 1 {out['error_by_element'][0]:.3f} CI {np.round(out['element1_error_ci'], 3).tolist()}")
    print(f"r {out['r_judge_gold']:.3f}; leniency {out['leniency_elements']:+.3f}")
    bj, bg = out["bb_judge"], out["bb_gold"]
    print(f"beta-binomial judge Beta({bj['alpha']:.3f}, {bj['beta']:.3f}) chi2 {bj['chi2']:.2f} df {bj['df']} "
          f"p {bj['p']:.3f} implied reliability {bj['implied_reliability']:.4f}; gold Beta({bg['alpha']:.3f}, "
          f"{bg['beta']:.3f}) implied {bg['implied_reliability']:.4f}")
    for name in ("gold", "judge"):
        vc = out[f"variance_components_{name}"]
        print(f"variance components {name}: s2_p {vc['s2_p']:.4f} s2_i {vc['s2_i']:.5f} s2_pi {vc['s2_pi']:.4f}")
    for c, v in per_cut.items():
        print(f"cut {c}: acc {v['accuracy_vs_gold']:.3f} | Phi {v['phi_judge']:.3f} (gold {v['phi_gold']:.3f}) | "
              f"LL CA judge {v['ll_ca_judge']:.3f} gold {v['ll_ca_gold']:.3f} | LL DC judge {v['ll_dc_judge']:.3f} "
              f"gold {v['ll_dc_gold']:.3f} | acc-LL {v['accuracy_minus_ll_judge']:.3f} | "
              f"error-free shortfall {v['error_free_shortfall']:.3f}")
    print(f"unparsed counted as errors: per-element error {out['per_element_error_unparsed_as_errors']:.4f}")
    for c, v in sens.items():
        print(f"cut {c}: gate accuracy over 210 with unparsed as fail {v['unparsed_as_fail']:.3f}, as pass "
              f"{v['unparsed_as_pass']:.3f}, as error {v['unparsed_as_error']:.3f}")


if __name__ == "__main__":
    main()
