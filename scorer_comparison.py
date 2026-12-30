"""Checks added for the AIMS 2027 version of
"Three Ways Classical Test Theory Can Mislead About LLM Judges".

Run `python scorer_comparison.py` from this directory. It reads judge_item_bank.csv and
sweep_grid.json, writes scorer_comparison.json and prints the values the paper quotes.

1. equivalence     closed form for KR-20 under independent errors, set against the published grid
2. scorers         five scorers on one bank: error-free, the LLM judge, two simulated scorers with
                   the judge's error rates (independent errors, blanket approval of 10.4%), and a
                   simulated scorer that approves 30% of responses wholesale
3. gate            every statistic among the responses that the judge's own pass mark accepts
4. published       two-way decomposition of the marginal reliabilities in Table 1 of
                   Choi et al. (2026), arXiv:2602.00521v2, and their change of rating scale
5. alarms          what verdicts alone can and cannot flag: beta-binomial goodness of fit, and
                   the error cap that a coefficient implies when errors are independent
"""
import json
import warnings

import numpy as np
import pandas as pd

from bank_stats import GOLD, JUDGE, load
from estimators import (bb_gof, classification_accuracy, cluster_bootstrap, kr20, livingston_lewis,
                        phi_lambda)

K, CUTS, REPS = 10, (4, 5, 6, 7), 2000


# 1. Equivalence ---------------------------------------------------------------------------
def kr20_closed_form(spread, fa, fr, mean=0.5):
    """Population KR-20 when presence rates are uniform with the given spread and errors are
    independent. Errors replace each presence rate p by fa + (1 - fa - fr) * p."""
    j = 1 - fa - fr
    m = fa + j * mean
    rho = j ** 2 * (spread ** 2 / 12) / (m * (1 - m))
    return K * rho / (1 + (K - 1) * rho)


def equivalence():
    g = json.load(open("sweep_grid.json"))
    sim, sd = np.array(g["kr20_mean"]), np.array(g["kr20_sd"])
    cf = np.array([[kr20_closed_form(s, e, e) for e in g["cols_judge_error"]]
                   for s in g["rows_bank_spread"]])
    run = g["measured_error_run"]
    cf_run = np.array([kr20_closed_form(s, run["judge_error"], run["judge_error"])
                       for s in run["bank_spread"]])
    return dict(closed_form=cf.tolist(), max_gap_grid=float(np.abs(sim - cf).max()),
                closed_form_measured=cf_run.tolist(),
                max_gap_measured=float(np.abs(np.array(run["kr20_mean"]) - cf_run).max()),
                spread_06_error_10=kr20_closed_form(0.6, 0.1, 0.1),
                spread_08_error_20=kr20_closed_form(0.8, 0.2, 0.2))


# 2. Four scorers on one bank --------------------------------------------------------------
def describe(Y, G):
    t, gt = Y.sum(1), G.sum(1)
    d = dict(false_accept=float(Y[G == 0].mean()), false_reject=float(1 - Y[G == 1].mean()),
             element_error=float((Y != G).mean()), kr20=float(kr20(Y)),
             r_gold=float(np.corrcoef(t, gt)[0, 1]))
    for c in CUTS:
        d[f"phi_{c}"] = phi_lambda(Y, c)
        d[f"ll_{c}"] = livingston_lewis(t, K, c)[1]
        d[f"gate_accuracy_{c}"] = classification_accuracy(t, gt, c)
    return d


def independent_errors(G, fa, fr, rng):
    u = rng.random(G.shape)
    return np.where(G == 0, (u < fa).astype(float), (u >= fr).astype(float))


def blanket_approval(G, fa, fr, rng):
    """A share fa of responses has every absent element accepted, so fa is also the expected
    false-accept rate. The rest are scored correctly apart from false rejects at rate fr."""
    waved = rng.random(len(G)) < fa
    Y = np.where(waved[:, None], 1.0, G)
    return np.where((G == 1) & (rng.random(G.shape) < fr), 0.0, Y)


def scorers(G, X):
    fa, fr = float(X[G == 0].mean()), float(1 - X[G == 1].mean())
    out = dict(error_free=describe(G, G), llm_judge=describe(X, G))
    for name, f, rate in (("independent_errors", independent_errors, fa),
                          ("blanket_approval", blanket_approval, fa),
                          ("blanket_approval_30", blanket_approval, 0.30)):
        rng = np.random.default_rng(0)
        r = pd.DataFrame([describe(f(G, rate, fr, rng), G) for _ in range(REPS)])
        out[name] = dict(mean=r.mean().to_dict(), sd=r.std(ddof=1).to_dict(),
                         share_above_error_free={k: float((r[k] > out["error_free"][k]).mean())
                                                 for k in r if k.split("_")[0] in ("kr20", "phi", "ll")},
                         share_above_llm_judge={k: float((r[k] > out["llm_judge"][k]).mean())
                                                for k in r})
    return out


def judge_minus_error_free(G, X, cl):
    out = {}
    for c in CUTS:
        for nm, f in (("phi", lambda M, c: phi_lambda(M, c)),
                      ("ll", lambda M, c: livingston_lewis(M.sum(1), K, c)[1])):
            b = cluster_bootstrap(lambda i, f=f, c=c: f(X[i], c) - f(G[i], c), cl, B=1000)
            out[f"{nm}_{c}"] = np.percentile(b, [2.5, 97.5]).tolist()
    return out


# 3. The judge's own gate ------------------------------------------------------------------
def gate(G, X, cl):
    t, out = X.sum(1), {}
    for c in (0,) + CUTS:
        m = t >= c
        out[c] = dict(n=int(m.sum()), sd_gold=float(G[m].sum(1).std(ddof=1)), kr20_judge=float(kr20(X[m])),
                      kr20_gold=float(kr20(G[m])), false_accept=float(X[m][G[m] == 0].mean()),
                      false_reject=float(1 - X[m][G[m] == 1].mean()))
    a, g5 = t >= 5, G.sum(1) >= 5
    out["decisions_cut5"] = dict(accepted=int(a.sum()), accepted_failing_gold=int((a & ~g5).sum()),
                                 rejected_passing_gold=int((~a & g5).sum()))
    pct = lambda f: np.percentile(cluster_bootstrap(f, cl), [2.5, 97.5]).tolist()

    def acc(i):
        return X[i][t[i] >= 5], G[i][t[i] >= 5]
    out["ci_cut5"] = dict(
        kr20_judge_all_minus_accepted=pct(lambda i: kr20(X[i]) - kr20(acc(i)[0])),
        kr20_gold_accepted=pct(lambda i: kr20(acc(i)[1])),
        kr20_judge_accepted=pct(lambda i: kr20(acc(i)[0])),
        false_accept_accepted=pct(lambda i: acc(i)[0][acc(i)[1] == 0].mean()),
        false_accept_accepted_minus_all=pct(
            lambda i: acc(i)[0][acc(i)[1] == 0].mean() - X[i][G[i] == 0].mean()))
    return out


# 4. Published reliabilities ---------------------------------------------------------------
JUDGES = ["Gemini 2.5 Flash", "GPT-4o", "GPT-4o-mini", "Qwen3-30b", "Qwen3-235b",
          "Llama-4-Maverick", "Llama-4-Scout"]
CHOI = {  # marginal reliability, Choi et al. (2026), Table 1, in the order of JUDGES
    ("SummEval", "Relevance"): [.91, .92, .93, .86, .89, .83, .92],
    ("SummEval", "Consistency"): [.55, .91, .88, .60, .66, .63, .78],
    ("SummEval", "Fluency"): [.89, .90, .89, .90, .91, .81, .92],
    ("SummEval", "Coherence"): [.89, .94, .92, .87, .92, .84, .88],
    ("TopicalChat", "Understandability"): [.39, .48, .49, .53, .34, .46, .43],
    ("TopicalChat", "Naturalness"): [.85, .57, .80, .87, .87, .71, .81],
    ("TopicalChat", "Coherence"): [.79, .84, .81, .85, .86, .81, .82],
    ("TopicalChat", "Engagingness"): [.78, .72, .79, .87, .86, .70, .80],
    ("TopicalChat", "Groundedness"): [.72, .71, .70, .73, .71, .71, .73],
    ("HelpSteer-2", "Helpfulness"): [.86, .84, .67, .72, .78, .64, .66],
    ("HelpSteer-2", "Correctness"): [.72, .76, .60, .68, .76, .54, .54],
    ("HelpSteer-2", "Coherence"): [.68, .67, .54, .58, .60, .40, .49],
    ("HelpSteer-2", "Complexity"): [.87, .89, .81, .88, .89, .77, .85],
    ("HelpSteer-2", "Verbosity"): [.87, .83, .74, .76, .76, .75, .83],
    ("VIEScore", "CIG-SC"): [.94, .93, .93, .94, .92, .90, .81],
    ("VIEScore", "CIG-PQ"): [.94, .96, .93, .94, .94, .92, .83],
    ("VIEScore", "MIE-SC"): [.94, .95, .94, .94, .95, .93, .87],
    ("VIEScore", "MIE-PQ"): [.92, .94, .93, .94, .90, .89, .80],
    ("VIEScore", "TIE-SC"): [.94, .94, .95, .93, .95, .93, .88],
    ("VIEScore", "TIE-PQ"): [.93, .92, .93, .92, .91, .90, .80],
}


CHOI_SCALE = {  # TopicalChat, original 3-point scale and 5-point scale (their "Likert 5" rows)
    "Naturalness": ([.85, .57, .80, .87, .87, .71, .81], [.93, .95, .91, .92, .94, .94, .92]),
    "Coherence": ([.79, .84, .81, .85, .86, .81, .82], [.90, .91, .95, .93, .93, .92, .92]),
    "Engagingness": ([.78, .72, .79, .87, .86, .70, .80], [.92, .91, .93, .94, .94, .94, .91]),
}


def shares(A):
    gm = A.mean()
    total = ((A - gm) ** 2).sum()
    rows = A.shape[1] * ((A.mean(1) - gm) ** 2).sum() / total
    cols = A.shape[0] * ((A.mean(0) - gm) ** 2).sum() / total
    return dict(material=float(rows), judge=float(cols), interaction=float(1 - rows - cols))


def published():
    A = np.array(list(CHOI.values()))
    text = np.array([k[0] != "VIEScore" for k in CHOI])
    coh = {k[0]: [min(v), max(v)] for k, v in CHOI.items() if k[1] == "Coherence"}
    bench = np.array([k[0] for k in CHOI])
    gm, total = A.mean(), ((A - A.mean()) ** 2).sum()
    between = sum((bench == b).sum() * A.shape[1] * (A[bench == b].mean() - gm) ** 2
                  for b in np.unique(bench)) / total
    three, five = (np.array([v[i] for v in CHOI_SCALE.values()]) for i in (0, 1))
    return dict(all_20_rows=shares(A), text_14_rows=shares(A[text]), coherence_range=coh,
                between_benchmarks=float(between),
                criteria_within_benchmark=float(shares(A)["material"] - between),
                scale=dict(mean_3_point=float(three.mean()), mean_5_point=float(five.mean()),
                           cells=int(three.size), cells_rising=int((five > three).sum())),
                rows_at_or_above_07_per_judge=dict(zip(JUDGES, (A >= .7).sum(0).tolist())),
                judge_means=dict(zip(JUDGES, A.mean(0).round(3).tolist())),
                row_mean_range=[float(A.mean(1).min()), float(A.mean(1).max())])


# 5. Alarms and caps -----------------------------------------------------------------------
def error_cap(k):
    """Largest symmetric independent error rate compatible with a population KR-20 of k, for
    any distribution of presence rates: rho <= (1 - 2e)^2."""
    rho = k / (K - (K - 1) * k)
    return float((1 - np.sqrt(rho)) / 2)


def alarms(G, X, reps=400):
    fa, fr = float(X[G == 0].mean()), float(1 - X[G == 1].mean())
    p = lambda Y: bb_gof(Y.sum(1).astype(int), K)[2]
    out = dict(fit_p_error_free=p(G), fit_p_llm_judge=p(X), full_marks_error_free=int((G.sum(1) == K).sum()),
               full_marks_llm_judge=int((X.sum(1) == K).sum()),
               error_cap={k: error_cap(k) for k in (0.9, 0.95, float(kr20(X)))})
    for name, f, rate in (("independent_errors", independent_errors, fa),
                          ("blanket_approval", blanket_approval, fa),
                          ("blanket_approval_30", blanket_approval, 0.30)):
        rng = np.random.default_rng(0)
        Y = [f(G, rate, fr, rng) for _ in range(reps)]
        out[name] = dict(share_rejected_05=float(np.mean([p(y) < .05 for y in Y])),
                         mean_full_marks=float(np.mean([(y.sum(1) == K).sum() for y in Y])))
    out["blanket_sweep"] = {}
    for rate in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        rng = np.random.default_rng(0)
        Y = [blanket_approval(G, rate, fr, rng) for _ in range(reps)]
        k = float(np.mean([kr20(y) for y in Y]))
        out["blanket_sweep"][rate] = dict(kr20=k, element_error=float(np.mean([(y != G).mean() for y in Y])),
                                          cap_if_independent=error_cap(k))
    return out


def kr20_within_questions(M, cl):
    """KR-20 from variances pooled within question clusters."""
    qs, n = np.unique(cl), len(M)
    ss = lambda v: sum(((v[cl == c] - v[cl == c].mean(0)) ** 2).sum(0) for c in qs) / (n - len(qs))
    return float(K / (K - 1) * (1 - ss(M).sum() / ss(M.sum(1))))


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    d, parsed = load()
    s = d[parsed].reset_index(drop=True)
    G, X, cl = s[GOLD].to_numpy(float), s[JUDGE].to_numpy(float), s["question_id"].to_numpy()
    out = dict(equivalence=equivalence(), scorers=scorers(G, X),
               judge_minus_error_free_ci=judge_minus_error_free(G, X, cl),
               gate=gate(G, X, cl), published=published(), alarms=alarms(G, X),
               kr20_within_questions=dict(judge=kr20_within_questions(X, cl),
                                          error_free=kr20_within_questions(G, cl)))
    with open("scorer_comparison.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
