"""How much do the results depend on the gold labels?

A gold label records whether we inserted the sentence for an element. In some answers another
sentence already implies the missing claim, so a judge that accepts the element may be right.
This script marks such elements as present under two readings and recomputes the main results.

strict    four elements whose claim follows directly from another sentence
generous  the strict cases and twelve further elements for which one could argue the same

The lists below were compiled by comparing the 84 false accepts with the other sentences of the
same answers. They have not been checked by an independent reader. A rule applies to every answer
to the question that lacks the element and contains the sentence, whatever the judge decided,
unless the answer also states the opposite.

Usage: python label_sensitivity.py
Writes label_sensitivity.json (results) and label_sensitivity_cases.csv (every changed label).
"""
import json

import numpy as np
import pandas as pd

from estimators import cluster_bootstrap
from scorer_comparison import REPS, blanket_approval, describe

K = 10
STRICT = [
    (11, 2, "lower density of the enclosed hot air compared to ambient air"),
    (13, 2, "the opposite-side bulge is caused by"),
    (13, 4, "the sun's tidal force exceeds the moon's"),
    (14, 5, "shorter wavelengths like blue are scattered far more than longer wavelengths like red"),
]
GENEROUS = STRICT + [
    (13, 2, "far-side bulge"),
    (0, 1, "human cells lack peptidoglycan cell walls entirely, making cell-wall-targeting drugs selective"),
    (0, 7, "due to structural differences from human rna polymerase"),
    (2, 1, "active site geometry discriminates against mismatched base pairs"),
    (4, 1, "variation arises from mutation and recombination"),
    (6, 1, "transparent to incoming shortwave solar radiation"),
    (6, 6, "this downward re-emitted radiation"),
    (9, 1, "surrounded by delocalized electrons"),
    (9, 4, "this directed drift of electrons constitutes"),
    (10, 2, "tilt toward or away from the sun oppositely"),
    (11, 3, "buoyant force equals the weight of the air displaced"),
    (11, 3, "net upward force occurs only when buoyant force exceeds"),
    (11, 9, "expanded hot air has lower density than the cooler air"),
    (12, 1, "molecules have enough kinetic energy to escape"),
]


# answers that also state the opposite keep their label
OPPOSITE = {(14, 5): "blue light has a longer wavelength than red light"}


def matches(sc, q, e, sentence):
    text = sc["answer"].str.lower()
    hit = (sc["question_id"] == q) & text.str.contains(sentence, regex=False)
    if (q, e) in OPPOSITE:
        hit &= ~text.str.contains(OPPOSITE[(q, e)], regex=False)
    return hit.to_numpy()


def load(path="judge_item_bank.csv"):
    df = pd.read_csv(path)
    g = [f"gold_e{i + 1}" for i in range(K)]
    j = [f"judge_e{i + 1}" for i in range(K)]
    sc = df.dropna(subset=j).reset_index(drop=True)
    return sc, sc[g].to_numpy(float), sc[j].to_numpy(float)


def relabel(sc, G, rules):
    new = G.copy()
    for q, e, sentence in rules:
        new[matches(sc, q, e, sentence), e - 1] = 1.0
    return new


def intervals(sc, g, X):
    """95% intervals from resampling whole questions."""
    stats = dict(false_accept_rate=lambda i: X[i][g[i] == 0].mean(),
                 false_reject_rate=lambda i: 1 - X[i][g[i] == 1].mean(),
                 element_error=lambda i: (X[i] != g[i]).mean(),
                 gate_accuracy_5=lambda i: ((X[i].sum(1) >= 5) == (g[i].sum(1) >= 5)).mean())
    cl = sc["question_id"].to_numpy()
    return {k: np.percentile(cluster_bootstrap(f, cl), [2.5, 97.5]).tolist() for k, f in stats.items()}


def cases(sc, X):
    rows = []
    for name, rules in (("strict", STRICT), ("generous", [r for r in GENEROUS if r not in STRICT])):
        for q, e, sentence in rules:
            hit = matches(sc, q, e, sentence) & (sc[f"gold_e{e}"] == 0).to_numpy()
            for k in np.flatnonzero(hit):
                rows.append(dict(reading=name, question_id=q, item_id=sc["item_id"][k], element=e,
                                 element_text=sc[f"element_{e}_text"][k], implied_by=sentence,
                                 judge_verdict=int(X[k, e - 1])))
    return pd.DataFrame(rows).drop_duplicates(["item_id", "question_id", "element"])


def summary(sc, G, X, rules):
    g = relabel(sc, G, rules)
    changed = g != G
    fr = float(1 - X[g == 1].mean())
    keep = ("kr20", "phi_5", "ll_5", "gate_accuracy_5", "element_error")
    rng = np.random.default_rng(0)
    sim = pd.DataFrame([describe(blanket_approval(g, 0.30, fr, rng), g) for _ in range(REPS)])
    return dict(relabelled=int(changed.sum()), relabelled_accepted_by_judge=int(X[changed].sum()),
                false_accepts=int(((g == 0) & (X == 1)).sum()), false_accept_rate=float(X[g == 0].mean()),
                false_reject_rate=fr, intervals_95=intervals(sc, g, X),
                error_free={k: describe(g, g)[k] for k in keep},
                llm_judge={k: describe(X, g)[k] for k in keep},
                blanket_approval_30={k: float(sim[k].mean()) for k in keep})


if __name__ == "__main__":
    sc, G, X = load()
    out = {name: summary(sc, G, X, rules) for name, rules in
           (("original", []), ("strict", STRICT), ("generous", GENEROUS))}
    json.dump(out, open("label_sensitivity.json", "w"), indent=1)
    cases(sc, X).to_csv("label_sensitivity_cases.csv", index=False)
    print(json.dumps(out, indent=1))
