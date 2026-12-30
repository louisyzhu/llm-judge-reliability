# Three Ways Classical Test Theory Can Mislead About LLM Judges

Code and data for the paper by Louis Yiven Zhu (University of Oxford).

Paper: [arXiv:2609.29709](https://arxiv.org/abs/2609.29709). These files match version 3, and
the changes are listed below.

## Contents

| File | Contents |
|---|---|
| `judge_item_bank.csv` | 210 constructed short answers to 15 science questions (the file calls each response an item), with question id, question and answer text, the ten checklist element texts, element-level gold and judge verdicts, and totals. Judge fields are blank for the 30 responses whose judge output did not parse. Distractors appear only inside the answer text and carry no label. |
| `estimators.py` | KR-20, KR-21, inter-element correlation, beta-binomial MLE and goodness of fit, Livingston-Lewis DC and CA, variance components and Phi(lambda) by Brennan's estimator, cluster bootstrap |
| `bank_stats.py` | Every quantity measured on the real bank, with cluster intervals, the three independence checks and the parse-failure sensitivity; writes `bank_stats.json` |
| `label_sensitivity.py` | Repeats the main comparison after relabelling absent elements that another sentence of the same answer implies, under a strict and a generous reading; writes `label_sensitivity.json` and `label_sensitivity_cases.csv`, which lists every changed label |
| `scorer_comparison.py` | Closed form for KR-20 against the published grid, five judges of one bank (an error-free judge, the LLM judge, scattered errors, and blanket approval of 10.4% and of 30%), a sweep of blanket approval from 10% to 90%, every statistic among the responses that the judge's own gate accepts, what the verdicts alone can flag, and a variance decomposition of the marginal reliabilities in Table 1 of Choi et al. (2026, arXiv:2602.00521); writes `scorer_comparison.json` |
| `sweeps.py` | Two-way sweep, measured-rate run, one-directional sweep, Phi(lambda) control, Livingston-Lewis estimand control, phrasing-facet identification check; writes `sweeps_output.json` |
| `sweep_grid.json` | Grid values as published, including the 60-replicate run at the measured 4.72% error rate |
| `make_figure1.py` | Draws Figure 1 as `figure1.svg` and `figure1.pdf`, and computes its error rates and KR-20 from the small tables shown |
| `make_figures.py` | Draws Figures 2, A.1 and A.2 as vector PDF (`figure2.pdf`, `figureA1.pdf`, `figure3.pdf`) |

## Running

    pip install -r requirements.txt
    python bank_stats.py      # real-bank quantities, writes bank_stats.json
    python label_sensitivity.py  # checks the gold labels, writes label_sensitivity.json and label_sensitivity_cases.csv (about 1 minute)
    python scorer_comparison.py  # scorer comparison and gate analysis, writes scorer_comparison.json (about 2 minutes)
    python sweeps.py          # simulations, writes sweeps_output.json
    python make_figure1.py    # writes figure1.svg figure1.pdf
    python make_figures.py    # writes figure2.pdf figure3.pdf figureA1.pdf

Run every script from this directory.

## Reproducibility

`bank_stats.py` recomputes every quantity measured on the real bank exactly from the raw
verdicts. The simulation grids reproduce statistically, because the published grids came
from an earlier random stream. Re-simulating moves individual cells by at most 0.31 of a
per-cell standard deviation, and the figures regenerate from the published values in
`sweep_grid.json`. Appendix A.4 of the paper lists every seed.

Intervals resample the 13 scored questions 2,000 times. The intervals for the differences in
Phi(lambda) and Livingston-Lewis accuracy between the LLM judge and the error-free judge use
1,000 resamples.

Values on the real bank, 180 of 210 responses scored:

- KR-20 is 0.5223 on judge verdicts and 0.5231 on gold verdicts, with a cluster interval for the difference of [-0.073, +0.074].
- The judge errs on 4.72% of element verdicts, accepts 10.4% of absent elements and rejects 0.1% of present ones.
- Judge and gold totals correlate at 0.921, and the judge is lenient by 0.46 elements.
- The beta-binomial fit gives chi2 = 5.31 on 6 df (p = 0.504).
- Phi(lambda) is 0.741, 0.600, 0.516 and 0.608 at cuts 4 to 7, against accuracies of 0.961, 0.928, 0.900 and 0.917. On the error-free gold verdicts it is 0.676, 0.543, 0.541 and 0.673.
- Livingston-Lewis accuracy is 0.882, 0.812, 0.759 and 0.750 on judge totals and 0.845, 0.781, 0.750 and 0.770 on gold totals.

## Changes in version 3

The paper calls every scorer a judge, and the scripts keep the word scorer in file and key names. Figure 1 is new, and Figures 2, A.1 and A.2 show the same data with new labels.

- When presence rates are uniform with spread s and errors are symmetric at rate e, population KR-20 depends on the bank and the judge only through (1 - 2e)s. The closed form matches the published grid to within 0.034.
- A simulated scorer that gives full marks to 30% of responses earns KR-20 0.791, Phi(lambda) 0.855 and Livingston-Lewis accuracy 0.910 at a pass mark of five, against 0.523, 0.543 and 0.781 for scoring without error and 0.522, 0.600 and 0.812 for the LLM judge. Its accuracy against gold is 0.900, below the judge's 0.928.
- Two simulated scorers with the judge's error rates receive KR-20 0.470 when errors are scattered and 0.668 when they fall on whole responses, so error rates alone do not determine the coefficient.
- The paper is rewritten throughout. It proves that one set of verdicts is compatible with every error rate (Proposition 1), adds simulated judges, a reanalysis of published reliabilities and an analysis of filtering, and credits earlier results on correlated errors and on unlabelled accuracy. It also corrects how it describes the studies it discusses.
- The gold labels record which sentences were inserted, and no independent reader has checked them. In some answers another sentence implies an element that the labels record as absent. Under a strict relabelling of 16 such cases, the false-accept rate of the LLM judge falls from 10.4% to 9.0%, and the judge with blanket approval of 30% still receives the highest KR-20 (0.787, against 0.525 for the error-free judge). Under a generous relabelling of 59 cases, the values are 5.5%, 0.776 and 0.547.
- As blanket approval spreads from 10% to 90% of responses, KR-20 rises from 0.66 to 0.90 and the element error rate rises from 4% to 40%.
- The beta-binomial goodness-of-fit test rejects at the 5% level in 99.8% and 100% of replicates for the two blanket scorers, and it does not reject for the LLM judge or for gold.
- Among the 134 responses that the judge accepts at a mark of five, KR-20 falls from 0.522 to 0.115 and the false-accept rate rises from 10.4% to 14.8%.
- In Table 1 of Choi et al. (2026), benchmark and criterion account for 82% of the variance in marginal reliability and the judge for 3%.
- `estimators.py` now gives each cell of the Livingston-Lewis grid its exact beta mass and places the pass mark on a cell edge. The earlier grid cut off both ends of the beta density. On gold totals the correction moves two published values by 0.001, from 0.846 to 0.845 at a mark of four and from 0.769 to 0.770 at a mark of seven.

## Changes in version 2

- The paper computes each statistic on the gold verdicts beside its value on the judge's verdicts, a check that the paper now calls the error-free baseline. An error-free scorer receives Phi(lambda) values of 0.54 to 0.68 and Livingston-Lewis accuracies of 0.75 to 0.85.
- A decision table matches practitioner questions to the quantities that answer them.
- The bank's element sampling dominates the difference between Livingston-Lewis accuracy and accuracy against gold, and the judge's gate errors offset part of it. Livingston-Lewis applied to the error-free gold totals shows this, and version 1 had labelled the difference a validity gap.
- Phi(lambda) now uses Brennan's estimator. Version 1 took the error term as the variance of all verdicts divided by K, which understated Phi(lambda) by 0.03 to 0.05.
- The phrasing-study Phi now refers to a single phrasing (0.865 in the deterministic case, version 1 printed 0.947).
- The judge's errors cluster by question and within responses, and this raises KR-20 from 0.470 under independent errors to the observed 0.522.
- The worked example now identifies its distractor correctly (element 9), and 6 of the 210 responses reach the ceiling.
- `bank_stats.py` is new and records the pooled variance components. `sweeps.py` adds the measured-rate and one-directional runs and reports how widely single phrasing studies scatter.

## Licence

Code (`*.py`) is released under the MIT licence (see `LICENSE`). The bank
(`judge_item_bank.csv`) and the published grids (`sweep_grid.json`) are released under
CC BY 4.0 (see `LICENSE-DATA`).

## Citation

    @misc{zhu2026threeways,
      author        = {Zhu, Louis Yiven},
      title         = {Three Ways Classical Test Theory Can Mislead About {LLM} Judges},
      year          = {2026},
      eprint        = {2609.29709},
      archivePrefix = {arXiv},
      primaryClass  = {cs.LG}
    }
