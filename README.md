# Three Ways Classical Test Theory Can Mislead About LLM Judges

Code and data for the paper by Louis Yiven Zhu (University of Oxford).

Paper: [arXiv:2609.29709](https://arxiv.org/abs/2609.29709). Version 2 corrects version 1, and
the changes are listed below.

## Contents

| File | Contents |
|---|---|
| `judge_item_bank.csv` | 210 constructed short answers to 15 science questions (the file calls each response an item), with question id, question and answer text, the ten checklist element texts, element-level gold and judge verdicts, and totals. Judge fields are blank for the 30 responses whose judge output did not parse. Distractors appear only inside the answer text and carry no label. |
| `estimators.py` | KR-20, KR-21, inter-element correlation, beta-binomial MLE and goodness of fit, Livingston-Lewis DC and CA, variance components and Phi(lambda) by Brennan's estimator, cluster bootstrap |
| `bank_stats.py` | Every quantity measured on the real bank, with cluster intervals, the two independence checks and the parse-failure sensitivity; writes `bank_stats.json` |
| `sweeps.py` | Two-way sweep, measured-rate run, one-directional sweep, Phi(lambda) control, Livingston-Lewis estimand control, phrasing-facet identification check; writes `sweeps_output.json` |
| `sweep_grid.json` | Grid values as published, including the 60-replicate run at the measured 4.72% error rate |
| `make_figures.py` | Regenerates Figures 2, A.1 and A.2 as vector PDF. Figure 1 is a schematic and ships as `figure1.pdf`. |

## Running

    pip install -r requirements.txt
    python bank_stats.py      # real-bank quantities, writes bank_stats.json
    python sweeps.py          # simulations, writes sweeps_output.json
    python make_figures.py    # writes figure2.pdf figure3.pdf figureA1.pdf

Run all three scripts from this directory.

## Reproducibility

`bank_stats.py` recomputes every quantity measured on the real bank exactly from the raw
verdicts. The simulation grids reproduce statistically, because the published grids came
from an earlier random stream. Re-simulating moves individual cells by at most 0.31 of a
per-cell standard deviation, and the figures regenerate from the published values in
`sweep_grid.json`. Appendix A.3 of the paper lists every seed.

Values on the real bank, 180 of 210 responses scored:

- KR-20 is 0.5223 on judge verdicts and 0.5231 on gold verdicts, with a cluster interval for the difference of [-0.073, +0.074].
- The judge errs on 4.72% of element verdicts, accepts 10.4% of absent elements and rejects 0.1% of present ones.
- Judge and gold totals correlate at 0.921, and the judge is lenient by 0.46 elements.
- The beta-binomial fit gives chi2 = 5.31 on 6 df (p = 0.504).
- Phi(lambda) is 0.741, 0.600, 0.516 and 0.608 at cuts 4 to 7, against accuracies of 0.961, 0.928, 0.900 and 0.917. On the error-free gold verdicts it is 0.676, 0.543, 0.541 and 0.673.
- Livingston-Lewis accuracy is 0.882, 0.812, 0.759 and 0.750 on judge totals and 0.846, 0.781, 0.750 and 0.769 on gold totals.

## Changes in version 2

- The paper computes each statistic on the gold verdicts beside its value on the judge's verdicts, a check it calls the gold-computed null. An error-free scorer receives Phi(lambda) values of 0.54 to 0.68 and Livingston-Lewis accuracies of 0.75 to 0.85.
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
