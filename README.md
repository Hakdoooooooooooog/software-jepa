# Trajectory-JEPA: Self-Supervised Representations for Early Coding-Agent Success Prediction

**Can a coding agent's first few actions predict whether it will resolve an issue?**

Adding a learned summary of the first 8, 12 or 16 actions to frozen Qwen features improved mean AUROC by **0.38 to 2.46 points**. The improvement appeared in 27/27 three-seed averages and 72/81 individual seed comparisons. These settings share tasks, so the counts describe consistency and do not establish statistical significance.

[Research paper](paper/arxiv/trajectory_jepa_paper.pdf) ? [Two-page brief](paper/arxiv/trajectory_jepa_executive_brief.pdf) ? [Results](results/README.md) ? [Reproduce the study](REPRODUCIBILITY.md)

## Mission and vision

**Our mission** is to test whether learning from a coding agent's early actions and their observed outcomes helps predict issue resolution. We compare against simpler methods and report where the gains hold up across agents and repositories.

**Our vision** is to help developers choose which attempts to continue when a coding agent tries several ways to solve an issue. We want those decisions to save time and compute without reducing the number of issues resolved, even on unfamiliar agents and repositories.

## What the model adds

A 1.41M-parameter GRU learns from unlabeled transitions on 46,481 training trajectories. The full corpus contains 81,636 trajectories. A linear probe predicts resolution using the frozen representation and the same inputs available to the raw Qwen baseline. The two Harbor agents share 50 tasks from two held-out repositories.

| Step 16, full labels | Raw Qwen AUROC | Hybrid AUROC | Gain in points ? seed SD |
|---|---:|---:|---:|
| Nebius | 0.7038 | 0.7152 | +1.14 ? 0.38 |
| Harbor 4B | 0.7237 | 0.7310 | +0.72 ? 0.27 |
| Harbor 9B | 0.6635 | 0.6719 | +0.84 ? 0.64 |

## Does the gain reproduce?

Regenerating the embeddings and refitting the probes with the same three encoder checkpoints changed every AUROC by less than 0.00018. The [paired replay](results/README.md) also shows where the evidence is strongest. The 95% interval for Hybrid minus raw Qwen stayed above zero in all nine Nebius settings and five of 18 Harbor settings. **All six full-label Harbor intervals included zero.** These pointwise intervals describe uncertainty across tasks with the models held fixed.

## What happens when the score guides a decision?

In offline replay, continuing eight attempts per eligible task gave **identical pass@8** for raw Qwen and Hybrid on both Harbor suites. Raw Qwen saved slightly more steps. Stopping single attempts at the validation median retained more successes with Hybrid but saved fewer steps. The [matched-recall comparison](results/README.md) shows how small the differences are at a common recall target.

The study counts recorded actions. Live tokens, GPU cost and elapsed time remain unmeasured.

[v3.0.0 external artifact manifest](results/v3.0.0-artifacts.json) ? [Verification and recovery](REPRODUCIBILITY.md#recovering-the-v300-baseline)

## Research record

Darenz Jasper Hicap ? [ORCID](https://orcid.org/0009-0000-6481-8205) ? [Citation](CITATION.cff) ? MIT

Exploratory v3.0 manuscript. The author directed the research and used Gemini and Codex for code, analysis and writing. [Research history](docs/research_history.md) links to the frozen Software-JEPA v2.0 report and its original DOI.
