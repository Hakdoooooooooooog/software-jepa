# Research history

[Software-JEPA v2.0](../archive/v2.0-exploratory/README.md) is the exploratory record for experiments 1 through 14. Its [paper](../archive/v2.0-exploratory/paper/software_jepa_paper.pdf), [results](../archive/v2.0-exploratory/results/README.md) and [reproduction guide](../archive/v2.0-exploratory/REPRODUCIBILITY.md) retain the original [Zenodo DOI](https://doi.org/10.5281/zenodo.25674632).

| Historical question | Record | Relevance today |
|---|---|---|
| Can a compact model learn agent transitions? | Experiments 1 to 4 | Motivation |
| Can verified skills be reused? | Experiments 5 to 9 and 12 to 13 | Separate systems question |
| Can a gate flag unsafe actions? | Experiments 10 to 11 and 13 to 14 | Separate safety question. Experiment 14 includes the non-neural parity result. |

Trajectory-JEPA v3.0 studies only early success prediction. The [intermediate experiments](../archive/exp15_diagnostics/README.md) explain why the study moved from static patches and an unstable inverse objective to frozen trajectory probes. Several components changed together, so these runs cannot isolate the effect of any one loss. The [offline application](../results/README.md) records a limit on the practical benefit of higher AUROC.
