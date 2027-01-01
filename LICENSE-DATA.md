# Licence for the data and text in this repository

The software is under the MIT License (`LICENSE`). The material listed here is under the
Creative Commons Attribution 4.0 International License (CC BY 4.0),
<https://creativecommons.org/licenses/by/4.0/>, unless `THIRD-PARTY-NOTICES.md` says otherwise.

Copyright (c) 2026 Fezan Rasool, Talha Hanif Butt, Muhammad Zeeshan, Ali Faheem, Faizad Ullah and
Murtaza Taj.

## Covered

- `experiments/tasks/` and `experiments/prompts/`: task definitions and prompts.
- `experiments/data/corpus/`: the eight base pages written for this study (B05 to B12), their images
  (`base/images/cc-*.png`), the faulty variants of those pages, `ground_truth.json` and
  `targets.json`.
- `experiments/data/e2/` and `experiments/data/e2_padding_transcript.json`: the starter project,
  the step orders and the padding transcript.
- `experiments/runs/`: call logs, model outputs, transcripts, judgments and scores.
- `experiments/results/`: values, tables, figures and the summary; the reports and sorted replies
  of the later long sessions (`e2-sizes-2026-12*/`); the list of completed steps that lack a
  requested part (`e2-request-parts-2026-12/`) and that of failed probe results that are no failures
  of WCAG (`e1-probe-check-2026-12/`).
- `docs/` and the other Markdown documentation.

## Not covered

- Third-party material, which keeps its own terms (`THIRD-PARTY-NOTICES.md`): the W3C
  demonstration pages and everything derived from them, and the two alt-text rating data sets
  with the item list built from them.
- The paper in `paper-local/` (LaTeX source, figures and PDF). All rights are reserved by the
  authors, and the published version is subject to the publisher's copyright.

## Attribution

Please cite the paper: F. Rasool, T. H. Butt, M. Zeeshan, A. Faheem, F. Ullah and M. Taj, "Accessible
Software Engineering with Self-Hosted LLMs: Measuring Drift, Bias and Cost", International
Workshop on Software Engineering and AI for All (SE4ALL), 2027.
