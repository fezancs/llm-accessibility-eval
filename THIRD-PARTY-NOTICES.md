# Third-party material

These files were not written by the authors of this repository. They keep the terms of their
sources; `LICENSE` and `LICENSE-DATA.md` do not apply to them.

| Path | What it is | Source | Terms | Changed here? |
|---|---|---|---|---|
| `experiments/data/corpus/w3c_src/` | The four "after" pages of the W3C WAI Before and After Demonstration, as fetched on 2026-10-28, with their style sheets, scripts and images | <https://www.w3.org/WAI/demos/bad/> | W3C Document License; copyright W3C | No |
| `experiments/data/corpus/base/B01.html` to `B04.html`, the images in `experiments/data/corpus/base/images/` other than `cc-*.png`, and `experiments/data/corpus/variants/B01-*.html` to `B04-*.html` | Base pages adapted from those four pages, and the faulty variants made from them | as above | W3C Document License; copyright W3C | Yes: every change to the base pages is listed in `experiments/data/corpus/w3c_adaptation.md`; the variants add the injected faults recorded in `ground_truth.json` |
| `experiments/data/e3/raw/blv/` and `experiments/data/e3/test_fixtures/blv/` | Ratings of image descriptions by blind and low-vision participants, with the study's materials (Kreiss et al., EMNLP 2022) | <https://github.com/elisakreiss/contextual-description-evaluation>, files and commit pinned in `experiments/data/e3/sources.json` | MIT License, copyright (c) 2022 Elisa Kreiss (`experiments/data/e3/raw/blv/LICENSE`) | No (test fixtures are short excerpts) |
| `experiments/data/e3/raw/cr/` and `experiments/data/e3/test_fixtures/cr/` | ContextRef: crowd ratings of image descriptions, with the study's materials (Kreiss et al., ICLR 2024) | <https://github.com/elisakreiss/contextref> and the data folder it links to, pinned in `experiments/data/e3/sources.json` | The source repository states no licence (checked 2026-12-18). The ratings file `df_metric_gold.csv` is shared here with the permission of the data set's authors (by email, December 2026) and with credit to them. The copies are kept so that the E3 analysis can be reproduced; ask the data set's authors before reusing them | No (test fixtures are short excerpts) |
| `experiments/data/e3/items.jsonl` | The item list used in E3 (descriptions, contexts and mean ratings), built from the two data sets above by `experiments/harness/e3_data.py` | the two data sets above | as the two data sets above | Derived |

## Not redistributed

- The images of the two alt-text data sets. `experiments/harness/e3_data.py` downloads them from
  their original locations into `experiments/data/e3/images/`, which git ignores.
- axe-core, Playwright, llama.cpp and the Python packages: installed from their own sources
  (`experiments/package.json`, `experiments/requirements.txt`, `docs/LOCAL_SETUP.md`).
- The model weights. `experiments/config/models.yaml` pins each file by SHA-256; each model has
  its own licence.

## Model outputs

`experiments/runs/` holds text and code written by the eight models of the study. Its folder
`e2-sizes-2026-12/` holds text and code written by Qwen3 14B, Qwen3 8B and Qwen4-35B-A3B in the
later long sessions, and `experiments/results/e2-sizes-2026-12*/replies.jsonl` holds replies of
Qwen3 8B and Qwen4-35B-A3B from those sessions. Qwen3 14B and Qwen4-35B-A3B are not among the
eight. All of it is released as research data under `LICENSE-DATA.md`.
