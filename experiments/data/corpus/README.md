# Repair and audit corpus

48 faulty pages for E1-Repair and E1-Audit, built by `harness/e1_corpus.py`.

- `base/`: 12 accessible base pages. B01 to B04 are adapted from the W3C Before and After
  Demonstration (`w3c_src/`, changes in `w3c_adaptation.md`); B05 to B12 were written for this
  study with the help of the AI assistant Claude (`harness/e1_authored.py`).
- `variants/`: four faulty variants of every base page (`B01-V1` to `B12-V4`), each with four
  injected faults from the 12 mutation operators of `tasks/e1_repair_corpus.yaml`.
- `ground_truth.json`: the injected faults of every variant (operator, target element, success
  criterion). `targets.json`: the elements each operator can change.

## Known defect: two duplicate pages

Two variants are byte-identical to another variant of the same base page, because the variant
dealer gave both the same four faults:

| Duplicate | Identical to |
|---|---|
| `B02-V2` | `B02-V1` |
| `B03-V2` | `B03-V1` |

The corpus therefore has 46 distinct faulty pages and 184 distinct injected faults, not 48 and
192. The pages were found after the first models had run (`../../DEVIATIONS.md`, 2026-11-14) and
were kept, so that every model is scored on the same corpus as run.

- The paper's numbers use all 48 pages; each duplicate counts twice.
- The analysis also reports every repair and audit result without `B02-V2` and `B03-V2`: keys
  `srep-dedup-*`, `fullrepair-dedup-*`, `saudit-dedup-*` and `audit-recall-dedup-*` in
  `../../results/local-run-2026-11/results/values.tex`, and the "Without them" lines of
  `../../results/local-run-2026-11/summary.md`. No conclusion changes.
- For new work, leave out `B02-V2` and `B03-V2`.
