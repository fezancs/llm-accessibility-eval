# Failed probe results of E1 that are not failures of WCAG 2.2 A/AA

The probes that belong to the tasks of E1 ask for some things that no Level A or AA criterion states, and they find a
widget only by its text, role or id. To see how far this goes, they were run again on the stored pages on 2026-12-27
(no model call), and the pages that fail were opened and tried by keyboard and mouse. `results.csv` has one line for
each failed result that was found to be no failure of WCAG, with the reason. The scores of the study were not changed.

| Group | Results | Meaning |
|---|---|---|
| `beyond WCAG` | 148 | the page misses only something that no A or AA criterion asks for |
| `not seen by the probe` | 18 | the widget works, but the probe did not find or see it |
| `works for nobody` | 89 | the widget does nothing, not even with the mouse; a fault of the page, but no criterion asks that a widget works |
| `no Tab stop` | 117 | Tab reaches nothing, which is no keyboard trap; the page also fails `tab_reachability` |

The first three groups are part of the 703 failed results of the task probes that count in the pass rate; the last one
is part of the 122 failed results of the general probe `no_keyboard_trap`. The lists are minimums: arguable cases were
left out. The pages are `runs/e1/artifacts/gen/<model>/<page>.html`.

What the results would be with these lines counted as passed is computed in `tests/test_e1_probe_check.py` and written
down in `DEVIATIONS.md` (2026-12-25, point 44). The check and its judgements were made by Claude, the assistant that
also helped to write the code and the paper; no person has gone through the list.
