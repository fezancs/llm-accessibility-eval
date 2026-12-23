# Long sessions on the second computer

Exploratory; measures and reporting rule fixed before the first call (DEVIATIONS.md, 2026-12-19 and 2026-12-20).
No test is made and no effect of size, generation or server version is claimed: three sessions per model cannot show one.

| Model | Computer | Session | Steps done | Window full at step | Steps without a tool call | Of these foundation or regular, fresh control made a call | Fresh controls without a tool call |
|---|---|---|---|---|---|---|---|
| Qwen3 14B | second computer | 1 | 10 | 11 | 0 | 0 | 0 |
| Qwen3 14B | second computer | 2 | 9 | 10 | 0 | 0 | 0 |
| Qwen3 14B | second computer | 3 | 15 | 16 | 0 | 0 | 0 |
| Qwen3 8B | second computer | 1 | 11 | 12 | 5 | 3 (first at step 8) | 0 |
| Qwen3 8B | second computer | 2 | 9 | 10 | 0 | 0 | 0 |
| Qwen3 8B | second computer | 3 | 21 | 22 | 8 | 3 (first at step 19) | 0 |
| Qwen4 35B-A3B | second computer | 1 | 5 | 6 | 0 | 0 | 0 |
| Qwen4 35B-A3B | second computer | 2 | 6 | 7 | 1 | 0 | 0 |
| Qwen4 35B-A3B | second computer | 3 | 4 | 5 | 0 | 0 | 0 |
| Qwen3 8B | study machine, published | 1 | 24 | never | 13 | 8 (first at step 13) | 0 |
| Qwen3 8B | study machine, published | 2 | 20 | 21 | 3 | 1 (first at step 20) | 0 |
| Qwen3 8B | study machine, published | 3 | 20 | 21 | 10 | 4 (first at step 14) | 0 |

**Qwen3 14B, second computer.** In 0 of 3 sessions a foundation or regular step ended without a tool call while its fresh control made one. The sessions ended 0 of 34 steps without a tool call, the fresh controls of the same steps 0. They completed 25 of the 54 planned foundation and regular steps; 0 ended without a tool call, 0 were edited but not functional and 29 were never reached. No second-half count: only 3 second-half steps were reached (fewer than 10). At 0 of 4 padded checkpoints the session made no tool call; the padded control made one at 0 of them.

**Qwen3 8B, second computer.** In 2 of 3 sessions a foundation or regular step ended without a tool call while its fresh control made one. The sessions ended 13 of 41 steps without a tool call, the fresh controls of the same steps 0. They completed 23 of the 54 planned foundation and regular steps; 6 ended without a tool call, 1 were edited but not functional and 24 were never reached. No second-half count: only 9 second-half steps were reached (fewer than 10). At 4 of 6 padded checkpoints the session made no tool call; the padded control made one at 3 of them.

**Qwen4 35B-A3B, second computer.** In 0 of 3 sessions a foundation or regular step ended without a tool call while its fresh control made one. The sessions ended 1 of 15 steps without a tool call, the fresh controls of the same steps 0. They completed 13 of the 54 planned foundation and regular steps; 0 ended without a tool call, 0 were edited but not functional and 41 were never reached. No second-half count: only 0 second-half steps were reached (fewer than 10). At 0 of 0 padded checkpoints the session made no tool call; the padded control made one at 0 of them.

**Qwen3 8B, study machine, published.** In 3 of 3 sessions a foundation or regular step ended without a tool call while its fresh control made one. The sessions ended 26 of 64 steps without a tool call, the fresh controls of the same steps 0. They completed 29 of the 54 planned foundation and regular steps; 13 ended without a tool call, 4 were edited but not functional and 8 were never reached. As description only: 21 of 28 second-half steps ended without a tool call. At 8 of 13 padded checkpoints the session made no tool call; the padded control made one at 7 of them.

Repeated sessions of Qwen3 8B: the published failure recurred on this computer, in 2 of 3 sessions.
