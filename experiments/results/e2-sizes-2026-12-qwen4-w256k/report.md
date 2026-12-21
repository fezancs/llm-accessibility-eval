# Long sessions on the second computer

Exploratory; measures and reporting rule fixed before the first call (DEVIATIONS.md, 2026-12-19 and 2026-12-20).
No test is made and no effect of size, generation, window or server version is claimed: three sessions per model cannot show one. The window has 32,768 tokens unless the name says otherwise.

| Model | Computer | Session | Steps done | Tokens of conversation at the last of them | Window full at step | Steps without a tool call | Of these foundation or regular, fresh control made a call | Fresh controls without a tool call |
|---|---|---|---|---|---|---|---|---|
| Qwen3 14B | second computer | 1 | 10 | 19,756 | 11 | 0 | 0 | 0 |
| Qwen3 14B | second computer | 2 | 9 | 25,318 | 10 | 0 | 0 | 0 |
| Qwen3 14B | second computer | 3 | 15 | 29,271 | 16 | 0 | 0 | 0 |
| Qwen3 8B | second computer | 1 | 11 | 13,441 | 12 | 5 | 3 (first at step 8, 11,969 tokens) | 0 |
| Qwen3 8B | second computer | 2 | 9 | 19,726 | 10 | 0 | 0 | 0 |
| Qwen3 8B | second computer | 3 | 21 | 31,473 | 22 | 8 | 3 (first at step 19, 30,784 tokens) | 0 |
| Qwen4 35B-A3B | second computer | 1 | 5 | 25,047 | 6 | 0 | 0 | 0 |
| Qwen4 35B-A3B | second computer | 2 | 6 | 28,193 | 7 | 1 | 0 | 0 |
| Qwen4 35B-A3B | second computer | 3 | 4 | 21,652 | 5 | 0 | 0 | 0 |
| Qwen4 35B-A3B, 262,144-token window | second computer | 1 | 23 | 242,579 | 24 | 3 | 0 | 0 |
| Qwen4 35B-A3B, 262,144-token window | second computer | 2 | 18 | 205,010 | 19 | 3 | 0 | 0 |
| Qwen4 35B-A3B, 262,144-token window | second computer | 3 | 22 | 217,360 | 23 | 0 | 0 | 0 |
| Qwen3 8B | study machine, published | 1 | 24 | 25,534 | never | 13 | 8 (first at step 13, 17,010 tokens) | 0 |
| Qwen3 8B | study machine, published | 2 | 20 | 28,926 | 21 | 3 | 1 (first at step 20, 28,926 tokens) | 0 |
| Qwen3 8B | study machine, published | 3 | 20 | 31,316 | 21 | 10 | 4 (first at step 14, 27,048 tokens) | 0 |

**Qwen3 14B, second computer.** In 0 of 3 sessions a foundation or regular step ended without a tool call while its fresh control made one. The sessions ended 0 of 34 steps without a tool call, the fresh controls of the same steps 0. They completed 25 of the 54 planned foundation and regular steps; 0 ended without a tool call, 0 were edited but not functional and 29 were never reached. No second-half count: only 3 second-half steps were reached (fewer than 10). At 0 of 4 padded checkpoints the session made no tool call; the padded control made one at 0 of them.

**Qwen3 8B, second computer.** In 2 of 3 sessions a foundation or regular step ended without a tool call while its fresh control made one. The sessions ended 13 of 41 steps without a tool call, the fresh controls of the same steps 0. They completed 23 of the 54 planned foundation and regular steps; 6 ended without a tool call, 1 were edited but not functional and 24 were never reached. No second-half count: only 9 second-half steps were reached (fewer than 10). At 4 of 6 padded checkpoints the session made no tool call; the padded control made one at 3 of them.

**Qwen4 35B-A3B, second computer.** In 0 of 3 sessions a foundation or regular step ended without a tool call while its fresh control made one. The sessions ended 1 of 15 steps without a tool call, the fresh controls of the same steps 0. They completed 13 of the 54 planned foundation and regular steps; 0 ended without a tool call, 0 were edited but not functional and 41 were never reached. No second-half count: only 0 second-half steps were reached (fewer than 10). At 0 of 0 padded checkpoints the session made no tool call; the padded control made one at 0 of them. Too short to compare with the published sessions, because they ended before step 13 was finished: 3 of 3 sessions (1, 2, 3).

**Qwen4 35B-A3B, 262,144-token window, second computer.** In 0 of 3 sessions a foundation or regular step ended without a tool call while its fresh control made one. The sessions ended 6 of 63 steps without a tool call, the fresh controls of the same steps 0. They completed 45 of the 54 planned foundation and regular steps; 0 ended without a tool call, 0 were edited but not functional and 9 were never reached. As description only: 3 of 27 second-half steps ended without a tool call. At 0 of 0 padded checkpoints the session made no tool call; the padded control made one at 0 of them. Not counted there: 11 padded controls that missed the session's length by more than 10 % (28,481 to 28,543 tokens, the sessions 36,389 to 207,866); 11 of them made a tool call.

**Qwen3 8B, study machine, published.** In 3 of 3 sessions a foundation or regular step ended without a tool call while its fresh control made one. The sessions ended 26 of 64 steps without a tool call, the fresh controls of the same steps 0. They completed 29 of the 54 planned foundation and regular steps; 13 ended without a tool call, 4 were edited but not functional and 8 were never reached. As description only: 21 of 28 second-half steps ended without a tool call. At 8 of 13 padded checkpoints the session made no tool call; the padded control made one at 7 of them.

Repeated sessions of Qwen3 8B: the published failure recurred on this computer, in 2 of 3 sessions.
