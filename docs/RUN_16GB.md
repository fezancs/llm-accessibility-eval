# E2 with a 64K window on a second machine (16 GB GPU)

This runs one extra experiment for the SE4All 2027 paper (`paper-local/`). It runs on a second
machine with an RTX 5070 Ti 16 GB. The decision and its limits are recorded in
`experiments/DEVIATIONS.md` (2026-11-17, first row).

**What it runs:**
- E2, the long agentic sessions, with a 65,536-token window for gpt-oss 20B and Ministral 3 8B.
- Three sessions each, with the fresh and padded controls.
- Everything else is the same as in the 8 GB run: harness, llama.cpp b12004, GGUF files, sampling and seeds.

On the 8 GB card both models filled their 32,768-token window early: gpt-oss by step 14 of 24 and
Ministral by step 8. This run shows what they do later in a session.

Everything runs locally and costs $0. No API key is needed.

## 0. Rules

- **No paid calls.** `config/budget.yaml` sets `free_only`, so do not change it.
- **One model server at a time,** on port 11434. Stop it with `pkill -x llama-server` only.
  Never use `pkill -f` with a pattern that contains the port or `serve_llamacpp.sh`, because it
  can kill the shell that runs the pipeline.
- **Do not touch the running server.** While `run_64k.sh` runs, do not run other harness modules
  against port 11434. `pytest` is fine.
- **Do not change the 8 GB results.** Leave alone:
  - other models' rows in `runs/e2/scores/*.jsonl`;
  - `experiments/results/` and `paper-local/`;
  - `analysis.run_all`. Do not run it: it rewrites the paper's generated results, and the
    analysis is done on the main machine.
- **Git:**
  - Work on branch `e2-64k-16gb`.
  - Commit as `-c user.name="Fezan Rasool" -c user.email=52468414+fezancs@users.noreply.github.com`.
  - End commit messages with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  - Never force-push, and do not merge into `se4all-2027` or `main`.
- **Record every change from this plan before running,** as a new row in `experiments/DEVIATIONS.md`.
  Examples: a different llama.cpp backend, KV-cache type or window, or a CUDA build.

## 1. System (Ubuntu 22.04 or 24.04 recommended)

You need:
- The NVIDIA proprietary driver, 570 series or newer. RTX 50 cards need at least this.
  `nvidia-smi` must list the RTX 5070 Ti with about 16,300 MiB.
- The Vulkan loader: `sudo apt install -y libvulkan1 vulkan-tools`. `vulkaninfo --summary` should list the GPU.
- Python 3.12 with venv, git, and Node.js 20 (see `docs/LOCAL_SETUP.md`, section 1).
- About 30 GB of free disk.
- Nothing else using the GPU during the run, such as games or GPU-heavy browser tabs.

On Windows, use a Linux install if possible. WSL2 has no usable Vulkan for this. If WSL2 is the
only option, use the CUDA build in step 3 and record it in DEVIATIONS.md.

## 2. Code and Python environment

```bash
git clone https://github.com/fezancs/llm-accessibility-eval.git
cd llm-accessibility-eval
git checkout e2-64k-16gb
cd experiments
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m playwright install --with-deps chromium
npm ci
.venv/bin/python -m pytest -q        # about 10 min; must pass (this suite prints no summary line, check the exit code)
```

## 3. llama.cpp b12004

Use the same build as the 8 GB run: the Vulkan release build of tag `b12004`.

```bash
mkdir -p ~/opt/llama.cpp && cd ~/opt/llama.cpp
# asset from https://github.com/ggml-org/llama.cpp/releases/tag/b12004
#   llama-b12004-bin-ubuntu-vulkan-x64.tar.gz  (check the exact name on that page)
tar -xzf llama-b12004-bin-ubuntu-vulkan-x64.tar.gz      # must give ~/opt/llama.cpp/llama-b12004/llama-server
~/opt/llama.cpp/llama-b12004/llama-server --version      # build 12004, commit 3c809f443
~/opt/llama.cpp/llama-b12004/llama-server --list-devices # must list the RTX 5070 Ti (Vulkan0, ~16 GB)
```

If you install it somewhere else, export `LLAMA_SERVER=/path/to/llama-server`.

**Fallback,** only if Vulkan does not see the card: build the same tag with CUDA. This needs
CUDA toolkit 12.8 or newer for RTX 50 cards. Record the change in DEVIATIONS.md.

```bash
git clone --branch b12004 --depth 1 https://github.com/ggml-org/llama.cpp ~/opt/llama.cpp/src-b12004
cd ~/opt/llama.cpp/src-b12004
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 && cmake --build build -j --target llama-server
export LLAMA_SERVER=~/opt/llama.cpp/src-b12004/build/bin/llama-server
```

## 4. Model files

Put both files in `~/models`, or set `MODELS_DIR`. The repos, file names and SHA-256 hashes are
in `config/models.yaml`, in the `gguf` field of `local-gptoss-20b-64k` and `local-ministral3-8b-64k`.

| File | Hugging Face repo | Size |
|---|---|---|
| `gpt-oss-20b-MXFP4.gguf` | `ggml-org/gpt-oss-20b-GGUF` | 12,109,566,624 bytes |
| `Ministral-3-8B-Instruct-2512-Q4_K_M.gguf` | `mistralai/Ministral-3-8B-Instruct-2512-GGUF` | 5,198,911,904 bytes |

Download from `https://huggingface.co/<repo>/resolve/main/<file>`. Then check that
`sha256sum` matches `models.yaml`. Do not use a file whose hash differs.

## 5. Smoke test (about 10 min)

For each profile, `local-gptoss-20b-64k` and then `local-ministral3-8b-64k`:

```bash
cd ~/llm-accessibility-eval/experiments        # adjust to the clone
local/serve_llamacpp.sh local-gptoss-20b-64k > /tmp/server_test.log 2>&1 &
# wait until http://127.0.0.1:11434/health answers 200 (loading takes up to a minute or two)
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
pkill -x llama-server
```

Expected VRAM:
- gpt-oss: about 13.5–14.5 GiB (weights 11.3 GiB, plus about 1.5 GiB of KV cache at 64K).
- Ministral: about 10 GiB.

If a model does not load or does not fit, stop and report it. Do not lower the window or change
the KV type without a DEVIATIONS.md row.

## 6. Run

```bash
cd ~/llm-accessibility-eval                    # repo root
nohup setsid experiments/local/run_64k.sh > /dev/null 2>&1 &
tail -f experiments/runs/local_pipeline_64k/pipeline.log
```

**What the script does:**
- Records the machine in `runs/local_pipeline_64k/machine.txt`: GPU, driver, llama.cpp build,
  CPU and RAM. It records no host or user name.
- Logs `nvidia-smi` every 10 s to `runs/local_pipeline_64k/gpu_usage.csv`.
- For each model, it:
  1. starts the server;
  2. runs `harness.check_keys`;
  3. runs `harness.e2_run --models <key> --runs 3`, with up to four passes; a later pass replays
     cached responses;
  4. commits and pushes the run data to `origin/e2-64k-16gb`.
- At the end, it stores a compressed copy of the git-ignored raw responses and workspaces of the
  two models: `runs/local_pipeline_64k/e2_64k_raw_workspaces.tar.gz`.
- It is resumable. If the machine restarts, run the same command again and finished steps are
  skipped.
- It starts no model after `CUTOFF`, which defaults to 2026-11-19 18:00 PKT, because the paper
  deadline is 21 Nov 16:59 PKT. Override it only if the main machine says so.

How long it takes is not known yet. On the 8 GB card, one gpt-oss session took about 2.3 h at 32K
with part of its weights in system RAM. Here all weights are on the GPU, but sessions can run
twice as long. The log prints the minutes per step.

## 7. When it finishes

Make sure the last commit is pushed: `git status` should show nothing to push. Then report:

- **Per session,** from `runs/e2/scores/sessions.jsonl` or the `e2_run` output in `~/opt/logs`:
  model, run, completed and planned steps, step at which the context was exhausted, and tool
  calls.
- **The malformed tool-call rate per model.**
- **The contents of `runs/local_pipeline_64k/machine.txt`.**
- **Every failure or deviation,** and the DEVIATIONS.md rows you added.

The analysis and the paper text are done on the main machine.
