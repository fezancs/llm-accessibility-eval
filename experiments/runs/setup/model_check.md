# Model check

| Model | Result | Returned model | Notes |
|---|---|---|---|
| local-qwen3-8b | OK | Qwen3-8B-Q4_K_M |  |
| local-qwen25vl-7b | OK | Qwen2.5-VL-7B-Instruct-Q4_K_M |  |
| local-gemma3-4b | OK | gemma-3-4b-it-Q4_K_M |  |
| local-ministral3-8b | OK | Ministral-3-8B-Instruct-2512-Q4_K_M |  |
| local-gptoss-20b | OK | gpt-oss-20b-MXFP4 |  |
| local-llama31-8b | FAIL | Meta-Llama-3.1-8B-Instruct-Q4_K_M | tools: LLMError: APIError: The model produced output that does not match the expected peg-native format |
| local-qwen25coder-7b | FAIL | Qwen2.5-Coder-7B-Instruct-Q4_K_M | tools: RuntimeError: no tool call (stop_reason end_turn): <response>
  <function name="list_files" arguments="{}"/>
  <text>
    The project workspace contain |
| local-granite4-tiny | OK | granite-4.0-h-tiny-Q4_K_M |  |
