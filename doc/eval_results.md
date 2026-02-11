# GSM8K Evaluation Results

All evaluations run via [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) with [Tinker](https://docs.thinkingmachines.ai/) as the model backend.

## Strict Match (%)

| Model | 0-shot | 1-shot | 3-shot |
|-------|--------|--------|--------|
| Qwen3-30B-A3B | 0.0 * | — | — |
| Qwen3-30B-A3B-Instruct-2507 | 0.0 * | 94.0 * | 92.0 * |
| Qwen3-4B-Instruct-2507 | 0.0 * | — | — |
| Llama-3.1-8B-Instruct | 0.0 | 54.8 | 70.0 * |

## Flexible Extract (%)

| Model | 0-shot | 1-shot | 3-shot |
|-------|--------|--------|--------|
| Qwen3-30B-A3B | 42.0 * | — | — |
| Qwen3-30B-A3B-Instruct-2507 | 82.0 * | 94.0 * | 94.0 * |
| Qwen3-4B-Instruct-2507 | 86.0 * | — | — |
| Llama-3.1-8B-Instruct | 26.7 | 72.0 | 72.0 * |

`*` = estimated from 50 samples. Unmarked = full test set (1319 samples).
