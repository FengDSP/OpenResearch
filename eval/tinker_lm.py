"""
lm-evaluation-harness LM wrapper for Tinker's SamplingClient.

Wraps Tinker's API so that lm_eval can use it as a model backend
for standardized benchmarks like GSM8K, MMLU, etc.

Requires: TINKER_API_KEY env var to be set.
"""

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from tinker import ServiceClient, types

logger = logging.getLogger(__name__)


@register_model("tinker")
class TinkerLM(LM):
    def __init__(
        self,
        model: str = "Qwen/Qwen3-30B-A3B",
        batch_size: int = 32,
        log_path: str | None = None,
        **kwargs,
    ):
        super().__init__()
        self._model_name = model
        self._batch_size = batch_size
        self._request_counter = 0
        self._log_file = None

        if log_path:
            path = Path(log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = open(path, "a")
            logger.info("JSONL logging to %s", path)

        logger.info("Initializing TinkerLM with model=%s, batch_size=%d", model, batch_size)
        self._client = ServiceClient()
        self._sampling_client = self._client.create_sampling_client(base_model=model)
        self._tokenizer = self._sampling_client.get_tokenizer()
        logger.info("TinkerLM ready")

    def _log_jsonl(self, entry: dict) -> None:
        if self._log_file:
            self._log_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._log_file.flush()

    def _next_id(self, prefix: str) -> str:
        self._request_counter += 1
        return f"{prefix}_{self._request_counter}"

    @property
    def eot_token_id(self):
        return self._tokenizer.eos_token_id

    @property
    def max_length(self):
        return 4096

    @property
    def max_gen_toks(self):
        return 512

    @property
    def batch_size(self):
        return self._batch_size

    @property
    def device(self):
        return "tinker_api"

    @property
    def tokenizer_name(self):
        return self._model_name

    def tok_encode(self, string: str) -> list[int]:
        return self._tokenizer.encode(string, add_special_tokens=False)

    def tok_decode(self, tokens: list[int]) -> str:
        return self._tokenizer.decode(tokens)

    def generate_until(self, requests: list[Instance]) -> list[str]:
        """Generate text until a stop condition is met."""
        logger.info("generate_until: %d requests", len(requests))
        results = []

        for i in range(0, len(requests), self._batch_size):
            batch = requests[i : i + self._batch_size]
            futures = []
            req_meta = []

            for req in batch:
                context, gen_kwargs = req.args
                until = gen_kwargs.get("until", [])
                max_gen_toks = gen_kwargs.get("max_gen_toks", self.max_gen_toks)

                logger.debug(
                    "REQ generate_until: prompt_len=%d, max_tokens=%d, stop=%s, prompt_tail=...%s",
                    len(context), max_gen_toks, until, context[-200:],
                )

                encoded = types.ModelInput.from_ints(self.tok_encode(context))
                params = types.SamplingParams(
                    max_tokens=max_gen_toks,
                    temperature=0.0,
                    stop=until if until else None,
                )
                t0 = time.monotonic()
                future = self._sampling_client.sample(
                    prompt=encoded,
                    sampling_params=params,
                    num_samples=1,
                )
                futures.append(future)
                req_meta.append((context, max_gen_toks, until, t0))

            for j, future in enumerate(futures):
                response = future.result()
                latency_ms = round((time.monotonic() - req_meta[j][3]) * 1000)
                seq = response.sequences[0]
                text = self._tokenizer.decode(seq.tokens)
                context, max_gen_toks, until, _ = req_meta[j]
                prompt_tokens = len(self.tok_encode(context))
                completion_tokens = len(seq.tokens)

                logger.debug(
                    "RES generate_until[%d]: stop_reason=%s, tokens=%d, text=%.200s",
                    i + j, seq.stop_reason, completion_tokens, text,
                )

                custom_id = self._next_id("gen")
                self._log_jsonl({
                    "custom_id": custom_id,
                    "request": {
                        "model": self._model_name,
                        "messages": [{"role": "user", "content": context}],
                        "max_tokens": max_gen_toks,
                        "temperature": 0.0,
                        "stop": until if until else None,
                    },
                    "response": {
                        "id": custom_id,
                        "model": self._model_name,
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": seq.stop_reason,
                        }],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        },
                    },
                    "metadata": {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "method": "generate_until",
                        "latency_ms": latency_ms,
                    },
                })
                results.append(text)

        logger.info("generate_until: done, %d results", len(results))
        return results

    def loglikelihood(self, requests: list[Instance]) -> list[tuple[float, bool]]:
        """Compute log-likelihood of continuation given context."""
        logger.info("loglikelihood: %d requests", len(requests))
        results = []

        for i in range(0, len(requests), self._batch_size):
            batch = requests[i : i + self._batch_size]
            futures = []

            for req in batch:
                context, continuation = req.args
                full_text = context + continuation
                logger.debug(
                    "REQ loglikelihood: context_len=%d, continuation_len=%d, continuation=%.100s",
                    len(context), len(continuation), continuation,
                )
                encoded = types.ModelInput.from_ints(self.tok_encode(full_text))
                t0 = time.monotonic()
                future = self._sampling_client.compute_logprobs(prompt=encoded)
                context_len = len(self.tok_encode(context))
                futures.append((future, context_len, context, continuation, t0))

            for j, (future, context_len, context, continuation, t0) in enumerate(futures):
                logprobs = future.result()
                latency_ms = round((time.monotonic() - t0) * 1000)
                continuation_logprobs = logprobs[context_len:]
                total_logprob = sum(lp for lp in continuation_logprobs if lp is not None)

                is_greedy = all(
                    lp is not None and lp > -0.001
                    for lp in continuation_logprobs
                )
                logger.debug(
                    "RES loglikelihood[%d]: logprob=%.4f, is_greedy=%s, continuation_tokens=%d",
                    i + j, total_logprob, is_greedy, len(continuation_logprobs),
                )

                self._log_jsonl({
                    "custom_id": self._next_id("ll"),
                    "request": {
                        "model": self._model_name,
                        "prompt": context,
                        "continuation": continuation,
                    },
                    "response": {
                        "logprob": total_logprob,
                        "is_greedy": is_greedy,
                        "continuation_tokens": len(continuation_logprobs),
                    },
                    "metadata": {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "method": "loglikelihood",
                        "latency_ms": latency_ms,
                    },
                })
                results.append((total_logprob, is_greedy))

        logger.info("loglikelihood: done, %d results", len(results))
        return results

    def loglikelihood_rolling(self, requests: list[Instance]) -> list[tuple[float]]:
        """Compute rolling log-likelihood (perplexity) over full text."""
        logger.info("loglikelihood_rolling: %d requests", len(requests))
        results = []

        for i in range(0, len(requests), self._batch_size):
            batch = requests[i : i + self._batch_size]
            futures = []

            for req in batch:
                (text,) = req.args
                logger.debug("REQ loglikelihood_rolling: text_len=%d", len(text))
                encoded = types.ModelInput.from_ints(self.tok_encode(text))
                t0 = time.monotonic()
                future = self._sampling_client.compute_logprobs(prompt=encoded)
                futures.append((future, text, t0))

            for j, (future, text, t0) in enumerate(futures):
                logprobs = future.result()
                latency_ms = round((time.monotonic() - t0) * 1000)
                total = sum(lp for lp in logprobs if lp is not None)
                logger.debug(
                    "RES loglikelihood_rolling[%d]: logprob=%.4f, tokens=%d",
                    i + j, total, len(logprobs),
                )

                self._log_jsonl({
                    "custom_id": self._next_id("llr"),
                    "request": {
                        "model": self._model_name,
                        "text": text,
                    },
                    "response": {
                        "logprob": total,
                        "num_tokens": len(logprobs),
                    },
                    "metadata": {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "method": "loglikelihood_rolling",
                        "latency_ms": latency_ms,
                    },
                })
                results.append((total,))

        logger.info("loglikelihood_rolling: done, %d results", len(results))
        return results
