import os
from collections import defaultdict
from typing import Dict, Iterable, List

import backoff
import openai

_openai_usage = {"completion_tokens": 0, "prompt_tokens": 0}
_vllm_usage: Dict[str, Dict[str, int]] = defaultdict(lambda: {"completion_tokens": 0, "prompt_tokens": 0})
_vllm_engines = {}


api_key = os.getenv("OPENAI_API_KEY", "")
if api_key != "":
    openai.api_key = api_key
else:
    print("Warning: OPENAI_API_KEY is not set")

api_base = os.getenv("OPENAI_API_BASE", "")
if api_base != "":
    print("Warning: OPENAI_API_BASE is set to {}".format(api_base))
    openai.api_base = api_base


@backoff.on_exception(backoff.expo, openai.APIError)
def completions_with_backoff(**kwargs):
    return openai.ChatCompletion.create(**kwargs)


def gpt(prompt, model="gpt-4", temperature=0.7, max_tokens=1000, n=1, stop=None) -> list:
    messages = [{"role": "user", "content": prompt}]
    return chatgpt(messages, model=model, temperature=temperature, max_tokens=max_tokens, n=n, stop=stop)


def chatgpt(messages, model="gpt-4", temperature=0.7, max_tokens=1000, n=1, stop=None) -> list:
    if model.startswith("local:"):        
        local_model = model.split("local:", 1)[1]
        return _chat_with_vllm(messages, local_model, temperature=temperature, max_tokens=max_tokens, n=n, stop=stop)
    else:
        return _chat_with_openai(messages, model=model, temperature=temperature, max_tokens=max_tokens, n=n, stop=stop)


def gpt_usage(backend="gpt-4"):
    if backend.startswith("local:"):
        model_name = backend.split("local:", 1)[1]
        usage = _vllm_usage[model_name]
        return {"completion_tokens": usage["completion_tokens"], "prompt_tokens": usage["prompt_tokens"], "cost": 0.0}

    completion_tokens = _openai_usage["completion_tokens"]
    prompt_tokens = _openai_usage["prompt_tokens"]
    cost = 0.0
    if backend == "gpt-4":
        cost = completion_tokens / 1000 * 0.06 + prompt_tokens / 1000 * 0.03
    elif backend == "gpt-3.5-turbo":
        cost = completion_tokens / 1000 * 0.002 + prompt_tokens / 1000 * 0.0015
    elif backend == "gpt-4o":
        cost = completion_tokens / 1000 * 0.00250 + prompt_tokens / 1000 * 0.01
    return {"completion_tokens": completion_tokens, "prompt_tokens": prompt_tokens, "cost": cost}


def _chat_with_openai(messages, model, temperature, max_tokens, n, stop):
    outputs: List[str] = []
    remaining = n
    while remaining > 0:
        cnt = min(remaining, 20)
        remaining -= cnt
        res = completions_with_backoff(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            n=cnt,
            stop=stop,
        )
        outputs.extend([choice.message.content for choice in res.choices])
        _openai_usage["completion_tokens"] += res.usage.completion_tokens
        _openai_usage["prompt_tokens"] += res.usage.prompt_tokens
    return outputs


def _chat_with_vllm(messages, model_name, temperature, max_tokens, n, stop):
    prompt = _messages_to_prompt(messages)
    engine = _get_vllm_engine(model_name)
    sampling_params = _build_sampling_params(temperature, max_tokens, n, stop)
    request_outputs = engine.generate([prompt], sampling_params=sampling_params)
    outputs: List[str] = []
    for result in request_outputs:
        _vllm_usage[model_name]["prompt_tokens"] += len(result.prompt_token_ids)
        for completion in result.outputs:
            outputs.append(completion.text)
            _vllm_usage[model_name]["completion_tokens"] += len(completion.token_ids)
    return outputs


def _messages_to_prompt(messages: Iterable[Dict[str, str]]) -> str:
    messages = list(messages)
    if len(messages) == 1 and messages[0].get("role") == "user":
        return messages[0].get("content", "")
    ordered = []
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        ordered.append(f"{role}: {content}")
    return "\n".join(ordered)


def _build_sampling_params(temperature, max_tokens, n, stop):
    from vllm import SamplingParams

    stop_sequences = None
    if stop:
        stop_sequences = stop if isinstance(stop, (list, tuple)) else [stop]
    return SamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
        n=n,
        stop=stop_sequences,
    )


def _get_vllm_engine(model_name):
    engine = _vllm_engines.get(model_name)
    if engine is not None:
        return engine

    from vllm import LLM

    max_model_len = int(os.getenv("VLLM_MAX_MODEL_LEN", "10000"))
    # tensor_parallel = int(os.getenv("VLLM_TENSOR_PARALLEL_SIZE", "1"))
    # dtype = os.getenv("VLLM_DTYPE", "auto")
    # trust_remote_code = os.getenv("VLLM_TRUST_REMOTE_CODE", "1").lower() not in {"0", "false"}

    engine = LLM(
        model=model_name,
        max_model_len=max_model_len,
        # tensor_parallel_size=tensor_parallel,
        # dtype=dtype,
        # trust_remote_code=trust_remote_code,
    )
    _vllm_engines[model_name] = engine
    return engine
