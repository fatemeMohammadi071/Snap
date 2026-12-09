"""Ask every provider the same driver questions and measure what each answer costs and how long it takes."""

from __future__ import annotations

import time
from dataclasses import dataclass

import openai
from openai import OpenAI

from providers import Provider

SYSTEM_PROMPT = "You are the support assistant for Snapp drivers. Answer in Persian, briefly and politely."
TEMPERATURE = 0.0
MAX_TOKENS = 300


@dataclass
class Answer:
    provider: str
    text: str
    input_tokens: int
    output_tokens: int
    cost: float
    latency_ms: float


def ask(provider: Provider, client: OpenAI, question: str) -> Answer:
    start = time.perf_counter()

    response = client.chat.completions.create(
        model=provider.model,
        messages= [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question.strip()},
        ],
        temperature=TEMPERATURE,
        max_completion_tokens=MAX_TOKENS
    )

    end = time.perf_counter()
    latency_ms = (end - start) * 1000
    
    input_tokens = response.usage.prompt_tokens
    output_tokens = response.usage.completion_tokens
    cost = (input_tokens * provider.input_per_million + output_tokens * provider.output_per_million) / 1_000_000

    return Answer(
        provider=provider.name,
        text=(response.choices[0].message.content or "").strip(),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost=round(cost, 2),
        latency_ms=latency_ms
    )


def benchmark(providers: list[Provider], clients: dict[str, OpenAI], questions: list[str]) -> list[dict]:
    # TODO: step 5
    raise NotImplementedError
