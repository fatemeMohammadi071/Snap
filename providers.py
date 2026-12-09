"""The providers in providers.json, and one OpenAI client for each of them."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI

TIMEOUT_SECONDS = 30.0


class MissingKeyError(Exception):
    """The environment variable that holds a provider's key is missing or empty."""


@dataclass
class Provider:
    name: str
    base_url: str
    api_key_env: str
    model: str
    input_per_million: float
    output_per_million: float


def load_providers(path: str | Path) -> list[Provider]:
    items = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(items, list):
        raise ValueError("providers file must contain a JSON list")
    
    providers: list[Provider] = []
    seen: set[str] = set()

    for item in items:
        provider = Provider(
            name=item["name"],
            base_url=item["base_url"].rstrip("/"),
            api_key_env=item["api_key_env"],
            model=item["model"],
            input_per_million=item["input_per_million"],
            output_per_million=item["output_per_million"],
        )

        if provider.name in seen:
            raise ValueError(f"duplicate provider name: {provider.name}")

        seen.add(provider.name)

        if provider.input_per_million < 0 | provider.output_per_million < 0:
            raise ValueError(f"negative price for {provider.name}")
        
        providers.append(provider)

    return providers


def make_client(provider: Provider) -> OpenAI:
    # TODO: step 2
    raise NotImplementedError
