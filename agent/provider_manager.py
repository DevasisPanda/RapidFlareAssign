"""
Dual-Provider LLM Failover Manager (Google Gemini 3.5 Flash/Lite <-> Groq Qwen).

Provides:
1. Pydantic AI FallbackModel builder (`gemini-3.5-flash` -> `gemini-3.5-flash-lite` <-> `qwen/qwen3.8-27b`)
   driven by `.env` configuration (`GEMINI_API_KEY`, `GROQ_API_KEY`, `PRIMARY_LLM_PROVIDER`).
2. Response attribution and explicit provider error classification.
"""

from __future__ import annotations

import os
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx
from pydantic_ai.exceptions import FallbackExceptionGroup, ModelAPIError, UnexpectedModelBehavior
from pydantic_ai.models import Model
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.google import GoogleModel, GoogleModelSettings
from pydantic_ai.models.groq import GroqModel, GroqModelSettings
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.groq import GroqProvider


PROVIDER_ERRORS = (ModelAPIError, httpx.HTTPError, TimeoutError, ConnectionError)
RECOVERABLE_ERRORS = (*PROVIDER_ERRORS, FallbackExceptionGroup, UnexpectedModelBehavior)


class CircuitModel(WrapperModel):
    """Per-model circuit for this local process. Only a real request probes recovery."""

    def __init__(self, model: Model, label: str, clock=time.monotonic):
        super().__init__(model)
        self.chain_label, self.clock = label, clock
        self.failures = self.skipped = self.requests = 0
        self.retry_at = 0.0
        self.probing = False
        self.last_ms = None

    def health(self) -> dict:
        seconds = max(0, math.ceil(self.retry_at - self.clock()))
        state = ("probing" if self.probing else "paused" if seconds else "retry on next request" if self.retry_at
                 else "degraded" if self.failures else "available" if self.requests else "untested")
        return {"model": self.chain_label, "state": state, "retry_seconds": seconds, "requests": self.requests,
                "skipped": self.skipped, "consecutive_failures": self.failures, "last_ms": self.last_ms}

    async def request(self, *args, **kwargs):
        started = self.clock()
        if self.probing or self.retry_at > started:
            self.skipped += 1
            raise ConnectionError("Model temporarily paused after repeated failures.")
        probe = self.probing = bool(self.retry_at)
        self.requests += 1
        try:
            response = await self.wrapped.request(*args, **kwargs)
        except PROVIDER_ERRORS:
            self.failures += 1
            if self.failures >= 3 or probe:
                self.retry_at = self.clock() + 60
            raise
        else:
            if probe or not self.retry_at:
                self.failures = 0
                self.retry_at = 0.0
            return response
        finally:
            self.last_ms = round((self.clock() - started) * 1000)
            if probe:
                self.probing = False


def provider_health(model: Optional[Model]) -> list[dict]:
    chain = model.models if isinstance(model, FallbackModel) else [model]
    return [item.health() for item in chain if isinstance(item, CircuitModel)]


def response_identity(response: Any, chain: List[str]) -> Tuple[str, str, bool]:
    """Prefer the serving provider's identity. A custom model ID need not contain its vendor."""
    model = str(getattr(response, "model_name", None) or "unknown")
    provider = str(getattr(response, "provider_name", None) or "").lower()
    if provider.startswith("google"):
        provider = "gemini"
    if not provider:
        provider = next((item.split(":", 1)[0] for item in chain if item.endswith(":" + model)), "unknown")
    primary, _, first_model = (chain[0] if chain else "").partition(":")
    switched = bool(chain and primary != "override" and (provider != primary or
                    (provider == "gemini" and model == DEFAULT_GEMINI_LITE_MODEL and model != first_model)))
    return provider, model, switched


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"
DEFAULT_GEMINI_LITE_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"


def _make_google_settings(model_name: str) -> GoogleModelSettings:
    """Use LOW thinking on Gemini 3.x Flash models for fast tool calling; avoid thinking_config on lite models."""
    if "lite" in model_name.lower() or "2.5" in model_name.lower():
        return GoogleModelSettings(temperature=0.1, timeout=25.0)
    return GoogleModelSettings(
        temperature=0.1,
        timeout=25.0,
        google_thinking_config={"thinking_level": "LOW"},
    )


def _make_groq_settings(model_name: str) -> GroqModelSettings:
    """Disable excessive reasoning bloat and parallel duplicate tool calls on Qwen for fast structured outputs."""
    if "qwen" in model_name.lower():
        return GroqModelSettings(
            temperature=0.1,
            timeout=25.0,
            parallel_tool_calls=False,
            groq_reasoning_effort="none",
        )
    return GroqModelSettings(temperature=0.1, timeout=25.0, parallel_tool_calls=False)


def build_pydantic_ai_model(
    gemini_api_key: Optional[str] = None,
    groq_api_key: Optional[str] = None,
    primary: Optional[str] = None,
    gemini_model_name: Optional[str] = None,
    groq_model_name: Optional[str] = None,
) -> Tuple[Optional[Model], Dict[str, Any]]:
    """
    Construct a Pydantic AI Model or multi-tier FallbackModel from configured API keys.

    Default chain (when both keys present and primary='gemini'):
      gemini-3.5-flash -> gemini-3.5-flash-lite -> groq:qwen/qwen3.8-27b
    """
    g_key = (
        gemini_api_key if gemini_api_key is not None else os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    ).strip()
    q_key = (groq_api_key if groq_api_key is not None else os.getenv("GROQ_API_KEY") or "").strip()

    if g_key.startswith("your_"):
        g_key = ""
    if q_key.startswith("your_"):
        q_key = ""

    pref = (primary or os.getenv("PRIMARY_LLM_PROVIDER", "gemini")).strip().lower()
    g_name = (gemini_model_name or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)).strip()
    q_name = (groq_model_name or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)).strip()

    g_models: List[Model] = []
    if g_key:
        g_prov = GoogleProvider(api_key=g_key)
        g_models.append(GoogleModel(g_name, provider=g_prov, settings=_make_google_settings(g_name)))
        if g_name != DEFAULT_GEMINI_LITE_MODEL:
            g_models.append(
                GoogleModel(
                    DEFAULT_GEMINI_LITE_MODEL,
                    provider=g_prov,
                    settings=_make_google_settings(DEFAULT_GEMINI_LITE_MODEL),
                )
            )

    q_model = GroqModel(q_name, provider=GroqProvider(api_key=q_key), settings=_make_groq_settings(q_name)) if q_key else None

    info: Dict[str, Any] = {
        "gemini_configured": bool(g_key),
        "groq_configured": bool(q_key),
        "primary_preference": pref,
        "gemini_model": g_name,
        "gemini_backup_model": DEFAULT_GEMINI_LITE_MODEL,
        "groq_model": q_name,
        "failover_enabled": bool(g_models and q_model),
    }

    ordered_models: List[Model] = []
    chain_labels: List[str] = []

    if pref == "groq":
        if q_model:
            ordered_models.append(q_model)
            chain_labels.append(f"groq:{q_name}")
        for gm in g_models:
            ordered_models.append(gm)
            chain_labels.append(f"gemini:{gm.model_name}")
    else:
        for gm in g_models:
            ordered_models.append(gm)
            chain_labels.append(f"gemini:{gm.model_name}")
        if q_model:
            ordered_models.append(q_model)
            chain_labels.append(f"groq:{q_name}")

    info["active_chain"] = chain_labels
    ordered_models = [CircuitModel(model, label) for model, label in zip(ordered_models, chain_labels)]

    if len(ordered_models) >= 2:
        fallback_model = FallbackModel(
            ordered_models[0],
            *ordered_models[1:],
            fallback_on=PROVIDER_ERRORS,
        )
        return fallback_model, info

    if len(ordered_models) == 1:
        return ordered_models[0], info

    return None, info
