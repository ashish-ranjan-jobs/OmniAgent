"""First-party LLM client over any OpenAI-compatible backend (ADR-0002).

We own retries, timeouts, role routing and JSON parsing explicitly, instead
of hiding them behind a framework integration. Swapping Ollama -> vLLM -> a
commercial API is a .env change (LLM_BASE_URL / LLM_MODEL), not a code change.

Automated fallback (LLM_FALLBACK_ENABLED): when the primary backend fails
after retries, or returns an empty completion, the call retries once on the
fallback backend; the trace records which backend actually served it.
Streaming (stream()) does not fall back mid-stream.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Literal

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    InternalServerError,
    UnprocessableEntityError,
)
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

log = get_logger(__name__)

Role = Literal["fast", "strong"]

_UNSET = object()  # sentinel: "not injected; settings decide"
_STREAM_ERRORS = (APIConnectionError, APITimeoutError, InternalServerError, APIStatusError)


class LLMUnavailableError(RuntimeError):
    """Backend unreachable after retries; surfaces as HTTP 503."""


class _StreamFailure(Exception):
    def __init__(self, exc: Exception, *, sent_any: bool) -> None:
        super().__init__(str(exc))
        self.exc = exc
        self.sent_any = sent_any


@dataclass
class LLMResult:
    text: str
    model: str
    latency_ms: int
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class StreamInfo:
    """Per-call stream metadata populated by LLMClient.stream()."""

    model: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    tokens_estimated: bool = False


def parse_json(text: str) -> dict | list | None:
    """Tolerant JSON extraction: strips markdown fences, finds first JSON value."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned[:4].lower() == "json":
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()
    for start, end in (("{", "}"), ("[", "]")):
        s = cleaned.find(start)
        e = cleaned.rfind(end)
        if s != -1 and e > s:
            try:
                return json.loads(cleaned[s : e + 1])
            except json.JSONDecodeError:
                continue
    return None


def coerce_bool(value: object) -> bool | None:
    """Strict boolean parser: accepts bool, 0/1 int, or yes/no/true/false/1/0 strings."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"true", "yes", "1"}:
            return True
        if norm in {"false", "no", "0"}:
            return False
    return None


class LLMClient:
    """Thin, testable wrapper over the chat-completions endpoint."""

    def __init__(
        self,
        primary: object | None = None,
        fallback: object = _UNSET,
        *,
        temperature: float = 0.2,
    ) -> None:
        s = get_settings()
        self._primary = (
            primary
            if primary is not None
            else AsyncOpenAI(
                base_url=s.llm_base_url,
                api_key=s.llm_api_key,
                timeout=s.llm_timeout_s,
                max_retries=0,  # retry policy is owned here, not by the SDK
            )
        )
        if fallback is _UNSET:
            fallback = (
                AsyncOpenAI(
                    base_url=s.llm_fallback_base_url,
                    api_key=s.llm_fallback_api_key,
                    timeout=s.llm_timeout_s,
                    max_retries=0,
                )
                if s.llm_fallback_enabled
                else None
            )
        self._fallback = fallback
        self._fallback_model = s.llm_fallback_model
        self._roles: dict[str, str] = {"fast": s.llm_fast_model, "strong": s.llm_model}
        self._temperature = temperature
        attempts = max(1, s.llm_max_retries + 1)
        self._chat = self._retried_chat(self._primary, attempts)
        self._fallback_chat = (
            self._retried_chat(self._fallback, attempts) if self._fallback is not None else None
        )

    @classmethod
    def for_endpoint(
        cls,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 120.0,
        *,
        temperature: float = 0.0,
    ) -> LLMClient:
        """Construct a standalone client for an arbitrary OpenAI-compatible endpoint.

        Never uses the fallback backend (used for independent evaluation judges).
        """
        primary = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key or "ollama",
            timeout=timeout_s,
            max_retries=0,
        )
        instance = cls(primary=primary, fallback=None, temperature=temperature)
        instance._roles = {"fast": model, "strong": model}
        return instance

    def model_for(self, role: Role) -> str:
        return self._roles.get(role, self._roles["strong"])

    def _retried_chat(self, client: object, attempts: int):
        async def impl(model: str, system: str, user: str, json_mode: bool):
            kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
            return await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=self._temperature,
                **kwargs,
            )

        return retry(
            retry=retry_if_exception_type(
                (APIConnectionError, APITimeoutError, InternalServerError)
            ),
            stop=stop_after_attempt(attempts),
            wait=wait_exponential_jitter(initial=1, max=8),
            reraise=True,
        )(impl)

    async def _call(self, chat, model: str, system: str, user: str, json_mode: bool):
        try:
            return await chat(model, system, user, json_mode)
        except APIStatusError:
            # Backend rejected json_object mode; degrade gracefully once.
            if not json_mode:
                raise
            return await chat(model, system, user, False)

    async def _complete_with_fallback(
        self, model: str, system: str, user: str, json_mode: bool
    ) -> tuple[object, str]:
        try:
            completion = await self._call(self._chat, model, system, user, json_mode)
        except Exception as exc:
            if self._fallback_chat is None:
                raise LLMUnavailableError(f"LLM backend failed after retries: {exc}") from exc
            return await self._fallback_attempt(system, user, json_mode, cause=str(exc))
        if (
            (completion.choices[0].message.content or "").strip()
            or self._fallback_chat is None
        ):
            return completion, model
        # Primary returned an empty completion: try the fallback once.
        return await self._fallback_attempt(system, user, json_mode, cause="empty completion")

    async def _fallback_attempt(
        self, system: str, user: str, json_mode: bool, cause: str
    ) -> tuple[object, str]:
        log.info("llm_fallback", cause=cause, model=self._fallback_model)
        try:
            completion = await self._call(
                self._fallback_chat, self._fallback_model, system, user, json_mode
            )
        except Exception as exc:
            raise LLMUnavailableError(
                f"LLM backend failed after retries (primary: {cause}; fallback: {exc})"
            ) from exc
        if not (completion.choices[0].message.content or "").strip():
            raise LLMUnavailableError(
                f"LLM backend failed (primary: {cause}; fallback: empty completion)"
            )
        return completion, self._fallback_model

    async def complete(
        self,
        role: Role,
        system: str,
        user: str,
        *,
        json_mode: bool = False,
        trace: list | None = None,
        node: str = "",
    ) -> LLMResult:
        model = self.model_for(role)
        start = time.perf_counter()
        completion, used_model = await self._complete_with_fallback(model, system, user, json_mode)
        latency_ms = int((time.perf_counter() - start) * 1000)
        choice = completion.choices[0]
        usage = completion.usage
        result = LLMResult(
            text=(choice.message.content or "").strip(),
            model=used_model,
            latency_ms=latency_ms,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )
        if trace is not None:
            trace.append(
                {
                    "node": node,
                    "model": used_model,
                    "latency_ms": latency_ms,
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                }
            )
        return result

    async def _open_stream(self, client: object, model: str, system: str, user: str):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        try:
            return await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=self._temperature,
                stream=True,
                stream_options={"include_usage": True},
            )
        except (BadRequestError, UnprocessableEntityError):
            return await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=self._temperature,
                stream=True,
            )

    async def stream(
        self,
        role: Role,
        system: str,
        user: str,
        *,
        info: StreamInfo | None = None,
    ):
        """Yield text deltas; falls back only before the first token is sent.

        Populates the caller-owned `info` object (never stored on `self`),
        keeping concurrent streams on a shared LLMClient isolated.
        """
        model = self.model_for(role)
        if info is not None:
            info.model = model
            info.input_tokens = None
            info.output_tokens = None
            info.tokens_estimated = False

        async def _iter_backend(client: object, used_model: str):
            sent_any = False
            delta_count = 0
            if info is not None:
                info.model = used_model
            try:
                response = await self._open_stream(client, used_model, system, user)
                async for event in response:
                    usage = getattr(event, "usage", None)
                    if usage is not None and info is not None:
                        info.input_tokens = getattr(usage, "prompt_tokens", 0) or 0
                        info.output_tokens = getattr(usage, "completion_tokens", 0) or 0
                        info.tokens_estimated = False
                    choices = getattr(event, "choices", None) or []
                    delta = choices[0].delta if choices else None
                    if delta is not None and delta.content:
                        sent_any = True
                        delta_count += 1
                        yield delta.content
            except _STREAM_ERRORS as exc:
                raise _StreamFailure(exc, sent_any=sent_any) from exc
            if info is not None and info.output_tokens is None:
                info.input_tokens = 0
                info.output_tokens = delta_count
                info.tokens_estimated = True

        try:
            async for token in _iter_backend(self._primary, model):
                yield token
        except _StreamFailure as primary_err:
            if primary_err.sent_any or self._fallback is None:
                raise LLMUnavailableError(
                    f"LLM stream failed: {primary_err.exc}"
                ) from primary_err.exc
            log.info(
                "llm_stream_fallback",
                cause=str(primary_err.exc),
                model=self._fallback_model,
            )
            try:
                async for token in _iter_backend(self._fallback, self._fallback_model):
                    yield token
            except _StreamFailure as fb_err:
                raise LLMUnavailableError(
                    f"LLM stream failed (primary: {primary_err.exc}; fallback: {fb_err.exc})"
                ) from fb_err.exc

    async def ping(self) -> bool:
        try:
            await self._primary.models.list()
            return True
        except Exception:
            return False


def resolve_judge_config(s: Settings | None = None) -> tuple[dict, dict]:
    """Resolve judge connection config and provenance metadata in one place.

    Used by both `build_judge_client` and `ragas_adapter` so main eval runs and
    RAGAS always execute against and report the exact same judge model/endpoint.
    """
    cfg = s or get_settings()
    custom_url = cfg.eval_judge_base_url.strip()
    custom_model = cfg.eval_judge_model.strip()
    custom_key = cfg.eval_judge_api_key.strip()
    declared_family = cfg.eval_judge_family.strip()

    base_url = custom_url or cfg.llm_base_url
    model = custom_model or cfg.llm_model
    api_key = custom_key or cfg.llm_api_key or "ollama"
    timeout_s = cfg.eval_judge_timeout_s or cfg.llm_timeout_s

    using_custom = bool(custom_url or custom_model)
    if not using_custom:
        family = declared_family or cfg.llm_family
        same_family: bool | None = True
    else:
        same_model = model in {cfg.llm_model.strip(), cfg.llm_fast_model.strip()}
        if same_model:
            family = declared_family or cfg.llm_family
            same_family = True
        elif not declared_family:
            family = "unknown"
            same_family = None
        else:
            family = declared_family
            same_family = family.lower() == cfg.llm_family.strip().lower()

    conn = {
        "base_url": base_url,
        "api_key": api_key,
        "model": model,
        "timeout_s": timeout_s,
    }
    meta = {
        "model": model,
        "family": family,
        "family_declared": bool(declared_family),
        "same_family_judge": same_family,
    }
    return conn, meta


def build_judge_client(s: Settings | None = None) -> tuple[LLMClient, dict]:
    """Build the evaluation judge client and metadata from resolved config."""
    conn, meta = resolve_judge_config(s)
    client = LLMClient.for_endpoint(
        conn["base_url"],
        conn["api_key"],
        conn["model"],
        conn["timeout_s"],
        temperature=0.0,
    )
    return client, meta
