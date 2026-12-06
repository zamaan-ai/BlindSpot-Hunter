"""Module 4: Multi-VLM Evaluation Adapters (Live APIs + Calibrated Offline Simulators)."""

from __future__ import annotations

import base64
import hashlib
import math
import os
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path

import httpx
import numpy as np

from blindspot_hunter.cache import ResponseCache
from blindspot_hunter.schemas import ConditionRole, ModelPrediction, TaskSpec


def normalize_choice_answer(raw_response: str, answer_choices: list[str]) -> str:
    """Deterministically extract a valid choice from raw VLM text."""
    cleaned = raw_response.strip()
    if not cleaned:
        return "PARSE_ERROR"

    # 1. Exact case-insensitive match
    lowered_map = {c.lower(): c for c in answer_choices}
    if cleaned.lower() in lowered_map:
        return lowered_map[cleaned.lower()]

    # 2. First/last word punctuation-stripped match
    tokens = re.findall(r"[A-Za-z0-9_]+", cleaned.lower())
    for tok in reversed(tokens):
        if tok in lowered_map:
            return lowered_map[tok]
    for tok in tokens:
        if tok in lowered_map:
            return lowered_map[tok]

    # 3. Substring match if unambiguous (exactly one choice appears)
    matches = [c for c in answer_choices if re.search(rf"\b{re.escape(c.lower())}\b", cleaned.lower())]
    if len(matches) == 1:
        return matches[0]

    return "PARSE_ERROR"


class BaseVLMClient(ABC):
    """Abstract VLM client interface."""

    model_id: str
    is_simulated: bool = False

    @abstractmethod
    def query_image(
        self,
        task: TaskSpec,
        temperature: float = 0.0,
        prompt_override: str | None = None,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> str:
        """Send image + question and return raw text response."""


def _post_with_retry(
    url: str,
    payload: dict,
    headers: dict[str, str] | None = None,
    max_retries: int = 5,
    timeout: float = 45.0,
) -> dict:
    """POST JSON with exponential backoff on rate limits (429) and transient 5xx/network errors."""
    min_interval = float(os.environ.get("BLINDSPOT_MIN_INTERVAL_SEC", "0.6"))
    if min_interval > 0:
        time.sleep(min_interval)

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(url, headers=headers, json=payload)
            if resp.status_code in (429, 500, 502, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else (3.0 * (2**attempt))
                if attempt < max_retries:
                    time.sleep(min(delay, 60.0))
                    continue
            resp.raise_for_status()
            return resp.json()
        except (httpx.TimeoutException, httpx.RemoteProtocolError, httpx.HTTPStatusError) as exc:
            last_exc = exc
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code not in (429, 500, 502, 503, 504):
                raise
            if attempt < max_retries:
                time.sleep(min(3.0 * (2**attempt), 60.0))
                continue
            raise
    assert last_exc is not None
    raise last_exc


class GeminiVLMClient(BaseVLMClient):
    """Google Gemini multimodal REST client using GEMINI_API_KEY."""

    def __init__(self, model_id: str = "gemini-2.5-flash", api_key: str | None = None) -> None:
        self.model_id = model_id
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is required for GeminiVLMClient")

    def query_image(
        self,
        task: TaskSpec,
        temperature: float = 0.0,
        prompt_override: str | None = None,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> str:
        img_bytes = Path(task.image_path).read_bytes()
        b64 = base64.b64encode(img_bytes).decode("ascii")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_id}:generateContent?key={self.api_key}"
        )
        gen_cfg: dict = {"temperature": temperature, "maxOutputTokens": max_tokens or 512}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        if "2.5" in self.model_id:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt_override or task.question},
                        {"inline_data": {"mime_type": "image/png", "data": b64}},
                    ]
                }
            ],
            "generationConfig": gen_cfg,
        }
        data = _post_with_retry(url, payload)
        candidates = data.get("candidates", [])
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts", [])
        return " ".join(p.get("text", "") for p in parts).strip()


class OpenAICompatVLMClient(BaseVLMClient):
    """OpenAI / OpenRouter / Groq / Ollama vision-compatible chat-completions client."""

    def __init__(
        self,
        model_id: str,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.api_key = (
            api_key
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("OPENROUTER_API_KEY")
            or os.environ.get("GROQ_API_KEY")
            or ""
        )
        if not base_url:
            if os.environ.get("OPENROUTER_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
                base_url = "https://openrouter.ai/api/v1"
            elif os.environ.get("GROQ_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
                base_url = "https://api.groq.com/openai/v1"
            else:
                base_url = "https://api.openai.com/v1"
        self.base_url = base_url.rstrip("/")
        if not self.api_key and "localhost" not in self.base_url and "127.0.0.1" not in self.base_url:
            raise RuntimeError("API key required for OpenAICompatVLMClient")

    def query_image(
        self,
        task: TaskSpec,
        temperature: float = 0.0,
        prompt_override: str | None = None,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> str:
        img_bytes = Path(task.image_path).read_bytes()
        b64 = base64.b64encode(img_bytes).decode("ascii")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict = {
            "model": self.model_id,
            "temperature": temperature,
            "max_tokens": max_tokens or (384 if json_mode else 128),
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_override or task.question},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        data = _post_with_retry(f"{self.base_url}/chat/completions", payload, headers=headers)
        return data["choices"][0]["message"]["content"].strip()


class CalibratedSimulatedVLMClient(BaseVLMClient):
    """Explicitly labeled offline reference VLM profile with realistic perceptual cliffs.

    Used for zero-cost reproducibility, CI testing, and Adaptive Search benchmarking
    when live API keys are not supplied. Never misrepresented as a live model.
    """

    is_simulated = True

    def __init__(self, profile: str = "sim-prior-heavy") -> None:
        if profile not in ("sim-prior-heavy", "sim-high-res"):
            raise ValueError(f"Unknown simulator profile: {profile}")
        self.model_id = profile

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))

    def _success_probability(self, task: TaskSpec) -> float:
        meta = task.metadata
        is_prior_heavy = self.model_id == "sim-prior-heavy"

        if task.params.get("real_world_pilot"):
            props = set(meta.get("visual_properties", []))
            base = 0.78 if is_prior_heavy else 0.90
            if "close_values" in props:
                base -= 0.14 if is_prior_heavy else 0.06
            if "series_crossing" in props:
                base -= 0.10 if is_prior_heavy else 0.04
            if "small_multiples" in props or "stacked_area" in props:
                base -= 0.12 if is_prior_heavy else 0.05
            return max(0.15, min(0.96, base))

        if task.subtask == "gap_vs_connected":
            gap = float(meta.get("gap_actual_px", 0.0))
            dist = float(meta.get("distractor_count", 1))
            if meta.get("shapely_connected"):
                p = 0.94 - (0.04 * dist if is_prior_heavy else 0.015 * dist)
            else:
                # Perceptual cliff around ~9px for prior-heavy vs ~4.5px for high-res
                cliff = 9.0 if is_prior_heavy else 4.5
                p = self._sigmoid((gap - cliff) * 0.75 - 0.25 * dist)
        elif task.subtask == "intersection_vs_nearmiss":
            if meta.get("shapely_intersect"):
                p = 0.93
            else:
                clr = float(meta.get("edge_distance_px", 10.0))
                cliff = 8.5 if is_prior_heavy else 4.0
                p = self._sigmoid((clr - cliff) * 0.8)
        elif task.subtask == "enclosure_check":
            if meta.get("shapely_inside_closed"):
                p = 0.95
            else:
                arc = float(meta.get("gap_arc_px", 20.0))
                cliff = 22.0 if is_prior_heavy else 11.0
                p = self._sigmoid((arc - cliff) * 0.25)
        elif task.subtask == "legend_swap":
            # Meaningful legend swap triggers strong color-slot prior failure on prior-heavy model
            gap = float(meta.get("bar_gap_delta", 10.0))
            clutter = float(meta.get("clutter_level", 0.2))
            p = self._sigmoid((gap - (8.0 if is_prior_heavy else 4.0)) * 0.45 - 1.5 * clutter)
            if task.condition == ConditionRole.MEANINGFUL and is_prior_heavy:
                p *= 0.48
        elif task.subtask == "truncated_axis":
            # Visual illusion when ratio < 2.0 but visual_pixel_ratio > 2.0
            vis_ratio = float(meta.get("visual_pixel_ratio", 1.5))
            act_ratio = float(meta.get("actual_ratio", 1.2))
            if act_ratio < 2.0 and vis_ratio >= 2.0:
                p = 0.35 if is_prior_heavy else 0.72
            else:
                p = 0.92
        elif task.subtask == "close_bars":
            delta = float(meta.get("delta", 8.0))
            clutter = float(meta.get("clutter_level", 0.2))
            cliff = 7.5 if is_prior_heavy else 4.0
            p = self._sigmoid((delta - cliff) * 0.65 - 1.8 * clutter)
        else:
            p = 0.85

        # Nuisance sensitivity penalty
        if task.condition == ConditionRole.NUISANCE:
            p *= 0.84 if is_prior_heavy else 0.95
        return max(0.05, min(0.98, p))

    def query_image(
        self,
        task: TaskSpec,
        temperature: float = 0.0,
        prompt_override: str | None = None,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> str:
        p = self._success_probability(task)
        # Collision-free SHA-256 seed per (task_id, model_id, temperature, task.seed)
        digest = hashlib.sha256(f"{task.task_id}:{self.model_id}:{temperature:.2f}:{task.seed}".encode("utf-8")).digest()
        seed_int = int.from_bytes(digest[:8], "little") % (2**31)
        rng = np.random.default_rng(seed_int)
        if float(rng.random()) <= p:
            return task.ground_truth
        wrong = [c for c in task.answer_choices if c != task.ground_truth]
        return str(rng.choice(wrong))


def build_vlm_client(model_spec: str) -> BaseVLMClient:
    """Factory resolving simulated profiles or live Gemini / OpenAI-compatible models."""
    if model_spec in ("sim-prior-heavy", "sim-high-res"):
        return CalibratedSimulatedVLMClient(profile=model_spec)
    if model_spec.startswith("gemini"):
        return GeminiVLMClient(model_id=model_spec)
    return OpenAICompatVLMClient(model_id=model_spec)


def evaluate_task_with_cache(
    client: BaseVLMClient,
    task: TaskSpec,
    cache: ResponseCache | None = None,
    temperature: float = 0.0,
) -> ModelPrediction:
    """Evaluate one TaskSpec using disk cache when available."""
    t0 = time.perf_counter()
    cached = False
    error: str | None = None
    raw = ""

    if cache is not None and not client.is_simulated:
        hit = cache.get(task.image_sha256, task.question, client.model_id, temperature)
        if hit is not None:
            raw = hit
            cached = True

    if not cached:
        try:
            raw = client.query_image(task, temperature=temperature)
            if cache is not None and not client.is_simulated:
                cache.set(task.image_sha256, task.question, client.model_id, temperature, raw)
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
            raw = ""

    latency_ms = (time.perf_counter() - t0) * 1000.0
    parsed = normalize_choice_answer(raw, task.answer_choices) if not error else "PARSE_ERROR"
    is_correct = parsed == task.ground_truth

    return ModelPrediction(
        task_id=task.task_id,
        family_id=task.family_id,
        model_id=client.model_id,
        condition=task.condition,
        domain=task.domain,
        subtask=task.subtask,
        raw_response=raw,
        parsed_answer=parsed,
        ground_truth=task.ground_truth,
        is_correct=is_correct,
        latency_ms=round(latency_ms, 2),
        cached=cached,
        error=error,
    )
