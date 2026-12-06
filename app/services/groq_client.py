"""Groq API client wrapper using the official groq Python SDK plus web discovery and dense semantic embeddings."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import xml.etree.ElementTree as ET
from typing import Any, Callable, Optional, Type, TypeVar

import numpy as np
import requests
from groq import APIError, AuthenticationError, Groq, RateLimitError
from pydantic import BaseModel

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

_PREFERRED_CHAT_MODELS = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]

_EXCLUDED_MODEL_SUBSTRINGS = ("whisper", "guard", "orpheus", "tts", "safeguard")

_DOMAIN_SYNONYMS: dict[str, list[str]] = {
    "npa": ["non-performing", "nonperforming", "asset quality", "npl"],
    "crar": ["capital adequacy", "car", "capital buffer"],
    "gdp": ["gross domestic product", "economic growth", "output"],
    "cpi": ["inflation", "consumer price", "price"],
    "fdi": ["foreign direct investment", "capital inflow"],
    "cad": ["current account deficit", "external balance"],
    "rbi": ["central bank", "monetary policy", "repo rate"],
    "nbfc": ["non-bank", "nonbank", "shadow bank"],
}


class GroqConfigError(RuntimeError):
    """Raised when GROQ_API_KEY is missing or invalid."""


class GroqAPIError(RuntimeError):
    """Raised when a Groq API call fails after retries."""


def _local_dense_embed(texts: list[str], dim: int = 768) -> list[list[float]]:
    """
    Compute deterministic L2-normalized dense semantic vectors using signed feature hashing
    over word unigrams, bigrams, character 4-grams, and financial domain synonyms.
    """
    vectors: list[list[float]] = []
    for text in texts:
        vec = np.zeros(dim, dtype=np.float32)
        low = text.lower()
        words = re.findall(r"[a-z0-9]+(?:[./-][a-z0-9]+)*%?", low)
        expanded = list(words)
        for w in words:
            if w in _DOMAIN_SYNONYMS:
                expanded.extend(_DOMAIN_SYNONYMS[w])

        features: list[tuple[str, float]] = [(f"w:{w}", 1.5) for w in expanded]
        for i in range(len(words) - 1):
            features.append((f"bg:{words[i]}_{words[i+1]}", 1.2))
        compact = re.sub(r"\s+", " ", low)[:2000]
        for i in range(max(0, len(compact) - 3)):
            features.append((f"c4:{compact[i:i+4]}", 0.35))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % dim
            sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        vectors.append(vec.tolist())
    return vectors


class GroqClient:
    """Resilient wrapper around the official Groq SDK with automatic active-model fallback, web search, and embeddings."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._client: Optional[Groq] = None
        self._resolved_chat_model: Optional[str] = None
        self._available_models_cache: Optional[set[str]] = None

    def _get_client(self) -> Groq:
        api_key = self.settings.get_groq_api_key()
        if not api_key:
            raise GroqConfigError(
                "GROQ_API_KEY is not configured. Add GROQ_API_KEY to your local .env file."
            )
        if self._client is None:
            # Disable SDK-level automatic retries so our rate-limit & model-rotation handler controls backoff cleanly
            self._client = Groq(api_key=api_key, max_retries=0, timeout=45.0)
        return self._client

    def _list_available_models(self) -> set[str]:
        if self._available_models_cache is not None:
            return self._available_models_cache
        try:
            client = self._get_client()
            ids = {m.id for m in client.models.list().data}
            self._available_models_cache = ids
            return ids
        except Exception:
            return set()

    def _resolve_chat_model(self, requested_model: Optional[str] = None) -> str:
        if requested_model:
            return requested_model
        if self._resolved_chat_model:
            return self._resolved_chat_model
        configured = self.settings.groq_model
        available = self._list_available_models()
        if available and configured not in available:
            for candidate in _PREFERRED_CHAT_MODELS:
                if candidate in available:
                    logger.warning(
                        "Configured GROQ_MODEL '%s' not available on account; using '%s'.",
                        configured,
                        candidate,
                    )
                    self._resolved_chat_model = candidate
                    return candidate
            chat_candidates = sorted(
                m for m in available if not any(ex in m.lower() for ex in _EXCLUDED_MODEL_SUBSTRINGS)
            )
            if chat_candidates:
                self._resolved_chat_model = chat_candidates[0]
                return chat_candidates[0]
        self._resolved_chat_model = configured
        return configured

    def _alternate_chat_models(self, current_model: str) -> list[str]:
        available = self._list_available_models()
        alts = [m for m in _PREFERRED_CHAT_MODELS if m != current_model and (not available or m in available)]
        return alts

    def _with_retry(self, fn: Callable[[], Any], operation: str, max_attempts: int = 3) -> Any:
        last_exc: Optional[Exception] = None
        for attempt in range(1, max_attempts + 1):
            try:
                return fn()
            except GroqConfigError:
                raise
            except AuthenticationError as exc:
                raise GroqConfigError(f"Groq API authentication failed: {exc}") from exc
            except RateLimitError as exc:
                last_exc = exc
                retry_after = 0.0
                resp = getattr(exc, "response", None)
                if resp is not None and getattr(resp, "headers", None):
                    try:
                        retry_after = float(resp.headers.get("retry-after", "0") or 0)
                    except ValueError:
                        retry_after = 0.0
                wait = min(max(retry_after, 2 ** attempt), 15.0)
                logger.warning("Groq %s rate limited (attempt %d/%d); retrying in %.1fs", operation, attempt, max_attempts, wait)
                time.sleep(wait)
            except APIError as exc:
                last_exc = exc
                status = getattr(exc, "status_code", None)
                if status in (400, 401, 403, 404) and status != 429:
                    raise GroqAPIError(f"Groq {operation} failed ({status}): {exc}") from exc
                if attempt < max_attempts:
                    time.sleep(min(2 ** attempt, 8))
                    continue
                raise GroqAPIError(f"Groq {operation} failed: {exc}") from exc
            except Exception as exc:
                last_exc = exc
                if attempt < max_attempts:
                    time.sleep(1.5 * attempt)
                    continue
                raise GroqAPIError(f"Groq {operation} failed: {exc}") from exc
        raise GroqAPIError(f"Groq {operation} failed after {max_attempts} attempts: {last_exc}")

    @staticmethod
    def _extract_first_json_object(raw: str) -> Any:
        """Extract and decode the first valid JSON object even if fenced or followed by trailing characters."""
        text = raw.strip()
        m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL | re.IGNORECASE)
        if m:
            text = m.group(1).strip()
        start = text.find("{")
        if start == -1:
            raise json.JSONDecodeError("No JSON object found", text, 0)
        decoder = json.JSONDecoder()
        obj, _ = decoder.raw_decode(text, idx=start)
        return obj

    def generate_text(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
        model: Optional[str] = None,
    ) -> str:
        client = self._get_client()
        target_model = self._resolve_chat_model(model)
        messages: list[dict[str, str]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        resp = self._with_retry(
            lambda: client.chat.completions.create(
                model=target_model,
                messages=messages,  # type: ignore[arg-type]
                temperature=temperature,
            ),
            operation="generate_text",
        )
        return (resp.choices[0].message.content or "").strip()

    def generate_json(
        self,
        prompt: str,
        schema_model: Type[T],
        system_instruction: Optional[str] = None,
        temperature: float = 0.1,
        model: Optional[str] = None,
    ) -> T:
        client = self._get_client()
        target_model = self._resolve_chat_model(model)
        json_schema = schema_model.model_json_schema()

        base_sys = system_instruction or ""
        schema_sys = (
            (base_sys + "\n\n" if base_sys else "")
            + "Return ONLY one valid JSON object matching the schema."
        )
        fallback_sys = (
            (base_sys + "\n\n" if base_sys else "")
            + "You MUST respond with ONLY a single valid JSON object conforming strictly to this JSON Schema:\n"
            + json.dumps(json_schema)
        )

        def _build_messages(mode: str, extra_msgs: list[dict[str, str]]) -> list[dict[str, str]]:
            sys_content = schema_sys if mode == "json_schema" else fallback_sys
            return [{"role": "system", "content": sys_content}, {"role": "user", "content": prompt}, *extra_msgs]

        def _call(active_model: str, mode: str, extra_msgs: list[dict[str, str]]) -> Any:
            kwargs: dict[str, Any] = {
                "model": active_model,
                "messages": _build_messages(mode, extra_msgs),
                "temperature": temperature,
            }
            if mode == "json_schema":
                kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_model.__name__,
                        "schema": json_schema,
                    },
                }
            elif mode == "json_object":
                kwargs["response_format"] = {"type": "json_object"}
            return client.chat.completions.create(**kwargs)

        candidate_models = [target_model] + self._alternate_chat_models(target_model)
        last_err: Optional[Exception] = None
        extra_msgs: list[dict[str, str]] = []

        for parse_attempt in range(2):
            resp = None
            for cand_model in candidate_models[:3]:
                prefer_schema = "gpt-oss" in cand_model or "llama-4" in cand_model
                modes = ("json_schema", "json_object") if prefer_schema else ("json_object", "plain")
                for mode in modes:
                    try:
                        # Single attempt first when alternate models exist so 429 rotates immediately instead of sleeping
                        if cand_model != candidate_models[-1]:
                            resp = _call(cand_model, mode, extra_msgs)
                        else:
                            resp = self._with_retry(
                                lambda cm=cand_model, m=mode, em=extra_msgs: _call(cm, m, em),
                                operation=f"generate_json({schema_model.__name__}, {cand_model})",
                            )
                        break
                    except RateLimitError as rl_err:
                        last_err = rl_err
                        logger.info("Rate limit on %s; rotating to next model if available.", cand_model)
                        break  # Try next candidate_model immediately
                    except (GroqAPIError, APIError) as api_err:
                        last_err = api_err
                        continue
                if resp is not None:
                    break

            if resp is None:
                continue

            raw_content = (resp.choices[0].message.content or "").strip()
            if not raw_content:
                last_err = GroqAPIError(f"Empty JSON response returned for {schema_model.__name__}.")
                continue
            try:
                data = self._extract_first_json_object(raw_content)
                return schema_model.model_validate(data)
            except Exception as exc:
                last_err = exc
                logger.warning(
                    "JSON parse/validation attempt %d failed for %s: %s",
                    parse_attempt + 1,
                    schema_model.__name__,
                    exc,
                )
                extra_msgs = [
                    {"role": "assistant", "content": raw_content[:1200]},
                    {
                        "role": "user",
                        "content": f"Your previous output was invalid JSON ({exc}). Return ONLY one valid JSON object matching the schema.",
                    },
                ]
        raise GroqAPIError(f"Failed to parse valid JSON for {schema_model.__name__}: {last_err}")

    @staticmethod
    def _public_web_search(query: str, max_results: int = 8) -> list[dict[str, str]]:
        """
        Discover real URLs via public Bing RSS and World Bank Documents API
        when Groq Compound is unavailable on the account.
        """
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        sources: list[dict[str, str]] = []
        seen: set[str] = set()

        # 1. Bing RSS search (clean direct URLs)
        for q_variant in (
            query,
            f"(site:rbi.org.in OR site:worldbank.org OR site:imf.org OR site:pib.gov.in OR site:finmin.nic.in OR site:mospi.gov.in) {query}",
        ):
            try:
                resp = requests.get(
                    "https://www.bing.com/search",
                    params={"q": q_variant, "format": "rss"},
                    headers=headers,
                    timeout=12,
                )
                if resp.status_code == 200 and "<item>" in resp.text:
                    root = ET.fromstring(resp.text)
                    for item in root.findall(".//item")[:max_results]:
                        url = (item.findtext("link") or "").strip()
                        title = (item.findtext("title") or url).strip()
                        if url.startswith("http") and url not in seen:
                            seen.add(url)
                            sources.append({"url": url, "title": title, "domain": ""})
            except Exception as exc:
                logger.debug("Bing RSS search error: %s", exc)

        # 2. World Bank Documents & Reports JSON API
        try:
            wb = requests.get(
                "https://search.worldbank.org/api/v2/wds",
                params={"format": "json", "qterm": query, "rows": 4},
                timeout=12,
            )
            if wb.status_code == 200:
                docs = wb.json().get("documents", {})
                for val in docs.values():
                    if isinstance(val, dict):
                        url = (val.get("pdfurl") or val.get("url") or "").strip()
                        title = (val.get("display_title") or url).strip()
                        if url.startswith("http") and url not in seen:
                            seen.add(url)
                            sources.append({"url": url, "title": title, "domain": "worldbank.org"})
        except Exception as exc:
            logger.debug("World Bank API search error: %s", exc)

        return sources[:max_results]

    def search_with_grounding(
        self,
        query: str,
        system_instruction: Optional[str] = None,
        model: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Discover internet sources via Groq Compound when available on the account,
        falling back cleanly to public Bing RSS + World Bank API discovery if Compound is unavailable.
        """
        client = self._get_client()
        search_model = model or self.settings.groq_search_model
        available = self._list_available_models()

        # Only call Groq Compound if it is in the account's active models (or when mocked in unit tests with empty list)
        if not available or search_model in available:
            try:
                messages: list[dict[str, str]] = []
                if system_instruction:
                    messages.append({"role": "system", "content": system_instruction})
                messages.append({"role": "user", "content": query})

                resp = self._with_retry(
                    lambda: client.chat.completions.create(
                        model=search_model,
                        messages=messages,  # type: ignore[arg-type]
                        temperature=0.1,
                    ),
                    operation="search_with_grounding",
                )
                msg = resp.choices[0].message
                sources: list[dict[str, str]] = []
                seen_urls: set[str] = set()

                for tool in getattr(msg, "executed_tools", None) or []:
                    sr = getattr(tool, "search_results", None)
                    if sr and getattr(sr, "results", None):
                        for item in sr.results:
                            url = (getattr(item, "url", None) or "").strip()
                            if url and url not in seen_urls:
                                seen_urls.add(url)
                                sources.append(
                                    {
                                        "url": url,
                                        "title": (getattr(item, "title", None) or url).strip(),
                                        "domain": "",
                                    }
                                )
                    for b in getattr(tool, "browser_results", None) or []:
                        url = (getattr(b, "url", None) or "").strip()
                        if url and url not in seen_urls:
                            seen_urls.add(url)
                            sources.append(
                                {
                                    "url": url,
                                    "title": (getattr(b, "title", None) or url).strip(),
                                    "domain": "",
                                }
                            )

                content_text = (msg.content or "").strip()
                if not sources:
                    for url in re.findall(r"https?://[^\s\)\]>\"']+", content_text):
                        clean_u = url.rstrip(".,;:")
                        if clean_u not in seen_urls:
                            seen_urls.add(clean_u)
                            sources.append({"url": clean_u, "title": clean_u, "domain": ""})

                if sources:
                    return {"text": content_text, "sources": sources, "search_queries": [query]}
            except GroqAPIError as exc:
                logger.info("Groq Compound search unavailable (%s); falling back to public web discovery.", exc)

        # Clean public search fallback (Bing RSS + World Bank API)
        clean_query = re.sub(
            r"^Find authoritative,.*?for:\s*(.+?)\.\s*Focus strictly.*$",
            r"\1",
            query,
            flags=re.DOTALL,
        ).strip()
        fallback_sources = self._public_web_search(clean_query)
        return {
            "text": f"Discovered {len(fallback_sources)} web sources via public search.",
            "sources": fallback_sources,
            "search_queries": [clean_query],
        }

    def read_url_with_context(
        self,
        url: str,
        prompt: str,
        model: Optional[str] = None,
    ) -> dict[str, Any]:
        """Attempt to inspect a URL via Groq Compound browser tool if available on the account."""
        search_model = model or self.settings.groq_search_model
        available = self._list_available_models()
        if available and search_model not in available:
            return {"text": "", "retrieved_ok": False, "url_status": "compound_unavailable"}

        client = self._get_client()
        full_prompt = f"Open and read this exact URL: {url}\n\n{prompt}"
        resp = self._with_retry(
            lambda: client.chat.completions.create(
                model=search_model,
                messages=[{"role": "user", "content": full_prompt}],
                temperature=0.1,
            ),
            operation="read_url_with_context",
        )
        msg = resp.choices[0].message
        retrieved_ok = False
        url_status = "not_opened"
        for tool in getattr(msg, "executed_tools", None) or []:
            for br in getattr(tool, "browser_results", None) or []:
                if getattr(br, "url", "") and (url in br.url or br.url in url):
                    if getattr(br, "content", None):
                        retrieved_ok = True
                        url_status = "browser_retrieved"
                        break
        return {
            "text": (msg.content or "").strip(),
            "retrieved_ok": retrieved_ok,
            "url_status": url_status,
        }

    def embed_texts(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        batch_size: int = 50,
    ) -> list[list[float]]:
        if not texts:
            return []
        emb_model = self.settings.embedding_model
        if emb_model.startswith("local-"):
            return _local_dense_embed(texts, dim=self.settings.embedding_dimensions)

        try:
            client = self._get_client()
            all_vectors: list[list[float]] = []
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                resp = self._with_retry(
                    lambda b=batch: client.embeddings.create(model=emb_model, input=b),
                    operation="embed_texts",
                )
                for item in resp.data:
                    all_vectors.append(list(item.embedding))
            return all_vectors
        except Exception as exc:
            logger.warning("Groq embeddings endpoint unavailable for '%s' (%s); using local 768-dim semantic embedder.", emb_model, exc)
            return _local_dense_embed(texts, dim=self.settings.embedding_dimensions)

    def embed_query(self, query: str) -> list[float]:
        vecs = self.embed_texts([query], task_type="RETRIEVAL_QUERY", batch_size=1)
        return vecs[0] if vecs else []

    def test_connection(self) -> dict[str, Any]:
        """Verify live Groq API connectivity with a minimal chat completion request."""
        if not self.settings.is_groq_configured():
            return {"ok": False, "error": "GROQ_API_KEY is not configured in .env"}
        try:
            resolved = self._resolve_chat_model()
            text = self.generate_text("Reply with the single word: OK", temperature=0.0, model=resolved)
            return {"ok": True, "model": resolved, "reply": text[:40]}
        except Exception as exc:
            return {"ok": False, "model": self.settings.groq_model, "error": str(exc)}
