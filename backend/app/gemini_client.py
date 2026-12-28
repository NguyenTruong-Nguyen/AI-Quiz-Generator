"""Small, validated adapter for the official Google Gemini SDK."""
import logging
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
import json
import os
import re
import time

from google import genai
from google.genai import types


logger = logging.getLogger(__name__)


class GeminiError(Exception):
    """Gemini could not return a usable response."""


class GeminiConfigurationError(GeminiError):
    pass


class GeminiResponseError(GeminiError):
    pass


REQUEST_TIMEOUT_MS = 120_000
MAX_RETRIES = 2
RETRY_BASE_DELAY_SECONDS = 0.5
RETRY_MAX_DELAY_SECONDS = 2.0
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def _status_code(error):
    candidates = [error, getattr(error, "response", None)]
    for candidate in candidates:
        if candidate is None:
            continue
        for attribute in ("status_code", "code"):
            value = getattr(candidate, attribute, None)
            if value is None:
                continue
            value = getattr(value, "value", value)
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
    match = re.search(r"\b(401|403|429|500|502|503|504)\b", str(error))
    return int(match.group(1)) if match else None


def _is_auth_error(error, status):
    name = type(error).__name__.lower()
    return (status in {401, 403} or any(
        marker in name for marker in ("auth", "credential", "permission", "unauthenticated")))


def _is_temporary_network_error(error):
    if isinstance(error, (TimeoutError, ConnectionError)):
        return True
    try:
        import httpx
    except ImportError:
        httpx = None
    if httpx is not None and isinstance(error, (httpx.TimeoutException, httpx.NetworkError)):
        return True
    name = type(error).__name__.lower()
    return any(marker in name for marker in (
        "connecterror", "connectionreset", "remotedisconnected", "remoteprotocolerror",
        "networkerror", "timeout"))


def _is_retryable(error):
    status = _status_code(error)
    if _is_auth_error(error, status):
        return False
    if status is not None:
        return status in RETRYABLE_STATUS_CODES
    return _is_temporary_network_error(error)


def _provider_message(error):
    status = _status_code(error)
    name = type(error).__name__.lower()
    if _is_auth_error(error, status):
        return "Gemini từ chối xác thực. Hãy kiểm tra GEMINI_API_KEY."
    if status == 429 or "resourceexhausted" in name:
        return "Gemini đang giới hạn số request. Vui lòng thử lại sau."
    if status == 504 or "timeout" in name:
        return "Gemini hết thời gian phản hồi. Vui lòng thử lại."
    return "Không thể gọi Gemini API. Vui lòng thử lại sau."


class GeminiClient:
    def __init__(self, api_key=None, model=None, client=None,
                 request_timeout_ms=REQUEST_TIMEOUT_MS, max_retries=MAX_RETRIES,
                 retry_base_delay_seconds=RETRY_BASE_DELAY_SECONDS):
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY")
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
        self._client = client
        self.request_timeout_ms = request_timeout_ms
        self.max_retries = max_retries
        self.retry_base_delay_seconds = retry_base_delay_seconds

    def generate_json(self, prompt):
        if not self.api_key:
            raise GeminiConfigurationError("Thiếu GEMINI_API_KEY. Hãy cấu hình biến môi trường rồi khởi động lại backend.")
        try:
            client = self._client or genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=self.request_timeout_ms),
            )
            config = types.GenerateContentConfig(response_mime_type="application/json")
            response = self._generate_with_retry(client, prompt, config)
            if not response or not response.text:
                raise GeminiResponseError("Gemini trả về phản hồi rỗng.")
            return json.loads(response.text)
        except GeminiError as error:
            logger.warning(
                "Gemini request ended with error: model=%s exception_class=%s "
                "http_status=%s retry=False",
                self.model, type(error).__name__, _status_code(error),
            )
            raise
        except json.JSONDecodeError as error:
            logger.warning(
                "Gemini response JSON parsing failed: model=%s exception_class=%s "
                "http_status=None retry=False",
                self.model, type(error).__name__,
            )
            raise GeminiResponseError("Gemini trả về JSON không hợp lệ.") from error
        except Exception as error:
            raise GeminiError(_provider_message(error)) from error

    def _generate_with_retry(self, client, prompt, config):
        for attempt in range(self.max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=config,
                )
                if attempt:
                    logger.info(
                        "Gemini request succeeded after retry: model=%s "
                        "attempt=%d retries=%d",
                        self.model, attempt + 1, attempt,
                    )
                return response
            except GeminiError:
                raise
            except Exception as error:
                status = _status_code(error)
                retryable = _is_retryable(error)
                will_retry = retryable and attempt < self.max_retries
                logger.warning(
                    "Gemini request failed: model=%s exception_class=%s http_status=%s "
                    "attempt=%d/%d retry=%s",
                    self.model, type(error).__name__, status, attempt + 1,
                    self.max_retries + 1, will_retry,
                )
                if retryable and not will_retry:
                    logger.error(
                        "Gemini request retries exhausted: model=%s exception_class=%s "
                        "http_status=%s attempts=%d retries=%d retry=False",
                        self.model, type(error).__name__, status, attempt + 1,
                        self.max_retries,
                    )
                    raise
                if not will_retry:
                    raise
                delay = min(
                    self.retry_base_delay_seconds * (2 ** attempt),
                    RETRY_MAX_DELAY_SECONDS,
                )
                logger.info(
                    "Retrying Gemini request: model=%s retry_attempt=%d/%d "
                    "http_status=%s backoff_seconds=%.1f retry=True",
                    self.model, attempt + 1, self.max_retries, status, delay,
                )
                time.sleep(delay)
