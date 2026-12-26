"""Small, validated adapter for the official Google Gemini SDK."""
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
import json
import os

from google import genai
from google.genai import types


class GeminiError(Exception):
    """Gemini could not return a usable response."""


class GeminiConfigurationError(GeminiError):
    pass


class GeminiResponseError(GeminiError):
    pass


class GeminiClient:
    def __init__(self, api_key=None, model=None, client=None):
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY")
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
        self._client = client

    def generate_json(self, prompt):
        if not self.api_key:
            raise GeminiConfigurationError("Thiếu GEMINI_API_KEY. Hãy cấu hình biến môi trường rồi khởi động lại backend.")
        try:
            client = self._client or genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=60000),
            )
            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            if not response or not response.text:
                raise GeminiResponseError("Gemini trả về phản hồi rỗng.")
            return json.loads(response.text)
        except GeminiError:
            raise
        except json.JSONDecodeError as error:
            raise GeminiResponseError("Gemini trả về JSON không hợp lệ.") from error
        except Exception as error:
            # SDK exceptions can include provider details; do not expose request data or secrets.
            name = type(error).__name__.lower()
            if "timeout" in name:
                message = "Gemini hết thời gian phản hồi. Vui lòng thử lại."
            elif ("auth" in name or "credential" in name or "permissiondenied" in name
                  or "apierror" in name and ("401" in str(error) or "403" in str(error))):
                message = "Gemini từ chối xác thực. Hãy kiểm tra GEMINI_API_KEY."
            elif "429" in str(error) or "resourceexhausted" in name:
                message = "Gemini đang giới hạn số request. Vui lòng thử lại sau."
            else:
                message = "Không thể gọi Gemini API. Vui lòng thử lại sau."
            raise GeminiError(message) from error
