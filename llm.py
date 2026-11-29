"""Вызов Google Gemini API (бесплатный тариф Google AI Studio).

Модель задаётся в секретах (GEMINI_MODEL). Если она недоступна, пробуем следующие из списка:
Google периодически выводит старые модели из эксплуатации.
"""
from __future__ import annotations

DEFAULT_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-2.5-flash",
]


class LLMError(RuntimeError):
    pass


def generate(prompt: str, system: str, api_key: str, model: str | None = None, temperature: float = 0.2) -> tuple[str, str]:
    """Возвращает (текст ответа, имя модели, которая ответила)."""
    try:
        from google import genai
        from google.genai import types
    except ImportError as e:  # pragma: no cover
        raise LLMError("Не установлен пакет google-genai (см. requirements.txt)") from e

    if not api_key:
        raise LLMError("Не задан ключ GEMINI_API_KEY. Добавьте его в Settings → Secrets приложения.")

    client = genai.Client(api_key=api_key)
    candidates = [model] + [m for m in DEFAULT_MODELS if m != model] if model else DEFAULT_MODELS
    errors = []
    for name in candidates:
        try:
            resp = client.models.generate_content(
                model=name,
                contents=prompt,
                config=types.GenerateContentConfig(system_instruction=system, temperature=temperature),
            )
            text = (resp.text or "").strip()
            if text:
                return text, name
            errors.append(f"{name}: пустой ответ")
        except Exception as e:  # модель недоступна, лимит, сеть
            msg = str(e)
            errors.append(f"{name}: {msg[:160]}")
            # Лимит запросов — нет смысла перебирать дальше бесконечно, но другая модель может иметь свой лимит
            continue
    raise LLMError("Gemini не ответил. Подробности:\n" + "\n".join(errors))
