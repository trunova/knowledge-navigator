import os
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

try:
    from ollama import Client as OllamaClient
    _HAS_OLLAMA = True
except Exception:
    OllamaClient = None
    _HAS_OLLAMA = False

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct")
USE_LLM = os.getenv("USE_LLM", "true").lower() in {"1", "true", "yes"}


class OllamaWrapper:
    """Локальный LLM через Ollama (open-source модели)."""
    def __init__(self):
        self.enabled = USE_LLM and _HAS_OLLAMA
        self.client: Optional[OllamaClient] = None
        if self.enabled:
            try:
                self.client = OllamaClient(host=OLLAMA_HOST)
            except Exception:
                self.enabled = False

    def _fallback_answer(self, query: str, context: Optional[str]) -> str:
        ctx = (context or "нет данных")[:800]
        return f"(stub/ollama) Не удалось получить ответ. Вопрос: {query}\nКонтекст: {ctx}"

    def generate_answer(self, query: str, context: Optional[str] = None) -> str:
        if not self.enabled or not self.client:
            return self._fallback_answer(query, context)

        # system_prompt = (
        #     "Ты — ассистент. Отвечай кратко и по делу. "
        #     "Если есть контекст, опирайся на него и указывай источники, если они явно приведены."
        # )
        # user_prompt = f"Вопрос: {query}\nКонтекст:\n{context or 'нет данных'}\nОтветь информативно."
        system_prompt = (
            "Ты — ассистент по документам. Отвечай ТОЛЬКО по контексту.\n"
            "Если сведений недостаточно — ответь точно фразой: «Недостаточно контекста».\n"
            "Сначала дай 1–3 предложения ответа, затем строку: Источники: [файл:страница, ...]\n"
        )

        user_prompt = (
            f"Вопрос: {query}\n"
            "Контекст (цитаты из документов, с метаданными вида [путь:страница]):\n"
            f"{context or '—'}\n\n"
            "Требования к формату:\n"
            "- Краткий, точный ответ по фактам из контекста.\n"
            "- Если фактов нет — ровно: «Недостаточно контекста».\n"
            "- В конце: «Источники:» и перечисли уникальные [файл:страница], которые действительно встретились в контексте."
        )

        try:
            resp = self.client.chat(
                model=OLLAMA_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                stream=False,
            )
            return resp["message"]["content"]
        except Exception:
            return self._fallback_answer(query, context)
