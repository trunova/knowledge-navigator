import os
from dotenv import load_dotenv

load_dotenv()

PROVIDER = os.getenv("PROVIDER", "mistral").lower()

def get_llm():
    if PROVIDER == "ollama":
        from app.llm.local_ollama_client import OllamaWrapper
        return OllamaWrapper()
    else:
        from app.llm.mistral_client import MistralWrapper
        return MistralWrapper()
