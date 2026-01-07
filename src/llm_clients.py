import os
import json
import requests
from typing import Optional, Tuple, List

# OpenAI
try:
    from openai import OpenAI
except Exception:
    OpenAI = None

class LLMClient:
    def judge(self, jd_text: str, cv_text: str, required: list, nice: list) -> Tuple[Optional[float], List[str], List[str]]:
        raise NotImplementedError

class OpenAIClient(LLMClient):
    def __init__(self, model: str):
        if OpenAI is None:
            raise RuntimeError("openai package not installed")
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY not set")
        self.client = OpenAI(api_key=key)
        self.model = model

    def judge(self, jd_text: str, cv_text: str, required: list, nice: list):
        prompt = {
            "role": "user",
            "content": (
                "You are a strict recruiter. Score how well the CV matches the JD.\n"
                "Return ONLY JSON with fields:\n"
                "{\n"
                "  \"semantic\": number 0..1,\n"
                "  \"missing_skills\": [string],\n"
                "  \"evidence\": [string]\n"
                "}\n\n"
                f"REQUIRED_SKILLS: {required}\n"
                f"NICE_TO_HAVE: {nice}\n"
                "----- JD -----\n"
                f"{jd_text}\n"
                "----- CV -----\n"
                f"{cv_text}\n"
            )
        }
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role":"system","content":"Respond with concise JSON only, no extra text."}, prompt],
            temperature=0.1,
            response_format={"type":"json_object"}
        )
        raw = resp.choices[0].message.content
        data = json.loads(raw)
        sem = float(data.get("semantic", 0.0))
        missing = [str(x).lower() for x in data.get("missing_skills", [])]
        evidence = [str(x) for x in data.get("evidence", [])]
        sem = min(max(sem, 0.0), 1.0)
        return sem, missing, evidence

class OllamaClient(LLMClient):
    def __init__(self, model: str, host: str = "http://localhost:11434"):
        self.model = model
        self.host = host.rstrip("/")

    def judge(self, jd_text: str, cv_text: str, required: list, nice: list):
        system = "Respond with compact JSON only, no commentary."
        prompt = (
            "You are a strict recruiter. Score how well the CV matches the JD.\n"
            "Return ONLY JSON with fields:\n"
            "{\n"
            "  \"semantic\": number 0..1,\n"
            "  \"missing_skills\": [string],\n"
            "  \"evidence\": [string]\n"
            "}\n\n"
            f"REQUIRED_SKILLS: {required}\n"
            f"NICE_TO_HAVE: {nice}\n"
            "----- JD -----\n"
            f"{jd_text}\n"
            "----- CV -----\n"
            f"{cv_text}\n"
        )
        payload = {"model": self.model, "system": system, "prompt": prompt, "stream": False}
        r = requests.post(f"{self.host}/api/generate", json=payload, timeout=120)
        r.raise_for_status()
        # Ollama returns {"response": "..."} possibly with code fences
        content = r.json().get("response", "").strip()
        content = content.strip("`")
        if content.startswith("json"):
            content = content[4:].strip()
        data = json.loads(content)
        sem = float(data.get("semantic", 0.0))
        missing = [str(x).lower() for x in data.get("missing_skills", [])]
        evidence = [str(x) for x in data.get("evidence", [])]
        sem = min(max(sem, 0.0), 1.0)
        return sem, missing, evidence

def make_llm_client(provider: str, model: str):
    provider = (provider or "auto").lower()
    if provider == "openai":
        return OpenAIClient(model)
    if provider == "ollama":
        return OllamaClient(model)
    # auto
    try:
        return OpenAIClient(model)
    except Exception:
        try:
            return OllamaClient(model)
        except Exception:
            return None
