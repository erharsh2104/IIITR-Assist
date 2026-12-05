"""Groq chat wrapper with a disk cache (saves rate limit during repeated experiment runs)
and retry/backoff on rate-limit errors."""
import hashlib
import json
import time

from . import config

_client = None


def _get_client():
    global _client
    if _client is None:
        if not config.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
        from groq import Groq
        _client = Groq(api_key=config.GROQ_API_KEY)
    return _client


def _cache_file():
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return config.CACHE_DIR / "llm_cache.json"


def _load_cache() -> dict:
    f = _cache_file()
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def generate(system: str, user: str, model: str = None, use_cache: bool = True, retries: int = 5) -> str:
    model = model or config.GROQ_MODEL
    key = hashlib.sha256(json.dumps([model, config.TEMPERATURE, system, user]).encode()).hexdigest()
    cache = _load_cache() if use_cache else {}
    if key in cache:
        return cache[key]

    for attempt in range(retries):
        try:
            resp = _get_client().chat.completions.create(
                model=model, temperature=config.TEMPERATURE,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
            text = resp.choices[0].message.content.strip()
            break
        except Exception as e:
            msg = str(e).lower()
            if attempt < retries - 1 and ("429" in msg or "rate" in msg or "timeout" in msg):
                time.sleep(2 ** attempt)
                continue
            raise

    if use_cache:
        cache[key] = text
        _cache_file().write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return text
