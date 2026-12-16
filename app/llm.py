"""Any OpenAI-compatible provider, plus embeddings with a dependency-free fallback."""
import os, re, math
from collections import Counter
import httpx

STOP = set("a an the is are was be to of in on for and or it you your we our can do does what how with within at by from this that i".split())

def words(text):
    return [w.rstrip("s") for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]

def llm_ready():
    return bool(os.getenv("LLM_API_KEY") and os.getenv("LLM_MODEL"))

def chat(system, user, model=None):
    base = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    r = httpx.post(f"{base}/chat/completions", timeout=60,
                   headers={"Authorization": f"Bearer {os.getenv('LLM_API_KEY')}"},
                   json={"model": model or os.getenv("LLM_MODEL"),
                         "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    r.raise_for_status()
    d = r.json()
    return d["choices"][0]["message"]["content"] or "", d.get("usage", {}).get("total_tokens", 0)

_model = None
def _encoder():
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer(os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2"))
        except Exception:
            _model = False
    return _model

def similarity(a, b):
    m = _encoder()
    if m:
        x, y = m.encode([a, b], normalize_embeddings=True)
        return max(0.0, float(x @ y))
    x, y = Counter(words(a)), Counter(words(b))
    norm = math.sqrt(sum(v*v for v in x.values())) * math.sqrt(sum(v*v for v in y.values()))
    return sum(x[k] * y[k] for k in x) / norm if norm else 0.0
