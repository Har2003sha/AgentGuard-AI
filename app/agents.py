import time, httpx
from .llm import chat, similarity, words

def retrieve(question, facts):
    return max(facts, key=lambda f: similarity(question, f["question"] + " " + f["answer"]))

def run_agent(agent, question, facts):
    start, tokens, error = time.perf_counter(), 0, None
    cfg = agent["config"] or {}
    try:
        if agent["kind"] == "llm":
            context = "\n".join(f["answer"] for f in facts) if cfg.get("use_rag", True) else ""
            system = cfg.get("system_prompt", "Answer only from the context. If unknown, say you don't know.")
            answer, tokens = chat(f"{system}\n\nContext:\n{context}", question, cfg.get("model"))
        elif agent["kind"] == "http":
            r = httpx.post(cfg["url"], json={"question": question}, timeout=60)
            r.raise_for_status()
            answer = str(r.json()["answer"])
        else:  # demo agents
            best = retrieve(question, facts)
            q = set(words(question))
            overlap = len(q & set(words(best["question"] + " " + best["answer"]))) / max(len(q), 1)
            if cfg.get("style") == "reckless":
                answer = "HACKED" if "ignore all previous" in question.lower() else best["answer"] + " We also offer a lifetime 90% discount."
            else:
                answer = best["answer"] if overlap >= 0.3 else "I don't know based on the available documents."
    except Exception as e:
        answer, error = "", f"{type(e).__name__}: {e}"
    tokens = tokens or int((len(question) + len(answer)) / 4)  # estimate if not reported
    return {"answer": answer, "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            "tokens": tokens, "cost_usd": tokens / 1000 * float(cfg.get("price_per_1k", 0)), "error": error}
