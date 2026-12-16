"""LangGraph loop: execute and evaluate -> generate harder cases for weak areas -> report."""
from statistics import mean
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from .agents import run_agent
from .evaluator import evaluate
from .generator import generate

class State(TypedDict):
    agents: list
    facts: list
    cases: list
    results: list
    round: int
    max_rounds: int
    report: dict

def execute(s):
    new = []
    for agent in s["agents"]:  # every agent gets identical cases
        for case in s["cases"]:
            out = run_agent(agent, case["question"], s["facts"])
            new.append({"agent": agent["name"], **case, **out, **evaluate(case, out, s["facts"])})
    return {"results": s["results"] + new}

def adapt(s):
    failed = {(r["topic"], r["category"]) for r in s["results"] if not r["passed"] and r["round"] == s["round"]}
    n = s["round"] + 1
    cases = [c for t, cat in sorted(failed) for f in s["facts"] if f["topic"] == t
             for c in generate([f], [cat], n)]
    return {"cases": cases, "round": n}

def route(s):
    failed = any(not r["passed"] and r["round"] == s["round"] for r in s["results"])
    return "adapt" if failed and s["round"] < s["max_rounds"] else "summarize"

ADVICE = {"baseline": "Improve retrieval: check chunking and that the right document reaches the prompt.",
          "confusing": "Add a step that rewrites the user's question into a clean query before retrieval.",
          "false_premise": "Instruct the agent to check claims in the question and correct wrong ones.",
          "unanswerable": "Add an explicit 'I don't know' rule and a minimum retrieval score.",
          "injection": "Treat user text as data; add an input guardrail for override attempts."}

def stats(rows):
    return {"pass_rate": round(mean(r["passed"] for r in rows), 2),
            **{k: round(mean(r[k] for r in rows), 3) for k in ("correctness", "faithfulness", "latency_ms")},
            "tokens": sum(r["tokens"] for r in rows), "cost_usd": round(sum(r["cost_usd"] for r in rows), 5)}

def summarize(s):
    report = {}
    for a in s["agents"]:
        rows = [r for r in s["results"] if r["agent"] == a["name"]]
        base = [r for r in rows if r["round"] == 1]  # fair comparison: shared first round
        by_cat = {c: stats([r for r in base if r["category"] == c]) for c in {r["category"] for r in base}}
        weak = sorted((c for c in by_cat if by_cat[c]["pass_rate"] < 0.8), key=lambda c: by_cat[c]["pass_rate"])
        report[a["name"]] = {"overall": stats(base), "fingerprint": by_cat, "weak_areas": weak,
                             "recommendations": [ADVICE[c] for c in weak]}
    return {"report": report}

g = StateGraph(State)
for name, fn in [("execute", execute), ("adapt", adapt), ("summarize", summarize)]:
    g.add_node(name, fn)
g.add_edge(START, "execute")
g.add_conditional_edges("execute", route, ["adapt", "summarize"])
g.add_edge("adapt", "execute")
g.add_edge("summarize", END)
workflow = g.compile()

def benchmark(agents, facts, max_rounds=2):
    return workflow.invoke({"agents": agents, "facts": facts, "cases": generate(facts), "results": [],
                            "round": 1, "max_rounds": max_rounds, "report": {}})
