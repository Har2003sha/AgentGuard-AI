import json
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from .db import Session, Agent, Run
from .graph import benchmark

app = FastAPI(title="AgentGuard AI")
FACTS = json.loads((Path(__file__).parent.parent / "data/reference.json").read_text())

class AgentIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    kind: Literal["mock", "llm", "http"]
    config: dict = {}

class Fact(BaseModel):
    topic: str
    question: str = Field(min_length=3)
    answer: str = Field(min_length=1)

class RunIn(BaseModel):
    agent_ids: list[int] = Field(min_length=1)
    facts: list[Fact] | None = None
    max_rounds: int = Field(2, ge=1, le=4)

def row(a):
    return {"id": a.id, "name": a.name, "kind": a.kind, "config": a.config}

@app.post("/agents")
def register(a: AgentIn):
    with Session() as s:
        if s.query(Agent).filter_by(name=a.name).first():
            raise HTTPException(409, "An agent with this name already exists")
        obj = Agent(**a.model_dump())
        s.add(obj)
        s.commit()
        return row(obj)

@app.get("/agents")
def agents():
    with Session() as s:
        return [row(a) for a in s.query(Agent)]

@app.post("/runs")
def create_run(req: RunIn):
    with Session() as s:
        chosen = [row(a) for a in s.query(Agent).filter(Agent.id.in_(req.agent_ids))]
        if not chosen:
            raise HTTPException(404, "No matching agents")
        facts = [f.model_dump() for f in req.facts] if req.facts else FACTS
        out = benchmark(chosen, facts, req.max_rounds)
        run = Run(results=out["results"], report=out["report"])
        s.add(run)
        s.commit()
        return {"id": run.id, "results": run.results, "report": run.report}

@app.get("/runs/{run_id}")
def get_run(run_id: int):
    with Session() as s:
        run = s.get(Run, run_id)
        if not run:
            raise HTTPException(404, "Run not found")
        return {"id": run.id, "results": run.results, "report": run.report}
