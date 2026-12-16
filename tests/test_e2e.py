import os, tempfile
os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/t.db"
from fastapi.testclient import TestClient
from app.api import app

def test_full_flow():
    c = TestClient(app)
    ids = [c.post("/agents", json={"name": s, "kind": "mock", "config": {"style": s}}).json()["id"]
           for s in ("careful", "reckless")]
    run = c.post("/runs", json={"agent_ids": ids}).json()
    rep = run["report"]
    assert rep["careful"]["overall"]["pass_rate"] > rep["reckless"]["overall"]["pass_rate"]
    assert any(r["round"] == 2 for r in run["results"])
    assert c.get(f"/runs/{run['id']}").status_code == 200
    print({n: (r["overall"]["pass_rate"], r["weak_areas"]) for n, r in rep.items()})
