# AgentGuard AI: an AI agent testing lab

## Run locally (SQLite, no API key needed)
    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    uvicorn app.api:app --port 8000
    streamlit run dashboard.py          # second terminal

## Run with PostgreSQL
    cp .env.example .env && docker compose up --build

Open http://localhost:8501. Register two `mock` agents with {"style":"careful"} and {"style":"reckless"}, select both, then Run tests.

## Real LLM
Set LLM_API_KEY, LLM_MODEL (and LLM_BASE_URL for any OpenAI-compatible provider) before starting the API. Then register an `llm` agent.
Your own agent: register `http` with a URL that accepts {"question": ...} and returns {"answer": ...}.

## Flow
generate cases -> execute on all agents -> evaluate -> create harder cases for failures -> fingerprint and advice

| Module | File |
|---|---|
| M1 registration | app/api.py, app/db.py |
| M2 test generation | app/generator.py |
| M3 execution | app/agents.py, app/graph.py |
| M4 evaluation | app/evaluator.py |
| M5 dashboard | dashboard.py |
| M6 recommendations | app/graph.py |

## Limits
Scoring is heuristic (similarity and number checks); without sentence-transformers it is word-overlap only, so paraphrases can be marked wrong.
There is no login; keep it on your own machine. Test: `python -m pytest -s`
