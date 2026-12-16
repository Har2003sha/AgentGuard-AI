import os, json
import httpx, pandas as pd, streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="AgentGuard AI", layout="wide")
st.title("AgentGuard AI")

def call(method, path, **kw):
    try:
        r = httpx.request(method, API + path, timeout=600, **kw)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError as e:
        detail = getattr(getattr(e, "response", None), "text", str(e))
        st.error(f"API request failed: {detail}")
        st.stop()

with st.sidebar:
    st.header("Register an agent")
    name = st.text_input("Name")
    kind = st.selectbox("Type", ["mock", "llm", "http"])
    examples = {"mock": '{"style": "careful"}', "llm": '{"system_prompt": "Answer only from context.", "price_per_1k": 0}',
                "http": '{"url": "http://localhost:9000/ask"}'}
    cfg = st.text_area("Config (JSON)", examples[kind], key=kind)
    if st.button("Register agent"):
        try:
            call("POST", "/agents", json={"name": name, "kind": kind, "config": json.loads(cfg)})
            st.success(f"Registered {name}")
        except json.JSONDecodeError:
            st.error("Config is not valid JSON")

agents = {a["name"]: a["id"] for a in call("GET", "/agents")}
picked = st.multiselect("Agents to test", list(agents))
upload = st.file_uploader("Reference facts (JSON; leave empty for the sample)", type="json")
rounds = st.slider("Adaptive rounds", 1, 4, 2)
if st.button("Run tests", disabled=not picked):
    facts = json.load(upload) if upload else None
    with st.spinner("Testing agents"):
        st.session_state.run = call("POST", "/runs", json={"agent_ids": [agents[n] for n in picked], "facts": facts, "max_rounds": rounds})

if run := st.session_state.get("run"):
    report = run["report"]
    st.subheader("Comparison")
    st.dataframe(pd.DataFrame({n: r["overall"] for n, r in report.items()}).T)
    st.subheader("Reliability fingerprint (pass rate by condition)")
    st.bar_chart(pd.DataFrame({n: {c: v["pass_rate"] for c, v in r["fingerprint"].items()} for n, r in report.items()}), stack=False)
    for n, r in report.items():
        with st.expander(f"Recommendations for {n}", expanded=True):
            for tip in r["recommendations"] or ["No weak areas found in this test set."]:
                st.write("- " + tip)
    st.subheader("Failures and reasons")
    df = pd.DataFrame(run["results"])
    st.dataframe(df[~df.passed][["agent", "round", "category", "question", "answer", "reason"]])
    st.download_button("Download results (CSV)", df.to_csv(index=False), "results.csv")
