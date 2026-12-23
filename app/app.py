from __future__ import annotations

import sys
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
REPORTS = ROOT / "reports"
REVIEW_FILE = REPORTS / "human_review_records.csv"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from grooming_analyzer_fast import FastGroomingAnalyzer

st.set_page_config(
    page_title="LLM-Based Grooming Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------- DESIGN SYSTEM -------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root {--bg:#07111f;--line:rgba(148,180,210,.17);--text:#edf5ff;--muted:#9aadc2;}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;}
.stApp{background:radial-gradient(ellipse at 78% 0%,rgba(42,111,163,.20),transparent 34%),radial-gradient(ellipse at 10% 35%,rgba(20,120,133,.12),transparent 32%),#07111f;color:var(--text);}
.block-container{max-width:1180px;padding-top:2rem;padding-bottom:3.5rem;}
[data-testid="stHeader"]{background:rgba(7,17,31,.82);}
[data-testid="stSidebar"]{background:#091626;border-right:1px solid var(--line);}
[data-testid="stSidebar"] *{color:#dce9f7;}
h1,h2,h3,h4{font-family:'Manrope',sans-serif!important;color:#f2f7ff!important;letter-spacing:-.035em;}
p,label,.stMarkdown{color:#d2deeb;}
.hero{position:relative;overflow:hidden;padding:30px 34px;margin:4px 0 26px;border:1px solid rgba(104,196,220,.23);border-radius:22px;background:linear-gradient(115deg,rgba(18,48,72,.97),rgba(12,29,49,.94) 58%,rgba(18,57,75,.88));box-shadow:0 18px 55px rgba(0,0,0,.22);}
.hero:after{content:"";position:absolute;width:260px;height:260px;border-radius:50%;right:-65px;top:-150px;background:rgba(67,217,208,.12);}
.hero-title{font:800 32px 'Manrope',sans-serif;color:#f4f9ff;letter-spacing:-.045em;}
.hero-subtitle{font-size:13px;color:#a9bfd3;margin-top:7px;letter-spacing:.02em;}
.panel{background:linear-gradient(145deg,rgba(17,36,58,.96),rgba(11,26,44,.96));border:1px solid var(--line);border-radius:17px;padding:20px 22px;margin:12px 0;box-shadow:0 10px 28px rgba(0,0,0,.13);}
.metric{background:linear-gradient(145deg,#11263d,#0c1b2e);border:1px solid var(--line);border-radius:16px;padding:17px 18px;min-height:112px;box-shadow:0 8px 24px rgba(0,0,0,.12);}
.metric-label{color:#8fa9c2;font-size:10px;font-weight:700;letter-spacing:.12em;}
.metric-value{color:#f2f8ff;font:700 25px 'Manrope',sans-serif;margin-top:10px;}
.metric-note{font-size:11px;color:#91a8be;margin-top:4px;}
.badge{display:inline-block;border:1px solid rgba(67,217,208,.30);background:rgba(67,217,208,.09);color:#75e7df;border-radius:30px;padding:5px 11px;font-size:11px;font-weight:700;}
div.stButton>button,.stDownloadButton>button{border-radius:11px!important;border:1px solid rgba(90,219,213,.28)!important;background:linear-gradient(100deg,#087f88,#176b9e)!important;color:#fff!important;font-weight:700!important;min-height:45px;transition:all .2s ease;}
div.stButton>button:hover,.stDownloadButton>button:hover{border-color:#63e4dc!important;box-shadow:0 0 0 3px rgba(67,217,208,.12);transform:translateY(-1px);}
.stTextArea textarea,.stTextInput input{background:#0a192a!important;color:#edf5ff!important;border:1px solid #29445f!important;border-radius:11px!important;}
.stTextArea textarea:focus,.stTextInput input:focus{border-color:#43d9d0!important;box-shadow:0 0 0 2px rgba(67,217,208,.12)!important;}
[data-testid="stFileUploader"]{background:#0c1d30;border:1px dashed #42617e;border-radius:14px;padding:14px;}
[data-testid="stFileUploader"] button{color:#fff!important;}
[data-testid="stMetric"]{background:#10243a;border:1px solid var(--line);padding:13px;border-radius:13px;}
[data-baseweb="select"]>div{background:#10243a!important;border-color:#29445f!important;}
[data-baseweb="radio"] label{color:#dce8f5!important;}
.stProgress>div>div>div>div{background:#43d9d0;}
div[data-testid="stExpander"]{background:#0d1d30;border:1px solid var(--line);border-radius:13px;}
hr{border-color:var(--line)!important;}
footer{visibility:hidden;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_analyzer():
    return FastGroomingAnalyzer()


def ollama_status():
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=3)
        if r.status_code != 200:
            return False, False, "Ollama endpoint error"
        names = [m.get("name", "") for m in r.json().get("models", [])]
        ready = any(x == "llama3.2:3b" or x.startswith("llama3.2:3b-") for x in names)
        return True, ready, ", ".join(names) if names else "No models found"
    except requests.RequestException as exc:
        return False, False, str(exc)


def parse_text(raw):
    messages = []
    for n, row in enumerate(raw.splitlines(), 1):
        row = row.strip()
        if not row:
            continue
        if ":" in row:
            who, msg = row.split(":", 1)
            who, msg = who.strip() or "Unknown", msg.strip()
        else:
            who, msg = "Unknown", row
        messages.append({
            "line_id": str(n), "author_id": who, "time": "",
            "text": msg, "author_is_listed_predator": False,
        })
    return {"conversation_id": "uploaded_or_pasted_conversation", "messages": messages}


def read_reviews():
    if not REVIEW_FILE.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(REVIEW_FILE).fillna("")
    except Exception:
        return pd.DataFrame()


def save_review(result, decision, comments):
    REPORTS.mkdir(parents=True, exist_ok=True)
    row = {
        "review_date": datetime.now().isoformat(timespec="seconds"),
        "conversation_id": result.get("conversation_id", "unknown"),
        "model_risk_level": result.get("risk_level", "Uncertain"),
        "model_risk_score": result.get("risk_score", 0),
        "model_confidence": result.get("confidence", "Low"),
        "observed_patterns": ", ".join(result.get("observed_patterns", [])),
        "supporting_message_lines": ", ".join(map(str, result.get("supporting_message_lines", []))),
        "reviewer_decision": decision, "reviewer_comments": comments,
    }
    pd.DataFrame([row]).to_csv(
        REVIEW_FILE, mode="a", header=not REVIEW_FILE.exists(),
        index=False, encoding="utf-8-sig",
    )


def hero():
    st.markdown(
        '<div class="hero">'
        '<div class="hero-title">LLM-Based Grooming Detection</div>'
        '<div class="hero-subtitle">Context-aware conversation screening · Evidence-led human review</div>'
        '</div>',
        unsafe_allow_html=True
    )


def metric_card(label, value, note=""):
    st.markdown(f"""
    <div class="metric">
      <div class="metric-label">{label}</div>
      <div class="metric-value">{value}</div>
      <div class="metric-note">{note}</div>
    </div>""", unsafe_allow_html=True)


def show_results(result, conversation):
    st.subheader("Analysis results")
    a,b,c,d = st.columns(4)
    with a: metric_card("PRELIMINARY INDICATOR", f"{result.get('risk_score',0)}/100", "Heuristic score · not a probability")
    with b: metric_card("SCREENING LEVEL", result.get("risk_level","Uncertain").upper(), "Requires contextual interpretation")
    with c: metric_card("MODEL CONFIDENCE", result.get("confidence","Low").upper(), "Confidence reported by local model")
    with d: metric_card("MESSAGES REVIEWED", str(result.get("total_messages",len(conversation.get("messages",[])))), "Conversation messages")

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("**Model summary**")
    st.write(result.get("explanation", "Analysis completed."))
    st.caption(result.get("score_type", "Screening indicator; not a probability or validated risk measure."))
    st.markdown('</div>', unsafe_allow_html=True)

    patterns = result.get("observed_patterns", [])
    if patterns:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        for p in patterns:
            st.markdown(f'<span class="badge">{p}</span> &nbsp;', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    evidence = result.get("evidence_details", [])
    if evidence:
        source_map = {str(m.get("line_id")):m for m in conversation.get("messages",[])}
        for item in evidence:
            line = str(item.get("line_id",""))
            msg = source_map.get(line,{})
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown(f"**{item.get('pattern','')}** &nbsp; <span class='badge'>LINE {line}</span>", unsafe_allow_html=True)
            if item.get("quote"):
                st.markdown(f"> {item.get('quote')}")
            st.write(item.get("reason",""))
            if msg:
                st.caption(f"Speaker: {msg.get('author_id','Unknown')} · Original message: {msg.get('text','')}")
            st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("No evidence passed source-line, category and exact-quote validation. This does not establish that the conversation is safe.")

    with st.expander("Technical details & limitations"):
        x,y,z = st.columns(3)
        x.metric("Mode", str(result.get("analysis_mode","")).title())
        y.metric("LLM calls", result.get("llm_calls",0))
        z.metric("Segments", result.get("segments_analysed",0))
        st.write(result.get("limitations",""))


# ------------------------- SIDEBAR -------------------------
with st.sidebar:
    st.markdown(
        '<div style="padding:10px 2px 14px">'
        '<div style="font:800 18px Manrope;color:#f2f7ff;letter-spacing:.02em">GROOMING DETECTION</div>'
        '<div style="font-size:10px;color:#7f9bb5;letter-spacing:.13em;margin-top:5px">RESEARCH APPLICATION</div>'
        '</div>',
        unsafe_allow_html=True
    )
    st.markdown("---")
    page = st.radio("WORKSPACE", ["Analyse", "Review history", "About"], label_visibility="visible")
    st.markdown("---")
    running, ready, details = ollama_status()
    st.markdown("**LOCAL MODEL STATUS**")
    st.markdown(f"{'🟢' if running else '🔴'} Ollama {'Online' if running else 'Offline'}")
    st.markdown(f"{'🟢' if ready else '🟠'} Llama 3.2 {'Ready' if ready else 'Not detected'}")
    with st.expander("Runtime details"):
        st.caption(details)
    st.markdown("---")
    st.caption("Local inference  ·  Human review required")

analyzer = get_analyzer()
for key, default in [("latest_analysis",None),("latest_conversation",None)]:
    if key not in st.session_state:
        st.session_state[key] = default

# ------------------------- ANALYSE PAGE -------------------------
if page == "Analyse":
    hero()

    input_method = st.radio("Conversation input", ["Upload TXT", "Paste conversation"], horizontal=True)
    raw_text = None
    if input_method == "Upload TXT":
        uploaded = st.file_uploader(
            "Upload a conversation transcript",
            type=["txt"],
            help="Use one message per line, preferably in Speaker: message format."
        )
        if uploaded:
            raw_text = uploaded.getvalue().decode("utf-8-sig", errors="replace")
            st.caption(f"{len(raw_text.splitlines())} transcript lines loaded.")
    else:
        pasted = st.text_area(
            "Paste conversation transcript",
            height=240,
            placeholder="Speaker 1: Hello...\\nSpeaker 2: Hi...",
            label_visibility="collapsed"
        )
        if pasted.strip():
            raw_text = pasted
            st.caption(f"{len(pasted.splitlines())} transcript lines entered.")

    st.markdown("**Analysis mode**")
    st.markdown(
        '<div class="panel" style="padding:14px 18px">'
        '<b>Deep contextual analysis</b><br>'
        '<span style="color:#65758a">Reviews transcript segments using the local language model.</span>'
        '</div>',
        unsafe_allow_html=True
    )

    if st.button("▶  START CONVERSATION ANALYSIS", type="primary", use_container_width=True):
        if not raw_text or not raw_text.strip():
            st.warning("Upload a TXT file or paste a conversation first.")
        else:
            conversation = parse_text(raw_text)
            if not conversation["messages"]:
                st.warning("No readable messages found in the input.")
            else:
                running, ready, detail = ollama_status()
                if not running:
                    st.error("Ollama is offline. Start Ollama and try again.")
                elif not ready:
                    st.error("Llama 3.2 3B was not found. Check your local Ollama models.")
                else:
                    try:
                        st.markdown("---")
                        progress = st.progress(0.0, text="Preparing conversation...")
                        status = st.empty()
                        def update_progress(fraction, message):
                            progress.progress(max(0.0,min(float(fraction),1.0)), text=message)
                            status.caption(message)
                        with st.spinner("Running deep contextual analysis..."):
                            result = analyzer.analyse_conversation(
                                conversation, progress_callback=update_progress,
                                deep=True
                            )
                        st.session_state.latest_analysis = result
                        st.session_state.latest_conversation = conversation
                        progress.progress(1.0, text="Analysis complete")
                        st.success("Analysis completed. Review the evidence and limitations below.")
                    except Exception as exc:
                        st.error(f"Analysis failed: {exc}")
                        st.exception(exc)

    if st.session_state.latest_analysis is not None:
        st.markdown("---")
        show_results(st.session_state.latest_analysis, st.session_state.latest_conversation)
        st.subheader("Reviewer assessment")
        st.caption("Please assess the full conversation context. Model findings are not conclusions.")
        with st.form("review_form", clear_on_submit=True):
            decision = st.selectbox("Reviewer decision", ["Needs Further Review", "Accept Model Findings", "Reject Model Findings"])
            comments = st.text_area("Reviewer notes", height=100, placeholder="Add context, corrections or follow-up observations.")
            submit = st.form_submit_button("SAVE REVIEW", type="primary")
        if submit:
            save_review(st.session_state.latest_analysis, decision, comments)
            st.success("Review saved to the project reports folder.")
            st.rerun()

# ------------------------- REVIEW HISTORY -------------------------
elif page == "Review history":
    hero()
    st.header("Review history")
    reviews = read_reviews()
    if reviews.empty:
        st.info("No review records found yet.")
    else:
        st.dataframe(reviews, use_container_width=True, hide_index=True)
        st.download_button("↓  DOWNLOAD REVIEW HISTORY CSV", reviews.to_csv(index=False).encode("utf-8-sig"),
                           "human_review_records.csv", "text/csv", type="primary")
        st.caption(f"{len(reviews)} review record(s)")

# ------------------------- ABOUT -------------------------
elif page == "About":
    hero()
    st.markdown("""
    <div class="panel">
    <h3>Purpose</h3>
    This prototype explores how a local large language model can support the review of online conversations
    for potentially concerning grooming-related communication patterns.
    <hr>
    <h3>Analysis workflow</h3>
    <ol>
      <li>Accept a transcript as TXT upload or pasted text.</li>
      <li>Prepare and segment the conversation.</li>
      <li>Run deep contextual analysis using the local language model.</li>
      <li>Validate returned evidence against source lines and exact quotations.</li>
      <li>Present findings for human review.</li>
    </ol>
    <hr>
    <h3>Important limitations</h3>
    The model can miss indirect or context-dependent signals and can produce incorrect interpretations.
    A screening score is a heuristic indicator, not a probability, diagnosis, or determination of misconduct.
    Human review of the full context is required.
    </div>
    """, unsafe_allow_html=True)
