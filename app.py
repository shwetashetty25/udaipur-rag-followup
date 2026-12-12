"""Streamlit UI for Case 87: Udaipur Lakes Tourism Board RAG Follow-Up Demo."""

import os
import pandas as pd
import streamlit as st
from rag_core import (
    KB_DISCLAIMER,
    REWRITE_PROMPT,
    SlotMemory,
    build_kb_embeddings,
    load_embedder,
    run_approach,
    select_groq_model,
)

DEMO_TURNS = [
    "What are the timings of the City Palace Museum?",
    "And the ticket price for students?",
    "Is it open on Mondays?",
    "How do I get there from the railway station?",
    "What about boating at Fateh Sagar?",
]

APPROACH_LABELS = {
    "A": "A – Latest message only",
    "B": "B – Last 3 user messages joined",
    "C": "C – LLM rewrite (last 6 messages)",
    "D": "D – Approach C + SlotMemory",
}


@st.cache_resource(show_spinner="Loading all-MiniLM-L6-v2 embedding model...")
def get_rag_resources():
    """Load and cache the SentenceTransformer embedder and KB embeddings."""
    embedder = load_embedder("all-MiniLM-L6-v2")
    kb_embeddings = build_kb_embeddings(embedder)
    return embedder, kb_embeddings


@st.cache_data(show_spinner=False)
def get_selected_model(api_key):
    """Resolve and cache the active Groq model for the provided API key."""
    return select_groq_model(api_key)


def get_api_key(sidebar_input):
    """Read Groq API key from st.secrets, then GROQ_API_KEY env var, then sidebar input."""
    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "").strip()
        if secret_key:
            return secret_key
    except Exception:
        pass
    env_key = os.environ.get("GROQ_API_KEY", "").strip()
    return env_key or sidebar_input.strip()


def init_state():
    """Initialize conversation history, turn logs, and SlotMemory in session_state."""
    if "turns" not in st.session_state:
        st.session_state.turns = []
        st.session_state.history = []
        st.session_state.user_msgs = []
        st.session_state.memory = SlotMemory()


def reset_conversation():
    """Clear chat turns, history lists, and SlotMemory."""
    st.session_state.turns = []
    st.session_state.history = []
    st.session_state.user_msgs = []
    st.session_state.memory.reset(keep_user_prefs=False)


def process_user_message(message, approach, kb_embeddings, embedder, api_key, model):
    """Update slot memory, run the chosen retrieval approach, and store the turn."""
    mem = st.session_state.memory
    mem.update(message)
    slots_snap = mem.as_dict()
    res = run_approach(
        approach, message, st.session_state.history, st.session_state.user_msgs,
        mem, kb_embeddings, embedder, api_key=api_key, model=model,
    )
    st.session_state.turns.append({"raw": message, "approach": approach, "slots": slots_snap, **res})
    st.session_state.user_msgs.append(message)
    st.session_state.history.extend([f"User: {message}", f"Assistant: {res['reply']}"])


def render_turn_expander(turn):
    """Display the 'How the system handled this' breakdown for a single turn."""
    with st.expander("How the system handled this", expanded=False):
        st.markdown(f"**1. Raw message:** `{turn['raw']}`")
        st.markdown(f"**2. Query sent to retriever ({turn['approach']}):** `{turn['query_sent']}`")
        st.markdown(f"**3. Current slot memory:** `{turn['slots']}`")
        st.markdown("**4. Top-3 retrieved chunks (cosine similarity):**")
        top3_df = pd.DataFrame(turn["top3"], columns=["Chunk ID", "Cosine Score", "Chunk Text"])
        st.dataframe(top3_df, width="stretch", hide_index=True)
        st.markdown(f"**5. Bot reply (top-1 chunk text):** {turn['reply']}")
        if turn.get("warning"):
            st.warning(turn["warning"])


def render_sidebar():
    """Render sidebar controls and return (selected_approach, api_key, model_name, model_note)."""
    with st.sidebar:
        st.header("Configuration")
        sidebar_key = st.text_input("Groq API Key (optional)", type="password", help="Leave blank to use offline fallback.")
        api_key = get_api_key(sidebar_key)
        model_name, model_note = get_selected_model(api_key)
        st.markdown(f"**Active LLM:** `{model_name}`")
        if model_note and api_key:
            st.caption(model_note)
        approach = st.radio("Retrieval Approach", ["A", "B", "C", "D"], index=3, format_func=lambda k: APPROACH_LABELS[k])
        if st.button("Reset conversation", width="stretch"):
            reset_conversation()
            st.rerun()
        st.caption(f"KB: 20 chunks ({KB_DISCLAIMER})")
    return approach, api_key, model_name


def render_live_demo(approach, kb_embeddings, embedder, api_key, model):
    """Render Tab 1: quick-start demo buttons, chat history with explainers, and chat input."""
    st.caption("Send the 5-turn demo conversation one message at a time or type your own question below:")
    cols = st.columns(5)
    for idx, q in enumerate(DEMO_TURNS):
        if cols[idx].button(f"T{idx+1}: {q[:20]}...", key=f"demo_btn_{idx}", help=q, width="stretch"):
            process_user_message(q, approach, kb_embeddings, embedder, api_key, model)
            st.rerun()

    for turn in st.session_state.turns:
        with st.chat_message("user"):
            st.write(turn["raw"])
        with st.chat_message("assistant"):
            st.write(turn["reply"])
            render_turn_expander(turn)

    user_msg = st.chat_input("Ask about Udaipur monuments, timings, tickets, or boat rides...")
    if user_msg:
        process_user_message(user_msg, approach, kb_embeddings, embedder, api_key, model)
        st.rerun()


def _build_compare_df(test_msg, kb_embeddings, embedder, api_key, model):
    """Run all four approaches on test_msg using current history and return a DataFrame."""
    sim_mem = SlotMemory()
    for u in st.session_state.user_msgs:
        sim_mem.update(u)
    sim_mem.update(test_msg)
    rows = []
    for app in ["A", "B", "C", "D"]:
        res = run_approach(app, test_msg, st.session_state.history, st.session_state.user_msgs, sim_mem, kb_embeddings, embedder, api_key, model)
        top1_id, top1_score, top1_text = res["top3"][0]
        rows.append({"Approach": app, "Query Sent to Retriever": res["query_sent"], "Top-1 Chunk ID": top1_id, "Score": top1_score, "Top-1 Chunk Text": top1_text})
    return pd.DataFrame(rows)


def render_compare_tab(kb_embeddings, embedder, api_key, model):
    """Render Tab 2: run Approaches A-D side by side on the same message using live history."""
    st.info("Note: This demo uses illustrative dummy data and a small 20-chunk knowledge base.")
    test_msg = st.text_input("Follow-up message to compare across A–D", value="And the ticket price for students?")
    if not test_msg.strip():
        return
    df = _build_compare_df(test_msg, kb_embeddings, embedder, api_key, model)
    majority_id = df["Top-1 Chunk ID"].mode().iloc[0]
    diff_exists = df["Top-1 Chunk ID"].nunique() > 1

    def highlight_diff(row):
        if diff_exists and row["Top-1 Chunk ID"] != majority_id:
            return ["background-color: #fff3cd; color: #000000"] * len(row)
        return [""] * len(row)

    st.dataframe(df.style.apply(highlight_diff, axis=1), width="stretch", hide_index=True)
    if diff_exists:
        st.caption("Highlighted rows retrieved a different Top-1 chunk than the majority outcome.")


def _compute_cost_table(n_eval, n_month, in_price, out_price):
    """Render editable Task 87.3 inputs and return the computed comparison DataFrame."""
    default_df = pd.DataFrame({
        "Approach": ["A", "B", "C", "D"],
        "Accuracy (%)": [41.0, 63.0, 86.0, 91.0],
        "Input Tokens": [0, 60, 450, 500],
        "Output Tokens": [0, 0, 30, 35],
        "Latency (s)": [0.0, 0.0, 0.6, 0.7],
    })
    edited = st.data_editor(default_df, disabled=["Approach"], hide_index=True, width="stretch")
    edited["Correct / Eval"] = (edited["Accuracy (%)"] / 100.0 * n_eval).round(1)
    edited["Cost / Turn (Rs)"] = (edited["Input Tokens"] * in_price + edited["Output Tokens"] * out_price) / 1_000_000
    edited["Monthly Cost (Rs)"] = (edited["Cost / Turn (Rs)"] * n_month).round(2)
    return edited


def render_cost_calculator():
    """Render Tab 3: interactive Task 87.3 accuracy, latency, and cost calculator."""
    c1, c2, c3, c4 = st.columns(4)
    n_eval = c1.number_input("Evaluation turns", min_value=1, value=480, step=10)
    n_month = c2.number_input("Monthly follow-up turns", min_value=1, value=90000, step=1000)
    in_price = c3.number_input("Input price (Rs / 1M tok)", min_value=0.0, value=10.0, step=1.0)
    out_price = c4.number_input("Output price (Rs / 1M tok)", min_value=0.0, value=40.0, step=1.0)
    edited = _compute_cost_table(n_eval, n_month, in_price, out_price)
    st.dataframe(edited, hide_index=True, width="stretch")

    row_c, row_d = edited[edited["Approach"] == "C"].iloc[0], edited[edited["Approach"] == "D"].iloc[0]
    extra_cost = row_d["Monthly Cost (Rs)"] - row_c["Monthly Cost (Rs)"]
    extra_correct = ((row_d["Accuracy (%)"] - row_c["Accuracy (%)"]) / 100.0) * n_month
    cost_per_extra = (extra_cost / extra_correct) if extra_correct else 0.0
    m1, m2, m3 = st.columns(3)
    m1.metric("D vs C Extra Monthly Cost", f"Rs {extra_cost:,.2f}")
    m2.metric("Extra Correct Retrievals / Month", f"{extra_correct:,.0f}")
    m3.metric("Cost / Additional Correct Retrieval", f"Rs {cost_per_extra:.4f}")
    st.bar_chart(edited.set_index("Approach")["Accuracy (%)"])
    st.success(
        f"Recommendation: Choose Approach D ({row_d['Accuracy (%)']:.0f}% accuracy, {row_d['Latency (s)']} s latency, "
        f"Rs {row_d['Monthly Cost (Rs)']:,.0f}/month) — for Rs {extra_cost:,.2f}/month more than C "
        f"(Rs {row_c['Monthly Cost (Rs)']:,.0f}/month), it delivers {extra_correct:,.0f} extra correct retrievals "
        f"at Rs {cost_per_extra:.4f} each."
    )


CONCEPT_CARDS = [
    ("RAG (Retrieval-Augmented Generation)", "Fetches relevant chunks from a knowledge base first, then grounds the answer in those retrieved facts."),
    ("Retrieval vs Generation", "Retrieval finds the right source chunk (using embeddings); generation writes the final user-facing reply."),
    ("Embeddings & Cosine Similarity", "all-MiniLM-L6-v2 maps text to normalized vectors; cosine similarity ranks chunks by dot product."),
    ("Coreference", "Pronouns like 'it' or 'there' pointing back to an entity named earlier (e.g., 'Is it open on Mondays?')."),
    ("Ellipsis", "Omitting the subject altogether because it feels implied (e.g., 'And the ticket price for students?')."),
    ("Query Rewriting", "A small LLM turns a follow-up + history into one self-contained search query before retrieval."),
    ("Slot Memory (Store / Reset / Summarise)", "Stores site, date, and visitor type; resets site on switch (keeping date/visitor type); summarises >6 messages."),
    ("Topic-Switch Error", "Carrying an old site into a new question (e.g., 'City Palace boating at Fateh Sagar') pulls wrong chunks."),
]


def render_concepts_tab():
    """Render Tab 4: plain-English concept cards, REWRITE_PROMPT, and 30-second viva pitch."""
    col_a, col_b = st.columns(2)
    for idx, (title, body) in enumerate(CONCEPT_CARDS):
        with (col_a if idx % 2 == 0 else col_b).container(border=True):
            st.markdown(f"**{title}**")
            st.write(body)
    st.subheader("Rewrite Prompt (Task 87.4a)")
    st.code(REWRITE_PROMPT, language="text")
    st.subheader("30-Second Viva Explanation")
    st.info(
        "1. In multi-turn RAG, follow-up questions fail because ellipsis and pronouns ('it', 'there') hide the site name.\n"
        "2. Joining raw past messages (Approach B) leaks old topics when a visitor switches attractions.\n"
        "3. Approach C uses a small LLM to rewrite the turn into one standalone query from the last 6 messages.\n"
        "4. Approach D adds SlotMemory (site, date, visitor type) and summarises older turns, raising accuracy to 91%.\n"
        "5. That 5-point gain costs only Rs 63 extra per month for 90,000 turns—about 1.4 paise per extra correct answer."
    )


def main():
    """Configure page, load cached RAG resources, and render the 4 application tabs."""
    st.set_page_config(page_title="Case 87 – Udaipur RAG Follow-Up", layout="wide")
    init_state()
    embedder, kb_embeddings = get_rag_resources()
    approach, api_key, model_name = render_sidebar()

    st.title("Case 67 – Udaipur Lakes Tourism Board")
    st.write("Follow-up questions in RAG chat fail when retrieval sees only the latest message; compare query rewriting and slot memory (A–D).")
    if not api_key:
        st.warning("Offline Fallback Mode: No Groq API key provided. Using hand-written / slot-aware fallback rewrites instead of live LLM calls.")

    t1, t2, t3, t4 = st.tabs(["Live Demo", "Compare A-D", "Cost Calculator (Task 87.3)", "Concepts & Prompt"])
    with t1:
        render_live_demo(approach, kb_embeddings, embedder, api_key, model_name)
    with t2:
        render_compare_tab(kb_embeddings, embedder, api_key, model_name)
    with t3:
        render_cost_calculator()
    with t4:
        render_concepts_tab()


if __name__ == "__main__":
    main()
