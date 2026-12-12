# Udaipur Lakes Tourism Board: Follow-Up Questions in RAG Chat

*Standalone Query Rewriting and Conversation Memory*

A Jupyter notebook and Streamlit app that show why a RAG chatbot fails on follow-up questions such as *"And the ticket price for students?"*, and compare four ways to fix it on **accuracy, latency and cost**.

---

## The problem

The tourism board's chatbot answers questions about monuments, timings, tickets and boat rides. First questions work, but follow-ups often fail because the retriever sees **only the latest message**:

| Turn | Visitor says | What goes wrong |
|---|---|---|
| 1 | "What are the timings of the City Palace Museum?" | Works |
| 2 | "And the ticket price for students?" | **Ellipsis**: the subject is missing |
| 3 | "Is it open on Mondays?" | **Coreference**: "it" has no anchor |
| 4 | "How do I get there from the railway station?" | **Coreference**: "there" has no anchor |

The case study reports about 90,000 follow-up turns a month, with four approaches tested on 480 follow-up turns.

## Approaches compared

| | Approach | Extra LLM call |
|---|---|---|
| **A** | Latest message only | No |
| **B** | Last 3 user messages joined | No |
| **C** | Small LLM rewrites the follow-up into a standalone question (last 6 messages) | Yes |
| **D** | C + **slot memory** (current site, date, visitor type) | Yes |

## How it works

```
User message
   -> update chat history + slot memory (site, date, visitor type)
   -> small LLM rewrites it into a standalone question   (Approaches C, D)
   -> embed the query with all-MiniLM-L6-v2
   -> cosine similarity against the 20 knowledge-base chunks
   -> top-1 chunk
```

- **Retriever:** `all-MiniLM-L6-v2` embeddings (sentence-transformers) and a NumPy dot product, which equals cosine similarity because the vectors are normalised. No vector database is needed for 20 chunks.
- **Rewriter:** a small LLM on Groq at `temperature=0`. The default is `llama-3.1-8b-instant`. If it isn't enabled on your key, the code falls back to `openai/gpt-oss-20b`. It retries on rate limits (HTTP 429) and falls back to hand-written rewrites if the API keeps failing.
- **Rewrite prompt:** 6 rules (resolve pronouns, return standalone messages unchanged, drop the old site on a topic switch, keep visitor type only if relevant, never invent facts, output only the question) plus 4 few-shot examples.
- **Slot memory:** stores `site`, `date`, `visitor_type` and `last_intent`. It resets the site and intent on a topic switch, keeps `date` and `visitor_type`, and summarises turns older than 6 messages.

## Repository structure

| File | Purpose |
|---|---|
| `Udaipur_RAG_FollowUp.ipynb` | Self-contained project notebook (Tasks 87.1 to 87.4, evaluation, cost analysis) |
| `app.py` | Streamlit app with 4 tabs |
| `rag_core.py` | Shared backend: knowledge base, `embed()`, `retrieve()`, `REWRITE_PROMPT`, `llm_rewrite()`, `SlotMemory`, `summarise_old_turns()` |
| `requirements.txt` | Python dependencies |

## Streamlit app tabs

1. **Live Demo:** chat with the bot or click through the 5-turn demo. Every reply has a "How the system handled this" panel showing the raw message, the query sent to the retriever, the slot memory, the top-3 chunks with scores, and the reply.
2. **Compare A-D:** run one follow-up through all four approaches and see which chunk each one retrieves.
3. **Cost Calculator (Task 87.3):** editable inputs for accuracy, tokens, price and volume, with monthly cost and cost per additional correct retrieval.
4. **Concepts & Prompt:** plain-English explanations, the rewrite prompt and a 30-second summary.

## Setup and run

**Requirements:** Python 3.9+ and an internet connection for the first run (to download the embedding model).

```bash
# 1. Clone
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

# 2. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Groq API key (optional)

Get a free key at [console.groq.com](https://console.groq.com) → **API Keys**. **Never commit your key to the repo.**

```bash
# Mac / Linux
export GROQ_API_KEY="your_groq_key_here"

# Windows PowerShell
$env:GROQ_API_KEY="your_groq_key_here"
```

### Run the Streamlit app

```bash
streamlit run app.py
```

### Run the notebook

```bash
jupyter notebook Case87_Udaipur_RAG_FollowUp.ipynb
```

## Results

**Demo evaluation:** 5 labelled conversations, 15 follow-up turns (ellipsis, coreference, topic switches and standalone turns). One run with the live LLM (30 live rewrites, 0 fallbacks) gave:

| Approach | Accuracy |
|---|---|
| A: latest only | 80% |
| B: last 3 joined | 20% |
| C: LLM rewrite | 100% |
| D: C + slot memory | 100% |

Exact numbers can vary slightly between runs. With only 15 turns, each turn is about 6.7 percentage points. These are **illustrative** and do not match the official case-study percentages below.

**Cost analysis (official case-study figures, Rs 10 / Rs 40 per million input / output tokens, 90,000 follow-ups a month):**

| Approach | Correct (of 480) | Latency | Cost per turn | Monthly cost |
|---|---|---|---|---|
| A | 41% (about 197) | 0 | Rs 0 | Rs 0 |
| B | 63% (about 302) | 0 | Rs 0.0006 | Rs 54 |
| C | 86% (about 413) | 0.6 s | Rs 0.0057 | Rs 513 |
| D | 91% (about 437) | 0.7 s | Rs 0.0064 | Rs 576 |

**Recommendation: Approach D.** It costs Rs 63 a month more than C and adds 0.1 s, but gives about 4,500 more correct retrievals a month, roughly **Rs 0.014 (1.4 paise) each**. C is the simpler baseline if slot-memory upkeep isn't wanted.

## Limitations

- The knowledge base is dummy data (20 chunks), and the test set is small (15 turns).
- Our run did not reproduce every failure in the case study's Table 87.1: Approach A retrieved all four turns correctly on this small knowledge base.
- Slot extraction is keyword-based, and retrieval is top-1 only.
- The project covers retrieval only. It generates no final answers.
- The free Groq tier is rate limited, and the default model may not be enabled on every key.

## Tech stack

Python · sentence-transformers (`all-MiniLM-L6-v2`) · NumPy · pandas · matplotlib · requests · Groq API · Streamlit · Jupyter

## Author

**[Shweta Shetty]** 

*Built for academic purposes.*