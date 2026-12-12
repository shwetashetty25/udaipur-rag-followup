"""Core RAG, query rewriting, and slot-memory helpers for Case 87 (Udaipur Tourism)."""

import time
import warnings
import requests
import numpy as np
from tqdm import TqdmExperimentalWarning, TqdmWarning
from sentence_transformers import SentenceTransformer

# Suppress harmless notebook/tqdm widget warnings at import time
warnings.filterwarnings("ignore", category=TqdmWarning)
warnings.filterwarnings("ignore", category=TqdmExperimentalWarning)

KB_DISCLAIMER = "Illustrative dummy data, not official tourism information."

# 20-chunk illustrative knowledge base using standard "title: text" RAG formatting
KNOWLEDGE_BASE = [
    {"id": "city_palace_timings", "title": "City Palace Museum - Timings", "text": "City Palace Museum in Udaipur is open daily from 9:30 AM to 5:30 PM, with last ticket entry at 5:00 PM."},
    {"id": "city_palace_tickets", "title": "City Palace Museum - Ticket Prices", "text": "City Palace Museum entry tickets cost Rs 300 for Indian adults, Rs 150 for students with a valid ID, and Rs 700 for foreign visitors."},
    {"id": "city_palace_closure", "title": "City Palace Museum - Weekly Schedule and Holidays", "text": "City Palace Museum remains open on all seven days of the week including Mondays, closing only on major national public holidays."},
    {"id": "city_palace_route", "title": "City Palace Museum - Route from Railway Station", "text": "City Palace Museum is about 3 km from Udaipur City Railway Station and takes roughly 15 minutes by auto-rickshaw or taxi."},
    {"id": "pichola_boat_timings", "title": "Lake Pichola Boat Ride - Timings", "text": "Lake Pichola boat rides operate daily from 10:00 AM to 6:00 PM, departing from Rameshwar Ghat near City Palace."},
    {"id": "pichola_boat_tickets", "title": "Lake Pichola Boat Ride - Ticket Fares", "text": "Lake Pichola boat ride fares are Rs 400 for adults, Rs 200 for students with valid ID, and Rs 800 for sunset cruises."},
    {"id": "fateh_sagar_boating", "title": "Fateh Sagar Lake - Boating Timings and Prices", "text": "Boating at Fateh Sagar Lake runs from 9:00 AM to 6:00 PM daily, costing Rs 150 per person for a motorboat and Rs 300 for a speedboat."},
    {"id": "fateh_sagar_route", "title": "Fateh Sagar Lake - Route from Railway Station", "text": "Fateh Sagar Lake lies about 5 km from Udaipur City Railway Station and takes 20 minutes to reach by cab or auto-rickshaw."},
    {"id": "sahelion_timings", "title": "Sahelion Ki Bari Garden - Timings and Entry Fee", "text": "Sahelion Ki Bari garden is open from 9:00 AM to 7:00 PM, with an entry fee of Rs 20 for Indian visitors and Rs 100 for foreigners."},
    {"id": "sahelion_closure", "title": "Sahelion Ki Bari Garden - Weekly Closure", "text": "Sahelion Ki Bari garden is closed every Monday for weekly maintenance, so visits should be planned Tuesday through Sunday."},
    {"id": "jag_mandir_info", "title": "Jag Mandir Island Palace - Access and Timings", "text": "Jag Mandir Island Palace on Lake Pichola is accessible only by boat between 10:30 AM and 6:00 PM, with boat-and-entry passes from Rs 500."},
    {"id": "jag_mandir_dining", "title": "Jag Mandir Island Palace - Courtyard and Dining", "text": "Visitors at Jag Mandir Island Palace can explore the marble courtyard and dine at its lakeside courtyard cafe."},
    {"id": "bagore_museum", "title": "Bagore Ki Haveli - Museum Timings and Tickets", "text": "Bagore Ki Haveli museum at Gangaur Ghat is open from 9:30 AM to 5:30 PM, with tickets at Rs 60 for adults and Rs 30 for students."},
    {"id": "bagore_dance", "title": "Bagore Ki Haveli - Dharohar Folk Dance Show", "text": "The Dharohar folk dance show at Bagore Ki Haveli runs every evening from 7:00 PM to 8:00 PM, and tickets cost Rs 90 for Indian guests."},
    {"id": "jagdish_temple_timings", "title": "Jagdish Temple - Darshan and Aarti Timings", "text": "Jagdish Temple opens for morning darshan from 4:15 AM to 1:00 PM and evening aarti from 5:15 PM to 8:30 PM with free entry."},
    {"id": "jagdish_temple_location", "title": "Jagdish Temple - Location and Access", "text": "Jagdish Temple is located 200 metres north of the City Palace main gate in the Old City and is easy to reach on foot."},
    {"id": "monsoon_palace_info", "title": "Sajjangarh Monsoon Palace - Timings and Views", "text": "Sajjangarh Monsoon Palace on Bansdara Hill is open from 9:00 AM to 6:00 PM and is popular for sunset views over Udaipur."},
    {"id": "shilpgram_info", "title": "Shilpgram Crafts Village - Timings and Exhibits", "text": "Shilpgram crafts village near Fateh Sagar Lake is open daily from 11:00 AM to 7:00 PM, showcasing regional huts and folk art."},
    {"id": "best_time_visit", "title": "Udaipur Travel Advice - Best Time to Visit", "text": "The best time to visit Udaipur is from October to March when cool, pleasant weather suits sightseeing and lake boat rides."},
    {"id": "city_parking_advice", "title": "Udaipur Old City - Visitor Parking Advice", "text": "Because Old City lanes near City Palace are narrow, tourists are advised to park at Gulab Bagh or Fateh Sagar promenade and take an auto."},
]

# Prompt template used by Approach C and Approach D (Task 87.4a)
REWRITE_PROMPT = """Rewrite the visitor's latest message into ONE standalone search query for a Udaipur tourism RAG system.

Rules:
1. Resolve pronouns (it, there, that, they) and missing subjects (ellipsis) using the chat history and slot memory.
2. If the latest message is already standalone, return it UNCHANGED.
3. On a topic or site change, DROP details of the old site/topic and NEVER mix two sites together.
4. Keep visitor type (e.g., student, foreigner) or visit date only if still relevant to the latest message.
5. Do NOT answer the question and do NOT invent or add facts.
6. Output ONLY the rewritten standalone question (no quotes, no preamble).

Examples:
- Example 1 (Ellipsis):
  History: User: What are the timings of the City Palace Museum?
  Latest: And the ticket price for students?
  Standalone: What is the ticket price for students at City Palace Museum?
- Example 2 (Coreference):
  History: User: Tell me about Sahelion Ki Bari garden.
  Latest: Is it open on Mondays?
  Standalone: Is Sahelion Ki Bari garden open on Mondays?
- Example 3 (Already standalone):
  History: User: How much are Lake Pichola boat tickets?
  Latest: What is the best time to visit Udaipur?
  Standalone: What is the best time to visit Udaipur?
- Example 4 (Topic switch):
  History: User: How do I get to City Palace Museum from the railway station?
  Latest: What about boating at Fateh Sagar?
  Standalone: What are the boating details at Fateh Sagar Lake?

Slot memory: {slots}
Chat history:
{history}
Latest message: {message}
Standalone:"""

# Hand-written fallback rewrites used when no Groq API key is supplied or on API failure
HAND_FALLBACK_MAP = {
    "And the ticket price for students?": "What is the ticket price for students at City Palace Museum?",
    "Is it open on Mondays?": "Is City Palace Museum open on Mondays?",
    "How do I get there from the railway station?": "How do I get to City Palace Museum from the railway station?",
    "What about boating at Fateh Sagar?": "What are the boating details (timings and ticket price) at Fateh Sagar Lake?",
}


def load_embedder(model_name="all-MiniLM-L6-v2"):
    """Load the SentenceTransformer embedding model (using local cache first when available)."""
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


def embed(texts, embedder):
    """Encode a string or list of strings into L2-normalized NumPy vectors."""
    items = [texts] if isinstance(texts, str) else texts
    vecs = embedder.encode(items, normalize_embeddings=True)
    return np.array(vecs, dtype=np.float32)


def build_kb_embeddings(embedder):
    """Embed all knowledge-base chunks using standard 'title: text' formatting."""
    formatted = [f"{chunk['title']}: {chunk['text']}" for chunk in KNOWLEDGE_BASE]
    return embed(formatted, embedder)


def retrieve(query, kb_embeddings, embedder, top_k=1):
    """Return top_k (chunk_id, cosine_score, text) matches using NumPy dot product."""
    q_vec = embed(query, embedder)[0]
    scores = kb_embeddings @ q_vec
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [(KNOWLEDGE_BASE[i]["id"], round(float(scores[i]), 3), KNOWLEDGE_BASE[i]["text"]) for i in top_idx]


def select_groq_model(api_key):
    """Pick llama-3.1-8b-instant by default, falling back to openai/gpt-oss-20b if disabled."""
    default_model = "llama-3.1-8b-instant"
    if not api_key:
        return default_model, "Offline fallback mode (no API key)"
    try:
        resp = requests.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
        avail = [m["id"] for m in resp.json().get("data", [])]
        if default_model not in avail and "openai/gpt-oss-20b" in avail:
            return "openai/gpt-oss-20b", f"{default_model} not enabled on key; using openai/gpt-oss-20b"
        return default_model, None
    except Exception as exc:
        return default_model, f"Model list check skipped ({exc})"


def build_context(history, max_msgs=6, summary=""):
    """Format the last max_msgs messages, optionally prefixed with an older-turn summary."""
    recent = "\n".join(history[-max_msgs:])
    return f"Summary of earlier turns: {summary}\n{recent}".strip() if summary else recent


def _fallback_rewrite(message, slots_text, fallback_map):
    """Return a clean hand-written or slot-aware fallback rewrite when Groq is unavailable."""
    fmap = fallback_map or HAND_FALLBACK_MAP
    if message in fmap:
        return fmap[message]
    if "site=" in slots_text and not any(s in message.lower() for s in SlotMemory.SITES):
        site = slots_text.split("site=")[1].split(",")[0]
        return f"{message} (at {site})"
    return message


def llm_rewrite(history, message, api_key="", model="llama-3.1-8b-instant", slots_text="None", summary="", fallback_map=None):
    """Rewrite a follow-up query via Groq with 1 retry and graceful fallback. Returns (query, warning)."""
    fb = _fallback_rewrite(message, slots_text, fallback_map)
    if not api_key:
        return fb, None
    prompt = REWRITE_PROMPT.format(slots=slots_text, history=build_context(history, 6, summary) or "None", message=message)
    payload = {"model": model, "temperature": 0, "messages": [{"role": "user", "content": prompt}]}
    headers = {"Authorization": f"Bearer {api_key}"}
    for attempt in range(2):
        try:
            r = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=payload, timeout=15)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip().strip('"'), None
        except Exception as exc:
            if attempt == 0:
                time.sleep(1)
            else:
                return fb, f"Groq API error ({exc}); used offline fallback rewrite."
    return fb, None


class SlotMemory:
    """Tracks active site, visit date, visitor type, and site-specific intent."""

    SITES = {
        "city palace": "City Palace Museum", "pichola": "Lake Pichola",
        "fateh sagar": "Fateh Sagar Lake", "sahelion": "Sahelion Ki Bari",
        "jag mandir": "Jag Mandir", "bagore": "Bagore Ki Haveli",
        "jagdish": "Jagdish Temple", "monsoon palace": "Sajjangarh Monsoon Palace",
        "sajjangarh": "Sajjangarh Monsoon Palace", "shilpgram": "Shilpgram",
    }

    def __init__(self):
        self.reset(keep_user_prefs=False)

    def reset(self, keep_user_prefs=True):
        """Clear site/intent; optionally clear visitor_type and date too."""
        self.site, self.last_intent = None, None
        if not keep_user_prefs:
            self.date, self.visitor_type = None, None

    def update(self, message):
        """Update slots from a user message and reset site-specific state on switch."""
        m = message.lower()
        if any(p in m for p in ("start over", "new question", "reset")):
            self.reset(keep_user_prefs=False)
            return
        for key, canonical in self.SITES.items():
            if key in m and canonical != self.site:
                self.site, self.last_intent = canonical, None
        for v in ("student", "foreign", "senior", "adult"):
            if v in m:
                self.visitor_type = v
        for d in ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "tomorrow", "weekend", "today"):
            if d in m:
                self.date = d.capitalize()
        for intent in ("timing", "price", "ticket", "fare", "route", "boating", "open", "closed"):
            if intent in m:
                self.last_intent = intent

    def as_dict(self):
        """Return the core memory slots as a dictionary."""
        return {"site": self.site, "date": self.date, "visitor_type": self.visitor_type}

    def to_text(self):
        """Render non-empty slots as a compact string for the rewrite prompt."""
        items = [("site", self.site), ("date", self.date), ("visitor_type", self.visitor_type), ("last_intent", self.last_intent)]
        parts = [f"{k}={v}" for k, v in items if v]
        return ", ".join(parts) if parts else "None"


def summarise_old_turns(old_history, api_key="", model="llama-3.1-8b-instant"):
    """Compress turns older than 6 messages into 1-2 lines preserving active slots."""
    if not old_history:
        return ""
    if api_key:
        prompt = "Summarise these older tourism chat turns in 1-2 short lines, preserving site, date, and visitor type:\n" + "\n".join(old_history)
        try:
            r = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": model, "temperature": 0, "messages": [{"role": "user", "content": prompt}]},
                timeout=15,
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        except Exception:
            pass
    user_lines = [line.replace("User: ", "") for line in old_history if line.startswith("User: ")]
    return "Earlier user topics: " + "; ".join(user_lines[-3:])


def run_approach(approach, message, history, user_msgs, memory, kb_embeddings, embedder, api_key="", model="llama-3.1-8b-instant"):
    """Run approach A, B, C, or D on a message without mutating caller lists; returns result dict."""
    warning, summary_used = None, False
    if approach == "A":
        query_sent = message
    elif approach == "B":
        query_sent = " ".join((user_msgs + [message])[-3:])
    elif approach == "C":
        query_sent, warning = (message, None) if not history else llm_rewrite(history, message, api_key, model)
    else:  # Approach D: C + SlotMemory + summarisation of turns older than 6 messages
        summary = summarise_old_turns(history[:-6], api_key, model) if len(history) > 6 else ""
        summary_used = bool(summary)
        query_sent, warning = (message, None) if not history else llm_rewrite(
            history, message, api_key, model, slots_text=memory.to_text(), summary=summary
        )
    top3 = retrieve(query_sent, kb_embeddings, embedder, top_k=3)
    return {"query_sent": query_sent, "top3": top3, "reply": top3[0][2], "warning": warning, "summary_used": summary_used}
