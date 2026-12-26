"""Grounded generation via Groq.

Three differences from the lab's `07_prompting.py`:

**It never fails silently.** The lab returned the string "Missing OPENROUTER_API_KEY." as
if it were an answer, so a misconfigured deployment looked like a working one that had
nothing to say. A missing key raises.

**Structured output.** The model returns JSON, so the citations can be checked in code:
an id the model cites that was never shown is a hallucination signal, and free text would
have hidden it completely.

**The refusal happens before the model, not after.** If the best reranked score is below
the calibrated floor, retrieval has already failed, and telling a model to be careful with
irrelevant context is far less reliable than never sending it. This is also what stops the
bill growing on questions the corpus cannot answer.
"""
import json
import os
import time
from functools import lru_cache
from importlib import import_module

from dotenv import load_dotenv
from openai import OpenAI

context_mod = import_module("06_retrieve_context")

load_dotenv()

GROQ_DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
GEMINI_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def _secret(name):
    value = os.getenv(name, "")
    if not value:
        try:  # Streamlit Cloud keeps secrets in st.secrets, not in a .env file
            import streamlit as st

            value = st.secrets.get(name, "")
        except Exception:
            value = ""
    return value


def get_api_config():
    """Return (api_key, base_url, model, fast_model) for whichever provider key is set."""
    groq_key = _secret("GROQ_API_KEY")
    gemini_key = _secret("GEMINI_API_KEY")
    if groq_key:
        return (
            groq_key,
            _secret("LLM_BASE_URL") or GROQ_DEFAULT_BASE_URL,
            _secret("GROQ_MODEL") or "llama-3.3-70b-versatile",
            _secret("GROQ_FAST_MODEL") or "llama-3.1-8b-instant",
        )
    if gemini_key:
        return (
            gemini_key,
            _secret("GEMINI_BASE_URL") or GEMINI_DEFAULT_BASE_URL,
            _secret("GEMINI_MODEL") or "gemini-3.5-flash-lite",
            _secret("GEMINI_FAST_MODEL") or "gemini-3.5-flash-lite",
        )
    return (
        "",
        _secret("LLM_BASE_URL") or GROQ_DEFAULT_BASE_URL,
        _secret("GROQ_MODEL") or "llama-3.3-70b-versatile",
        _secret("GROQ_FAST_MODEL") or "llama-3.1-8b-instant",
    )


_, GROQ_BASE_URL, GROQ_MODEL, GROQ_FAST_MODEL = get_api_config()

# Set by calibrate.py. A hard-coded value lives on the reranker's output scale, so a model
# swap or a library version that changes the activation turns this into "refuse everything"
# or "answer everything" - with no exception raised either way.
ABSTAIN_FLOOR = float(os.getenv("ABSTAIN_FLOOR") or _secret("ABSTAIN_FLOOR") or "0.30")

SYSTEM_PROMPT = (
    "You are a customer-support assistant that answers strictly from supplied sources.\n"
    "Rules:\n"
    "1. Use only the numbered sources. Never add outside knowledge.\n"
    "2. If the sources do not answer the question, set answerable to false and leave answer empty.\n"
    "3. Cite the source numbers you actually used in source_ids.\n"
    "4. Be concise and practical: give the steps or the condition, not an apology.\n"
    "Reply with JSON only, no prose and no code fences, matching this schema:\n"
    '{"answerable": bool, "answer": string, "source_ids": [int], '
    '"confidence": "high"|"medium"|"low"}'
)


def get_api_key():
    return get_api_config()[0]


@lru_cache(maxsize=2)
def _build_client(api_key, base_url):
    return OpenAI(base_url=base_url, api_key=api_key)


def get_client():
    key, base_url, _, _ = get_api_config()
    if not key:
        raise RuntimeError(
            "API key is missing. Set GEMINI_API_KEY or GROQ_API_KEY in .env "
            "(locally) or Settings -> Secrets (on Streamlit Cloud).")
    return _build_client(key, base_url)


def chat_json(messages, model=None, max_tokens=700, retries=3):
    """Groq and Gemini enforce per-minute limits; a 429 is routine, not an error."""
    _, _, default_model, _ = get_api_config()
    target_model = model or default_model
    last = None
    for attempt in range(retries):
        try:
            resp = get_client().chat.completions.create(
                model=target_model, messages=messages, temperature=0,
                max_tokens=max_tokens, response_format={"type": "json_object"})
            return json.loads(resp.choices[0].message.content), dict(
                prompt_tokens=resp.usage.prompt_tokens,
                completion_tokens=resp.usage.completion_tokens)
        except Exception as e:
            last = e
            if "429" in str(e) or "rate" in str(e).lower():
                time.sleep(2 ** attempt)
                continue
            raise
    raise last


def answer_question(index, question, pkg=None):
    pkg = pkg or context_mod.build_context(index, question)

    if not pkg["sources"] or pkg["top_score"] < ABSTAIN_FLOOR:
        return dict(answerable=False, answer="", source_ids=[], bad_citations=[],
                    confidence="low", gated=True, usage=None, pkg=pkg)

    out, usage = chat_json([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",
         "content": f"Question:\n{pkg['query']}\n\nSources:\n{pkg['context_text']}"},
    ])

    valid = {s["source_id"] for s in pkg["sources"]}
    cited = [int(i) for i in out.get("source_ids", []) if str(i).lstrip("-").isdigit()]
    return dict(answerable=bool(out.get("answerable", False)),
                answer=str(out.get("answer", "")).strip(),
                source_ids=[i for i in cited if i in valid],
                bad_citations=[i for i in cited if i not in valid],
                confidence=out.get("confidence", "low"),
                gated=False, usage=usage, pkg=pkg)
