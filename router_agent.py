"""
Router Lab's LangGraph flow.

Four steps per message:

  1. classify   — one cheap LLM call reads the message and returns a
     structured judgment: how capable a model this needs (tier 1-5), and
     a few flags (contains_code, needs_deep_reasoning, sensitive_data,
     creative) plus a one-sentence plain-English note. Skipped entirely
     if the user manually picked a model (forced_model set).
  2. route      — plain Python, no LLM call. Applies the actual policy:
     sensitive-data restriction, daily budget cap, then picks the
     cheapest enabled model (by estimated cost) that clears the required
     tier. Produces the full candidate list + reasoning for the UI.
  3. call       — sends the real request to the chosen model through the
     shared LiteLLM proxy. If that call fails, retries once against the
     next-cheapest candidate and marks fallback_used.
  4. finalize   — computes the real cost of what was actually used, a
     baseline cost (same token counts, priced at the most expensive
     *enabled* model) to show what routing saved, and persists the whole
     decision.

Model calls go through the shared LiteLLM proxy, same as every other app
on this platform, so cost/latency data is real, not estimated after the
fact — the only place an estimate is used is *during* routing itself
(before we know real token counts), and that's called out explicitly.
"""

import json
import os
import time
from typing import Any, Dict, List, Optional, TypedDict

from openai import OpenAI
from langgraph.graph import StateGraph, END

import db

CLASSIFIER_MODEL = os.environ.get("ROUTER_CLASSIFIER_MODEL", "gpt-4o-mini")
ASSUMED_OUTPUT_TOKENS = 300  # used only to *rank* candidates before a real call happens


def _client() -> OpenAI:
    return OpenAI(
        base_url=os.environ.get("LITELLM_BASE_URL", "http://litellm:4000"),
        api_key=os.environ.get("LITELLM_MASTER_KEY", "sk-not-set"),
    )


class RouterState(TypedDict):
    session_id: str
    message: str
    history: List[Dict[str, str]]
    forced_model: Optional[str]
    classification: Dict[str, Any]
    candidates: List[Dict[str, Any]]
    chosen: Dict[str, Any]
    reasoning: str
    fallback_used: bool
    reply: str
    prompt_tokens: int
    completion_tokens: int
    actual_cost: float
    baseline_cost: float
    saved: float
    latency_ms: float
    error: Optional[str]


CLASSIFY_SYSTEM_PROMPT = """You are the routing classifier for a multi-model LLM gateway.
Read the user's message (and any short conversation history given) and return ONLY a JSON
object — no markdown fences, no commentary — shaped like:

{"tier_required": 3, "contains_code": false, "needs_deep_reasoning": false, "sensitive_data": false, "creative": false, "note": "one short plain-English sentence"}

Guidance:
- tier_required is 1 (trivial: greetings, simple lookups) through 5 (frontier-level
  reasoning, hard multi-step analysis, or high-stakes correctness needed).
- sensitive_data is true if the message contains or asks the model to handle personal,
  medical, financial, or other private/confidential information.
- "note" should read naturally to someone non-technical, e.g. "Simple factual question,
  no reasoning or code involved."
"""


def _extract_json(raw: str) -> Dict[str, Any]:
    cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(cleaned)


def classify_node(state: RouterState) -> RouterState:
    if state.get("forced_model"):
        state["classification"] = {
            "skipped": True,
            "note": "Manual override — you picked the model directly, so classification was skipped.",
        }
        return state
    try:
        resp = _client().chat.completions.create(
            model=CLASSIFIER_MODEL,
            messages=[
                {"role": "system", "content": CLASSIFY_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps({
                    "message": state["message"],
                    "recent_history": state.get("history", [])[-4:],
                })},
            ],
            temperature=0,
            extra_body={"metadata": {
                "trace_name": "router-classify",
                "tags": ["app:router-lab", "flow:classify", f"model:{CLASSIFIER_MODEL}"],
            }},
        )
        state["classification"] = _extract_json(resp.choices[0].message.content)
    except Exception as exc:
        # Fail safe: if the classifier itself breaks, assume the middle tier
        # rather than blocking the whole router on a parsing bug.
        state["classification"] = {
            "tier_required": 3, "contains_code": False, "needs_deep_reasoning": False,
            "sensitive_data": False, "creative": False,
            "note": f"Classifier call failed ({exc.__class__.__name__}) — defaulted to a middle capability tier.",
        }
    return state


def _estimate_cost(model_row: Dict[str, Any], input_tokens: int, output_tokens: int = ASSUMED_OUTPUT_TOKENS) -> float:
    return round(
        (input_tokens / 1000.0) * model_row["cost_per_1k_input"]
        + (output_tokens / 1000.0) * model_row["cost_per_1k_output"],
        6,
    )


def route_node(state: RouterState) -> RouterState:
    models = db.list_models(enabled_only=True)
    if not models:
        state["error"] = "No enabled models configured."
        return state

    input_tokens_est = max(1, len(state["message"]) // 4)

    # --- Manual override: skip policy entirely ---
    if state.get("forced_model"):
        chosen = next((m for m in models if m["litellm_model_name"] == state["forced_model"]), None)
        if not chosen:
            state["error"] = f"Selected model '{state['forced_model']}' is not enabled."
            return state
        state["chosen"] = chosen
        state["candidates"] = [{**chosen, "estimated_cost": _estimate_cost(chosen, input_tokens_est), "considered": True}]
        state["reasoning"] = f"Manual override: you selected {chosen['display_name']} directly."
        return state

    classification = state["classification"]
    tier_required = classification.get("tier_required", 3)
    sensitive = bool(classification.get("sensitive_data"))

    budget = db.get_daily_budget()
    spent = db.spend_today()
    budget_capped = spent >= budget

    pool = models
    policy_notes = []

    if sensitive:
        trusted = [m for m in models if m["trusted_for_sensitive"]]
        if trusted:
            pool = trusted
            policy_notes.append(
                "Message flagged as containing sensitive data — restricted to models marked "
                "trusted-for-sensitive, regardless of capability tier."
            )
        else:
            policy_notes.append(
                "Message flagged as containing sensitive data, but no model is currently marked "
                "trusted-for-sensitive — falling back to the full pool. Consider marking one in the Models tab."
            )

    if budget_capped:
        policy_notes.append(
            f"Daily budget cap (${budget:.2f}) has been reached (${spent:.4f} spent today) — "
            "forcing the cheapest available model regardless of the required capability tier."
        )
        qualifying = pool
    else:
        qualifying = [m for m in pool if m["tier"] >= tier_required]
        if not qualifying:
            qualifying = sorted(pool, key=lambda m: -m["tier"])[:1]
            policy_notes.append(
                f"No enabled model meets the estimated required tier ({tier_required}) — "
                f"using the highest-tier model available instead."
            )

    scored = [
        {**m, "estimated_cost": _estimate_cost(m, input_tokens_est), "considered": True}
        for m in pool
    ]
    for c in scored:
        c["qualifies"] = any(q["id"] == c["id"] for q in qualifying)

    chosen = min(qualifying, key=lambda m: _estimate_cost(m, input_tokens_est))

    reasoning_parts = [classification.get("note", "").strip()]
    reasoning_parts += policy_notes
    if not budget_capped and not policy_notes:
        reasoning_parts.append(
            f"Required capability tier {tier_required} — {chosen['display_name']} is the cheapest "
            f"enabled model (estimated ${_estimate_cost(chosen, input_tokens_est):.5f}) that qualifies."
        )
    elif not any("cheapest" in p.lower() for p in policy_notes):
        reasoning_parts.append(f"Selected {chosen['display_name']} as the cheapest qualifying option.")

    state["chosen"] = chosen
    state["candidates"] = scored
    state["reasoning"] = " ".join(p for p in reasoning_parts if p)
    return state


def call_node(state: RouterState) -> RouterState:
    if state.get("error"):
        return state

    chosen = state["chosen"]
    candidates_by_cost = sorted(state.get("candidates", []), key=lambda c: c["estimated_cost"])
    attempt_order = [chosen] + [c for c in candidates_by_cost if c["litellm_model_name"] != chosen["litellm_model_name"]]

    messages = [{"role": "system", "content": "You are a helpful, concise assistant."}]
    for turn in state.get("history", [])[-6:]:
        messages.append(turn)
    messages.append({"role": "user", "content": state["message"]})

    last_error = None
    for i, candidate in enumerate(attempt_order):
        start = time.monotonic()
        try:
            resp = _client().chat.completions.create(
                model=candidate["litellm_model_name"],
                messages=messages,
                extra_body={"metadata": {
                    "trace_name": "router-call",
                    "tags": [
                        "app:router-lab", "flow:call",
                        f"model:{candidate['litellm_model_name']}",
                        f"tier:{candidate['tier']}",
                    ],
                }},
            )
            latency_ms = round((time.monotonic() - start) * 1000, 1)
            usage = resp.usage
            state["chosen"] = candidate
            state["reply"] = resp.choices[0].message.content or ""
            state["prompt_tokens"] = getattr(usage, "prompt_tokens", 0) or 0
            state["completion_tokens"] = getattr(usage, "completion_tokens", 0) or 0
            state["latency_ms"] = latency_ms
            state["fallback_used"] = i > 0
            if i > 0:
                state["reasoning"] += (
                    f" (Fallback: {chosen['display_name']} failed, retried successfully against "
                    f"{candidate['display_name']}.)"
                )
            return state
        except Exception as exc:
            last_error = exc
            continue

    state["error"] = f"All candidate models failed. Last error: {last_error.__class__.__name__ if last_error else 'unknown'}"
    state["reply"] = "Sorry, I couldn't reach any configured model just now. Please try again in a moment."
    state["fallback_used"] = True
    return state


def finalize_node(state: RouterState) -> RouterState:
    if state.get("error") and not state.get("chosen"):
        state["actual_cost"] = 0.0
        state["baseline_cost"] = 0.0
        state["saved"] = 0.0
        return state

    chosen = state["chosen"]
    prompt_tokens = state.get("prompt_tokens", 0)
    completion_tokens = state.get("completion_tokens", 0)

    actual_cost = round(
        (prompt_tokens / 1000.0) * chosen["cost_per_1k_input"]
        + (completion_tokens / 1000.0) * chosen["cost_per_1k_output"],
        6,
    )

    enabled = db.list_models(enabled_only=True)
    # "Baseline" = the model with the highest output price among enabled
    # models — a stand-in for "always use the priciest/frontier option",
    # priced using the SAME real token counts so the comparison is apples
    # to apples, not a guess.
    premium = max(enabled, key=lambda m: m["cost_per_1k_output"]) if enabled else chosen
    baseline_cost = round(
        (prompt_tokens / 1000.0) * premium["cost_per_1k_input"]
        + (completion_tokens / 1000.0) * premium["cost_per_1k_output"],
        6,
    )

    state["actual_cost"] = actual_cost
    state["baseline_cost"] = baseline_cost
    state["saved"] = round(baseline_cost - actual_cost, 6)
    return state


def build_graph():
    graph = StateGraph(RouterState)
    graph.add_node("classify", classify_node)
    graph.add_node("route", route_node)
    graph.add_node("call", call_node)
    graph.add_node("finalize", finalize_node)

    graph.set_entry_point("classify")
    graph.add_edge("classify", "route")
    graph.add_edge("route", "call")
    graph.add_edge("call", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()


ROUTER_GRAPH = build_graph()


def run_turn(session_id: str, message: str, history: List[Dict[str, str]], forced_model: Optional[str] = None) -> RouterState:
    initial: RouterState = {
        "session_id": session_id,
        "message": message,
        "history": history,
        "forced_model": forced_model,
        "classification": {},
        "candidates": [],
        "chosen": {},
        "reasoning": "",
        "fallback_used": False,
        "reply": "",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "actual_cost": 0.0,
        "baseline_cost": 0.0,
        "saved": 0.0,
        "latency_ms": 0.0,
        "error": None,
    }
    return ROUTER_GRAPH.invoke(initial)
