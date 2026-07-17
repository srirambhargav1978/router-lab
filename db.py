"""
SQLite persistence for Router Lab: the model registry (what's available to
route to, and at what price), the routing-decision log (what the router
actually chose and why, for every message), and the budget cap config.

Pricing is a plain editable field on each model row, not pulled from a
third-party pricing library — this app deliberately avoids taking on the
full `litellm` Python package (heavy dependency, and every other app here
already talks to the LiteLLM *proxy* over HTTP, not the library) just for
its bundled cost table. The tradeoff: prices here can drift from what a
provider actually charges over time. Each seeded price is commented with
the rate it was based on; edit it on the Models tab whenever a provider
changes pricing.
"""

import datetime
import json
import sqlite3
from typing import Any, Dict, List, Optional

DB_PATH = "router.db"


def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = _connect()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS models (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            display_name TEXT NOT NULL,
            litellm_model_name TEXT NOT NULL UNIQUE,
            provider TEXT NOT NULL,
            tier INTEGER NOT NULL,
            cost_per_1k_input REAL NOT NULL,
            cost_per_1k_output REAL NOT NULL,
            trusted_for_sensitive INTEGER NOT NULL DEFAULT 0,
            enabled INTEGER NOT NULL DEFAULT 1,
            notes TEXT,
            created_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS routing_decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            message_preview TEXT,
            classification TEXT,
            candidates TEXT,
            chosen_model TEXT NOT NULL,
            reasoning TEXT,
            forced_override INTEGER NOT NULL DEFAULT 0,
            fallback_used INTEGER NOT NULL DEFAULT 0,
            prompt_tokens INTEGER,
            completion_tokens INTEGER,
            actual_cost REAL,
            baseline_cost REAL,
            saved REAL,
            latency_ms REAL,
            created_at TEXT NOT NULL
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_decisions_time ON routing_decisions (created_at)")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS config (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()
    _seed_defaults()


def _seed_defaults():
    conn = _connect()
    count = conn.execute("SELECT COUNT(*) AS c FROM models").fetchone()["c"]
    if count == 0:
        now = datetime.datetime.utcnow().isoformat()
        defaults = [
            # display_name, litellm_model_name, provider, tier, cost_in, cost_out, trusted_for_sensitive, notes
            ("GPT-4o mini", "gpt-4o-mini", "openai", 3, 0.00015, 0.0006, 0,
             "Cloud. Priced at $0.15 / $0.60 per 1M tokens (in/out) — verify against OpenAI's current pricing page."),
            ("Claude Sonnet", "claude-sonnet", "anthropic", 5, 0.003, 0.015, 0,
             "Cloud, highest capability tier here. Priced at $3 / $15 per 1M tokens — verify against Anthropic's current pricing page."),
            ("Llama 3.3 70B (hosted via Groq)", "llama-groq", "groq", 4, 0.00059, 0.00079, 1,
             "Open-weight model, hosted by Groq's free tier — not literally running on this box. "
             "Marked trusted-for-sensitive as a policy choice (open-weight, cheapest, no frontier-vendor "
             "data terms to evaluate) — NOT a privacy guarantee, the request still leaves this server."),
        ]
        for d in defaults:
            conn.execute(
                "INSERT INTO models (display_name, litellm_model_name, provider, tier, cost_per_1k_input, "
                "cost_per_1k_output, trusted_for_sensitive, enabled, notes, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)",
                (*d, now),
            )
        conn.commit()
    if conn.execute("SELECT COUNT(*) AS c FROM config WHERE key = 'daily_budget_usd'").fetchone()["c"] == 0:
        conn.execute("INSERT INTO config (key, value) VALUES ('daily_budget_usd', '5.0')")
        conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Models registry
# ---------------------------------------------------------------------------

def list_models(enabled_only: bool = False) -> List[Dict[str, Any]]:
    conn = _connect()
    q = "SELECT * FROM models"
    if enabled_only:
        q += " WHERE enabled = 1"
    q += " ORDER BY id"
    rows = conn.execute(q).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_model(model_id: int) -> Optional[Dict[str, Any]]:
    conn = _connect()
    row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def create_model(data: Dict[str, Any]) -> int:
    conn = _connect()
    cur = conn.execute(
        "INSERT INTO models (display_name, litellm_model_name, provider, tier, cost_per_1k_input, "
        "cost_per_1k_output, trusted_for_sensitive, enabled, notes, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            data["display_name"], data["litellm_model_name"], data["provider"], int(data["tier"]),
            float(data["cost_per_1k_input"]), float(data["cost_per_1k_output"]),
            int(bool(data.get("trusted_for_sensitive", False))), int(bool(data.get("enabled", True))),
            data.get("notes", ""), datetime.datetime.utcnow().isoformat(),
        ),
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def update_model(model_id: int, data: Dict[str, Any]) -> bool:
    existing = get_model(model_id)
    if not existing:
        return False
    fields = ["display_name", "litellm_model_name", "provider", "tier", "cost_per_1k_input",
              "cost_per_1k_output", "trusted_for_sensitive", "enabled", "notes"]
    updates = {f: data[f] for f in fields if f in data}
    if not updates:
        return True
    set_clause = ", ".join(f"{f} = ?" for f in updates)
    values = list(updates.values()) + [model_id]
    conn = _connect()
    conn.execute(f"UPDATE models SET {set_clause} WHERE id = ?", values)
    conn.commit()
    conn.close()
    return True


def delete_model(model_id: int) -> bool:
    conn = _connect()
    cur = conn.execute("DELETE FROM models WHERE id = ?", (model_id,))
    conn.commit()
    deleted = cur.rowcount > 0
    conn.close()
    return deleted


# ---------------------------------------------------------------------------
# Routing decisions log
# ---------------------------------------------------------------------------

def log_decision(d: Dict[str, Any]) -> int:
    conn = _connect()
    cur = conn.execute(
        "INSERT INTO routing_decisions (session_id, message_preview, classification, candidates, "
        "chosen_model, reasoning, forced_override, fallback_used, prompt_tokens, completion_tokens, "
        "actual_cost, baseline_cost, saved, latency_ms, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            d.get("session_id"), d.get("message_preview"),
            json.dumps(d.get("classification")), json.dumps(d.get("candidates")),
            d["chosen_model"], d.get("reasoning"),
            int(bool(d.get("forced_override", False))), int(bool(d.get("fallback_used", False))),
            d.get("prompt_tokens"), d.get("completion_tokens"),
            d.get("actual_cost"), d.get("baseline_cost"), d.get("saved"),
            d.get("latency_ms"), datetime.datetime.utcnow().isoformat(),
        ),
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def recent_decisions(limit: int = 20) -> List[Dict[str, Any]]:
    conn = _connect()
    rows = conn.execute(
        "SELECT * FROM routing_decisions ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    out = []
    for r in rows:
        row = dict(r)
        row["classification"] = json.loads(row["classification"]) if row["classification"] else None
        row["candidates"] = json.loads(row["candidates"]) if row["candidates"] else None
        out.append(row)
    return out


def savings_summary() -> Dict[str, Any]:
    conn = _connect()
    totals = conn.execute(
        "SELECT COUNT(*) AS n, SUM(actual_cost) AS actual, SUM(baseline_cost) AS baseline, SUM(saved) AS saved "
        "FROM routing_decisions WHERE forced_override = 0"
    ).fetchone()
    by_model = conn.execute(
        "SELECT chosen_model, COUNT(*) AS requests, SUM(actual_cost) AS cost "
        "FROM routing_decisions GROUP BY chosen_model"
    ).fetchall()
    daily = conn.execute(
        "SELECT substr(created_at, 1, 10) AS day, SUM(saved) AS saved, SUM(actual_cost) AS cost "
        "FROM routing_decisions WHERE forced_override = 0 GROUP BY day ORDER BY day"
    ).fetchall()
    conn.close()
    return {
        "total_requests": totals["n"] or 0,
        "total_actual_cost": round(totals["actual"] or 0.0, 6),
        "total_baseline_cost": round(totals["baseline"] or 0.0, 6),
        "total_saved": round(totals["saved"] or 0.0, 6),
        "by_model": [{"model": r["chosen_model"], "requests": r["requests"], "cost": round(r["cost"] or 0.0, 6)} for r in by_model],
        "daily": [{"day": r["day"], "saved": round(r["saved"] or 0.0, 6), "cost": round(r["cost"] or 0.0, 6)} for r in daily],
    }


def spend_today() -> float:
    conn = _connect()
    today = datetime.datetime.utcnow().date().isoformat()
    row = conn.execute(
        "SELECT SUM(actual_cost) AS spent FROM routing_decisions WHERE substr(created_at, 1, 10) = ?",
        (today,),
    ).fetchone()
    conn.close()
    return row["spent"] or 0.0


# ---------------------------------------------------------------------------
# Config (budget cap)
# ---------------------------------------------------------------------------

def get_daily_budget() -> float:
    conn = _connect()
    row = conn.execute("SELECT value FROM config WHERE key = 'daily_budget_usd'").fetchone()
    conn.close()
    return float(row["value"]) if row else 5.0


def set_daily_budget(amount: float) -> None:
    conn = _connect()
    conn.execute(
        "INSERT INTO config (key, value) VALUES ('daily_budget_usd', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (str(amount),),
    )
    conn.commit()
    conn.close()
