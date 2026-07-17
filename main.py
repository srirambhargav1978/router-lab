from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

import db
import router_agent


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    yield


app = FastAPI(title="Router Lab — Auto-Switching LLM Router", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "service": "router-lab"}


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------

class ChatTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    session_id: str
    message: str
    history: List[ChatTurn] = []
    forced_model: Optional[str] = None


@app.post("/api/chat")
def api_chat(req: ChatRequest):
    history = [{"role": t.role, "content": t.content} for t in req.history]
    result = router_agent.run_turn(
        session_id=req.session_id,
        message=req.message,
        history=history,
        forced_model=req.forced_model,
    )

    # Distinguish a hard failure before any model was even attempted (bad
    # config, unknown forced_model — nothing sensible to show) from every
    # candidate model failing at call time (call_node already prepared an
    # apologetic in-chat reply for that case — better UX to show that in
    # the conversation than to hard-fail the HTTP request).
    if result.get("error") and not result.get("reply"):
        raise HTTPException(status_code=502, detail=result["error"])

    chosen = result.get("chosen", {})
    db.log_decision({
        "session_id": req.session_id,
        "message_preview": req.message[:120],
        "classification": result.get("classification"),
        "candidates": result.get("candidates"),
        "chosen_model": chosen.get("litellm_model_name", "unknown"),
        "reasoning": result.get("reasoning"),
        "forced_override": bool(req.forced_model),
        "fallback_used": result.get("fallback_used", False),
        "prompt_tokens": result.get("prompt_tokens"),
        "completion_tokens": result.get("completion_tokens"),
        "actual_cost": result.get("actual_cost"),
        "baseline_cost": result.get("baseline_cost"),
        "saved": result.get("saved"),
        "latency_ms": result.get("latency_ms"),
    })

    return {
        "reply": result.get("reply", ""),
        "classification": result.get("classification"),
        "candidates": result.get("candidates"),
        "chosen_model": chosen.get("litellm_model_name"),
        "chosen_display_name": chosen.get("display_name"),
        "reasoning": result.get("reasoning"),
        "fallback_used": result.get("fallback_used", False),
        "forced_override": bool(req.forced_model),
        "prompt_tokens": result.get("prompt_tokens"),
        "completion_tokens": result.get("completion_tokens"),
        "actual_cost": result.get("actual_cost"),
        "baseline_cost": result.get("baseline_cost"),
        "saved": result.get("saved"),
        "latency_ms": result.get("latency_ms"),
    }


# ---------------------------------------------------------------------------
# Models registry
# ---------------------------------------------------------------------------

class ModelIn(BaseModel):
    display_name: str
    litellm_model_name: str
    provider: str
    tier: int
    cost_per_1k_input: float
    cost_per_1k_output: float
    trusted_for_sensitive: bool = False
    enabled: bool = True
    notes: str = ""


class ModelPatch(BaseModel):
    display_name: Optional[str] = None
    litellm_model_name: Optional[str] = None
    provider: Optional[str] = None
    tier: Optional[int] = None
    cost_per_1k_input: Optional[float] = None
    cost_per_1k_output: Optional[float] = None
    trusted_for_sensitive: Optional[bool] = None
    enabled: Optional[bool] = None
    notes: Optional[str] = None


@app.get("/api/models")
def api_list_models():
    return db.list_models()


@app.post("/api/models")
def api_create_model(model: ModelIn):
    new_id = db.create_model(model.model_dump())
    return db.get_model(new_id)


@app.patch("/api/models/{model_id}")
def api_update_model(model_id: int, patch: ModelPatch):
    data = {k: v for k, v in patch.model_dump().items() if v is not None}
    if not db.update_model(model_id, data):
        raise HTTPException(status_code=404, detail="Model not found")
    return db.get_model(model_id)


@app.delete("/api/models/{model_id}")
def api_delete_model(model_id: int):
    if not db.delete_model(model_id):
        raise HTTPException(status_code=404, detail="Model not found")
    return {"deleted": model_id}


# ---------------------------------------------------------------------------
# Savings + budget
# ---------------------------------------------------------------------------

@app.get("/api/savings")
def api_savings():
    return db.savings_summary()


class BudgetIn(BaseModel):
    daily_budget_usd: float


@app.get("/api/budget")
def api_get_budget():
    budget = db.get_daily_budget()
    spent = db.spend_today()
    return {"daily_budget_usd": budget, "spent_today_usd": round(spent, 6), "capped": spent >= budget}


@app.post("/api/budget")
def api_set_budget(body: BudgetIn):
    db.set_daily_budget(body.daily_budget_usd)
    return api_get_budget()


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return DASHBOARD_HTML


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Router Lab — Auto-Switching LLM Router</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:'Inter',sans-serif;background:#060B14;color:#E2EAF4;min-height:100vh}
  header{padding:20px 5%;border-bottom:1px solid #1A2E4A;display:flex;align-items:center;gap:10px}
  .mark{width:32px;height:32px;background:linear-gradient(135deg,#7C3AED,#4F8EF7);border-radius:7px;display:flex;align-items:center;justify-content:center;font-weight:800;color:#060B14;font-size:13px}
  header span{font-weight:700;font-size:15px}
  header small{color:#6B84A3;margin-left:8px}
  .tabs{display:flex;gap:4px;padding:16px 5% 0;max-width:1200px;margin:0 auto}
  .tab-btn{background:transparent;border:1px solid #1A2E4A;color:#6B84A3;padding:9px 20px;border-radius:8px 8px 0 0;cursor:pointer;font-size:13px;font-weight:600}
  .tab-btn.active{background:#0D1B35;color:#fff;border-bottom-color:#0D1B35}
  .panel{max-width:1200px;margin:0 auto;padding:24px 5% 60px;display:none}
  .panel.active{display:block}
  .note{color:#6B84A3;font-size:12px;margin-bottom:16px;line-height:1.6}
  .card{background:#0D1B35;border:1px solid #1A2E4A;border-radius:12px;padding:18px;margin-bottom:12px}
  .sec-title{font-size:12px;font-weight:700;color:#fff;margin:20px 0 10px;text-transform:uppercase;letter-spacing:.03em}
  .sec-title:first-child{margin-top:0}

  .chat-layout{display:grid;grid-template-columns:1.3fr 1fr;gap:20px;align-items:start}
  @media (max-width: 860px){.chat-layout{grid-template-columns:1fr}}
  .chat-box{background:#0D1B35;border:1px solid #1A2E4A;border-radius:12px;display:flex;flex-direction:column;height:560px}
  .chat-msgs{flex:1;overflow-y:auto;padding:18px;display:flex;flex-direction:column;gap:12px}
  .msg{max-width:80%;padding:10px 14px;border-radius:12px;font-size:13px;line-height:1.55}
  .msg.user{align-self:flex-end;background:#4F8EF7;color:#060B14;font-weight:500}
  .msg.assistant{align-self:flex-start;background:#122343;border:1px solid #1A2E4A}
  .msg.assistant .tag{display:block;font-size:10px;color:#6B84A3;margin-bottom:4px;text-transform:uppercase;letter-spacing:.03em}
  .chat-input-row{border-top:1px solid #1A2E4A;padding:12px;display:flex;gap:8px}
  .chat-input-row input[type=text]{flex:1;background:#122343;border:1px solid #1A2E4A;border-radius:8px;padding:10px 12px;color:#fff;font-size:13px;font-family:inherit}
  .chat-input-row input[type=text]:focus{outline:none;border-color:#7C3AED}
  select{background:#122343;border:1px solid #1A2E4A;border-radius:8px;padding:10px 10px;color:#fff;font-size:12px;font-family:inherit}
  .send-btn{background:#7C3AED;color:#fff;border:none;border-radius:8px;padding:0 18px;font-weight:700;cursor:pointer;font-size:13px}
  .send-btn:disabled{opacity:.5;cursor:default}
  .suggest-row{display:flex;flex-wrap:wrap;gap:6px;padding:0 12px 12px}
  .suggest-chip{background:#122343;border:1px solid #1A2E4A;color:#9fb0c8;padding:5px 12px;border-radius:20px;font-size:11px;cursor:pointer}
  .suggest-chip:hover{border-color:#4F8EF7;color:#fff}

  .model-tile{background:#0D1B35;border:1px solid #1A2E4A;border-radius:12px;padding:14px;margin-bottom:10px;transition:border-color .15s, box-shadow .15s}
  .model-tile.active{border-color:#7C3AED;box-shadow:0 0 0 1px #7C3AED, 0 0 24px rgba(124,58,237,.25)}
  .model-tile .row{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px}
  .model-tile .name{font-weight:700;color:#fff;font-size:13px}
  .model-tile .meta{color:#6B84A3;font-size:11px;line-height:1.6}
  .pill{display:inline-block;padding:2px 9px;border-radius:20px;font-size:10px;font-weight:700}
  .pill.chosen{background:#7C3AED;color:#fff}
  .pill.trusted{background:#4ADE80;color:#060B14}
  .pill.tier{background:#1A2E4A;color:#9fb0c8}

  .reasoning-box{background:#0D1B35;border:1px solid #1A2E4A;border-radius:12px;padding:16px;margin-top:14px;font-size:13px;line-height:1.6;color:#c9d6e8}
  .reasoning-box b{color:#fff}
  .candidate-table{width:100%;border-collapse:collapse;font-size:11px;margin-top:10px}
  .candidate-table th,.candidate-table td{text-align:left;padding:6px 8px;border-bottom:1px solid #1A2E4A;color:#9fb0c8}
  .candidate-table th{color:#6B84A3;text-transform:uppercase;font-size:9px}
  .candidate-table tr.won td{color:#fff;font-weight:600}

  .stat-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:8px}
  .stat-tile{background:#0D1B35;border:1px solid #1A2E4A;border-radius:12px;padding:16px}
  .stat-tile .val{font-size:24px;font-weight:800;color:#fff;line-height:1.2}
  .stat-tile .lbl{font-size:11px;color:#6B84A3;margin-top:4px;text-transform:uppercase;letter-spacing:.03em}
  .stat-tile .val.good{color:#4ADE80}

  .bars{display:flex;align-items:flex-end;gap:4px;height:90px;margin-top:6px}
  .bar{flex:1;background:linear-gradient(180deg,#7C3AED,#4F8EF7);border-radius:3px 3px 0 0;min-height:2px}
  .bar-labels{display:flex;justify-content:space-between;font-size:10px;color:#6B84A3;margin-top:4px}

  .dtable{width:100%;border-collapse:collapse;font-size:12px;margin-top:4px}
  .dtable th,.dtable td{text-align:left;padding:8px 10px;border-bottom:1px solid #1A2E4A;color:#9fb0c8}
  .dtable th{color:#6B84A3;font-weight:600;text-transform:uppercase;font-size:10px}
  .dtable input, .dtable select{width:100%;font-size:11px;padding:5px 6px}
  .dtable td.actions{white-space:nowrap}
  .small-btn{background:#1A2E4A;color:#c9d6e8;border:none;border-radius:6px;padding:5px 10px;font-size:11px;cursor:pointer;margin-right:4px}
  .small-btn:hover{background:#28436b}
  .small-btn.danger{background:rgba(239,68,68,.15);color:#EF4444}
  .small-btn.primary{background:#7C3AED;color:#fff}
  .add-model-form{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:8px;margin-top:14px}
  .add-model-form input,.add-model-form select{background:#122343;border:1px solid #1A2E4A;border-radius:8px;padding:8px 10px;color:#fff;font-size:12px;font-family:inherit}
  .add-model-form label{font-size:10px;color:#6B84A3;text-transform:uppercase;display:block;margin-bottom:4px}
  .budget-row{display:flex;align-items:center;gap:10px;margin-top:10px}
  .budget-row input{background:#122343;border:1px solid #1A2E4A;border-radius:8px;padding:8px 10px;color:#fff;font-size:12px;width:100px}
  .empty{color:#6B84A3;font-size:14px;padding:30px 0;text-align:center}
</style>
</head>
<body>

<header>
  <div class="mark">SB</div>
  <span>Router Lab</span>
  <small>Auto-switching LLM router — cheapest model that qualifies, every time, with full reasoning shown</small>
</header>

<div class="tabs">
  <button class="tab-btn active" data-tab="chat">Chat</button>
  <button class="tab-btn" data-tab="models">Models</button>
  <button class="tab-btn" data-tab="savings">Savings</button>
</div>

<div class="panel active" id="panel-chat">
  <p class="note">Every message is classified, routed to the cheapest model that meets the estimated capability bar, and actually sent through the shared LiteLLM proxy — nothing here is scripted. Sensitive-data messages are restricted to the model(s) marked "trusted for sensitive" on the Models tab; that's a policy choice, not a privacy guarantee — the request still leaves this server.</p>
  <div class="chat-layout">
    <div class="chat-box">
      <div class="chat-msgs" id="chat-msgs">
        <div class="msg assistant"><span class="tag">Router Lab</span>Ask me anything — try a quick fact, a coding question, and something that needs real reasoning, and watch which model gets picked each time.</div>
      </div>
      <div class="suggest-row">
        <div class="suggest-chip" data-msg="What's the capital of France?">Quick fact</div>
        <div class="suggest-chip" data-msg="Write a Python function that reverses a linked list, with comments.">Code request</div>
        <div class="suggest-chip" data-msg="Walk through the tradeoffs between eventual consistency and strong consistency in distributed databases, with examples.">Deep reasoning</div>
        <div class="suggest-chip" data-msg="My name is Alex, my account number is 88213-004, can you help me understand this refund policy?">Sensitive data</div>
      </div>
      <div class="chat-input-row">
        <select id="model-override">
          <option value="">Auto (let router decide)</option>
        </select>
        <input type="text" id="chat-input" placeholder="Type a message...">
        <button class="send-btn" id="chat-send">Send</button>
      </div>
    </div>
    <div>
      <div class="sec-title">Models considered</div>
      <div id="model-tiles"><div class="empty">Send a message to see routing in action.</div></div>
      <div id="reasoning-panel"></div>
    </div>
  </div>
</div>

<div class="panel" id="panel-models">
  <p class="note">The router only considers enabled models below. Add a new one — a new provider's model must already be registered in litellm-config.yaml with an API key, this form just tells the router its price and capability tier.</p>
  <div id="models-table"><div class="empty">Loading…</div></div>
  <div class="sec-title">Add a model</div>
  <div class="card">
    <div class="add-model-form">
      <div><label>Display name</label><input id="nm-display" placeholder="e.g. GPT-4o"></div>
      <div><label>LiteLLM model name</label><input id="nm-litellm" placeholder="must exist in litellm-config.yaml"></div>
      <div><label>Provider</label><input id="nm-provider" placeholder="openai / anthropic / groq / ..."></div>
      <div><label>Tier (1-5)</label><input id="nm-tier" type="number" min="1" max="5" value="3"></div>
      <div><label>$ / 1K input</label><input id="nm-cost-in" type="number" step="0.00001" value="0.001"></div>
      <div><label>$ / 1K output</label><input id="nm-cost-out" type="number" step="0.00001" value="0.002"></div>
      <div><label>Trusted for sensitive</label><select id="nm-trusted"><option value="false">No</option><option value="true">Yes</option></select></div>
    </div>
    <button class="small-btn primary" id="nm-submit" style="margin-top:12px">Add model</button>
  </div>
  <div class="sec-title">Daily budget cap</div>
  <div class="card">
    <p class="note" style="margin-bottom:0">Once today's spend crosses this, the router forces the cheapest available model regardless of capability tier.</p>
    <div class="budget-row">
      <span>$</span><input id="budget-input" type="number" step="0.5">
      <button class="small-btn primary" id="budget-save">Save</button>
      <span class="note" id="budget-status" style="margin:0"></span>
    </div>
  </div>
</div>

<div class="panel" id="panel-savings">
  <p class="note">Savings = what the most expensive enabled model would have cost for the same real token counts, minus what was actually spent. Manual overrides are excluded from savings totals since you chose the model, not the router.</p>
  <div id="savings-stats" class="stat-grid"><div class="empty">Loading…</div></div>
  <div class="sec-title">Daily savings</div>
  <div class="card" id="savings-chart"><div class="empty">Loading…</div></div>
  <div class="sec-title">Spend by model</div>
  <div id="savings-by-model"><div class="empty">Loading…</div></div>
</div>

<script>
const sessionId = 'router-' + Math.random().toString(36).slice(2) + Date.now().toString(36);
let chatHistory = [];
let modelsCache = [];

document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('panel-' + btn.dataset.tab).classList.add('active');
    if (btn.dataset.tab === 'models') loadModels();
    if (btn.dataset.tab === 'savings') loadSavings();
  });
});

function esc(s) {
  return String(s == null ? '' : s).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
}
function money(n) {
  if (n === null || n === undefined) return '—';
  return '$' + Number(n).toFixed(5);
}

async function loadModelOptions() {
  const res = await fetch('/api/models');
  modelsCache = await res.json();
  const sel = document.getElementById('model-override');
  sel.innerHTML = '<option value="">Auto (let router decide)</option>' +
    modelsCache.filter(m => m.enabled).map(m => '<option value="' + esc(m.litellm_model_name) + '">' + esc(m.display_name) + '</option>').join('');
  renderModelTiles(null, []);
}

function renderModelTiles(chosenModelName, candidates) {
  const el = document.getElementById('model-tiles');
  if (!modelsCache.length) {
    el.innerHTML = '<div class="empty">No models configured.</div>';
    return;
  }
  el.innerHTML = modelsCache.filter(m => m.enabled).map(m => {
    const cand = candidates.find(c => c.litellm_model_name === m.litellm_model_name);
    const isChosen = m.litellm_model_name === chosenModelName;
    return '<div class="model-tile' + (isChosen ? ' active' : '') + '">' +
      '<div class="row"><span class="name">' + esc(m.display_name) + '</span>' + (isChosen ? '<span class="pill chosen">CHOSEN</span>' : '') + '</div>' +
      '<div class="meta">' +
        '<span class="pill tier">Tier ' + m.tier + '</span> ' +
        (m.trusted_for_sensitive ? '<span class="pill trusted">Trusted</span> ' : '') +
        '<br>$' + m.cost_per_1k_input.toFixed(5) + ' in / $' + m.cost_per_1k_output.toFixed(5) + ' out per 1K tok' +
        (cand ? '<br>Estimated: ' + money(cand.estimated_cost) : '') +
      '</div></div>';
  }).join('');
}

function renderReasoning(data) {
  const el = document.getElementById('reasoning-panel');
  if (!data) { el.innerHTML = ''; return; }
  let html = '<div class="reasoning-box"><b>Why ' + esc(data.chosen_display_name || 'this model') + '?</b><br>' + esc(data.reasoning || '') + '</div>';
  if (data.candidates && data.candidates.length) {
    html += '<div class="reasoning-box"><b>Candidates considered</b>' +
      '<table class="candidate-table"><thead><tr><th>Model</th><th>Tier</th><th>Est. cost</th><th>Qualified</th></tr></thead><tbody>' +
      data.candidates.map(c => '<tr class="' + (c.litellm_model_name === data.chosen_model ? 'won' : '') + '"><td>' + esc(c.display_name) + '</td><td>' + c.tier + '</td><td>' + money(c.estimated_cost) + '</td><td>' + (c.qualifies ? 'Yes' : 'No') + '</td></tr>').join('') +
      '</tbody></table></div>';
  }
  if (data.actual_cost !== null && data.actual_cost !== undefined) {
    html += '<div class="reasoning-box"><b>Actual result</b><br>' +
      'Real cost: ' + money(data.actual_cost) + ' &middot; Baseline (priciest model): ' + money(data.baseline_cost) +
      ' &middot; Saved: <span style="color:' + (data.saved >= 0 ? '#4ADE80' : '#EF4444') + '">' + money(data.saved) + '</span>' +
      (data.fallback_used ? '<br><span style="color:#FBBF24">Fallback was used — the first-choice model failed.</span>' : '') +
      '</div>';
  }
  el.innerHTML = html;
}

function appendMsg(role, text, tag) {
  const wrap = document.getElementById('chat-msgs');
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  div.innerHTML = (tag ? '<span class="tag">' + esc(tag) + '</span>' : '') + esc(text);
  wrap.appendChild(div);
  wrap.scrollTop = wrap.scrollHeight;
}

async function sendMessage(text) {
  const input = document.getElementById('chat-input');
  const btn = document.getElementById('chat-send');
  const forced = document.getElementById('model-override').value;
  if (!text) return;
  appendMsg('user', text);
  chatHistory.push({role: 'user', content: text});
  input.value = '';
  btn.disabled = true;
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({session_id: sessionId, message: text, history: chatHistory.slice(0, -1), forced_model: forced || null})
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({detail: 'Request failed'}));
      appendMsg('assistant', err.detail || 'Something went wrong.', 'Error');
      return;
    }
    const data = await res.json();
    appendMsg('assistant', data.reply, data.chosen_display_name || 'Router');
    chatHistory.push({role: 'assistant', content: data.reply});
    renderModelTiles(data.chosen_model, data.candidates || []);
    renderReasoning(data);
  } catch (e) {
    appendMsg('assistant', 'Request failed — is the router reachable?', 'Error');
  } finally {
    btn.disabled = false;
  }
}

document.getElementById('chat-send').addEventListener('click', () => sendMessage(document.getElementById('chat-input').value.trim()));
document.getElementById('chat-input').addEventListener('keydown', e => { if (e.key === 'Enter') sendMessage(e.target.value.trim()); });
document.querySelectorAll('.suggest-chip').forEach(chip => {
  chip.addEventListener('click', () => sendMessage(chip.dataset.msg));
});

// ---------------------------------------------------------------------------
// Models tab
// ---------------------------------------------------------------------------

async function loadModels() {
  const res = await fetch('/api/models');
  const models = await res.json();
  modelsCache = models;
  const el = document.getElementById('models-table');
  if (!models.length) {
    el.innerHTML = '<div class="empty">No models yet.</div>';
    return;
  }
  el.innerHTML = '<table class="dtable"><thead><tr><th>Name</th><th>LiteLLM name</th><th>Provider</th><th>Tier</th><th>$/1K in</th><th>$/1K out</th><th>Trusted</th><th>Enabled</th><th>Actions</th></tr></thead><tbody>' +
    models.map(m => '<tr>' +
      '<td>' + esc(m.display_name) + '</td>' +
      '<td>' + esc(m.litellm_model_name) + '</td>' +
      '<td>' + esc(m.provider) + '</td>' +
      '<td>' + m.tier + '</td>' +
      '<td>' + m.cost_per_1k_input + '</td>' +
      '<td>' + m.cost_per_1k_output + '</td>' +
      '<td>' + (m.trusted_for_sensitive ? 'Yes' : 'No') + '</td>' +
      '<td>' + (m.enabled ? 'Yes' : 'No') + '</td>' +
      '<td class="actions">' +
        '<button class="small-btn" data-toggle="' + m.id + '" data-enabled="' + m.enabled + '">' + (m.enabled ? 'Disable' : 'Enable') + '</button>' +
        '<button class="small-btn danger" data-delete="' + m.id + '">Delete</button>' +
      '</td>' +
    '</tr>').join('') +
    '</tbody></table>';

  el.querySelectorAll('[data-toggle]').forEach(b => b.addEventListener('click', async () => {
    const id = b.dataset.toggle;
    const enabled = b.dataset.enabled === 'true';
    await fetch('/api/models/' + id, {method: 'PATCH', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({enabled: !enabled})});
    loadModels();
    loadModelOptions();
  }));
  el.querySelectorAll('[data-delete]').forEach(b => b.addEventListener('click', async () => {
    if (!confirm('Delete this model?')) return;
    await fetch('/api/models/' + b.dataset.delete, {method: 'DELETE'});
    loadModels();
    loadModelOptions();
  }));

  const budgetRes = await fetch('/api/budget');
  const budget = await budgetRes.json();
  document.getElementById('budget-input').value = budget.daily_budget_usd;
  document.getElementById('budget-status').textContent = 'Spent today: ' + money(budget.spent_today_usd) + (budget.capped ? ' (cap reached)' : '');
}

document.getElementById('nm-submit').addEventListener('click', async () => {
  const body = {
    display_name: document.getElementById('nm-display').value.trim(),
    litellm_model_name: document.getElementById('nm-litellm').value.trim(),
    provider: document.getElementById('nm-provider').value.trim(),
    tier: parseInt(document.getElementById('nm-tier').value, 10),
    cost_per_1k_input: parseFloat(document.getElementById('nm-cost-in').value),
    cost_per_1k_output: parseFloat(document.getElementById('nm-cost-out').value),
    trusted_for_sensitive: document.getElementById('nm-trusted').value === 'true',
    enabled: true,
    notes: '',
  };
  if (!body.display_name || !body.litellm_model_name || !body.provider) {
    alert('Display name, LiteLLM model name, and provider are required.');
    return;
  }
  const res = await fetch('/api/models', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  if (!res.ok) { alert('Could not add model.'); return; }
  document.getElementById('nm-display').value = '';
  document.getElementById('nm-litellm').value = '';
  document.getElementById('nm-provider').value = '';
  loadModels();
  loadModelOptions();
});

document.getElementById('budget-save').addEventListener('click', async () => {
  const val = parseFloat(document.getElementById('budget-input').value);
  if (isNaN(val) || val <= 0) { alert('Enter a positive number.'); return; }
  await fetch('/api/budget', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({daily_budget_usd: val})});
  loadModels();
});

// ---------------------------------------------------------------------------
// Savings tab
// ---------------------------------------------------------------------------

function statTile(val, lbl, good) {
  return '<div class="stat-tile"><div class="val' + (good ? ' good' : '') + '">' + esc(val) + '</div><div class="lbl">' + esc(lbl) + '</div></div>';
}

async function loadSavings() {
  const res = await fetch('/api/savings');
  const d = await res.json();
  document.getElementById('savings-stats').innerHTML =
    statTile(d.total_requests, 'Routed requests') +
    statTile(money(d.total_actual_cost), 'Actual spend') +
    statTile(money(d.total_baseline_cost), 'Baseline spend') +
    statTile(money(d.total_saved), 'Total saved', true);

  const chartEl = document.getElementById('savings-chart');
  if (!d.daily || !d.daily.length) {
    chartEl.innerHTML = '<div class="empty">No routed requests yet.</div>';
  } else {
    const vals = d.daily.map(x => x.saved);
    const max = Math.max(...vals, 0.0001);
    let bars = '<div class="bars">';
    d.daily.forEach(x => {
      const h = Math.max(2, Math.round((x.saved / max) * 88));
      bars += '<div class="bar" style="height:' + h + 'px" title="' + esc(x.day) + ': ' + money(x.saved) + ' saved"></div>';
    });
    bars += '</div><div class="bar-labels"><span>' + esc(d.daily[0].day) + '</span><span>' + esc(d.daily[d.daily.length - 1].day) + '</span></div>';
    chartEl.innerHTML = bars;
  }

  const byModelEl = document.getElementById('savings-by-model');
  if (!d.by_model || !d.by_model.length) {
    byModelEl.innerHTML = '<div class="empty">No data yet.</div>';
  } else {
    byModelEl.innerHTML = '<table class="dtable"><thead><tr><th>Model</th><th>Requests</th><th>Cost</th></tr></thead><tbody>' +
      d.by_model.map(m => '<tr><td>' + esc(m.model) + '</td><td>' + m.requests + '</td><td>' + money(m.cost) + '</td></tr>').join('') +
      '</tbody></table>';
  }
}

loadModelOptions();
</script>

</body>
</html>"""
