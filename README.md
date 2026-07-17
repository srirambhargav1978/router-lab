# Router Lab

An auto-switching LLM router: every message gets classified, routed to the
cheapest configured model that can actually handle it, sent through the
shared LiteLLM proxy, and logged with a full explanation of why that model
won — plus the real dollar savings versus always using the priciest option.

Live demo: https://api-router.sbm78.au

## How routing actually works

Four steps per message, all real (nothing here is scripted):

1. **Classify** — a cheap model call reads the message and returns a
   structured judgment: required capability tier (1-5), and flags for
   `contains_code`, `needs_deep_reasoning`, `sensitive_data`, `creative`,
   plus a one-sentence plain-English note. Skipped entirely if you
   manually pick a model instead of using Auto.
2. **Route** — plain Python, no LLM call. Filters the enabled models down
   to ones meeting the required tier, applies two policy overrides —
   sensitive-data restriction and a daily budget cap — then picks the
   cheapest qualifying model by estimated cost (message length as a rough
   proxy for input tokens, since real token counts aren't known until
   after the call).
3. **Call** — sends the real request to the chosen model through the
   shared LiteLLM proxy. If that call fails, retries once against the
   next-cheapest candidate and marks the response as a fallback.
4. **Finalize** — computes the *real* cost from the actual token usage,
   compares it against a baseline (same token counts, priced at the most
   expensive currently-enabled model) to get real savings, and persists
   the whole decision — classification, every candidate considered, the
   reasoning text, and the cost comparison.

## The "local" Llama option, honestly labeled

The third model is Llama 3.3 70B, hosted by Groq's free tier — genuinely
open-weight, genuinely cheap, but **not** literally running on this box.
The VM this platform runs on doesn't have the spare RAM to run Ollama
alongside LiteLLM and three other apps. It's marked `trusted_for_sensitive`
in the model registry as a *policy* choice (open-weight vendor, cheapest
option, no frontier-lab data-retention terms to evaluate) — that is
explicitly not the same as a privacy guarantee. A request routed there
still leaves this server over the network, same as any cloud model. The UI
always calls it "hosted via Groq," never "local" or "private."

If you want an actually self-hosted model, the honest options are resizing
this VM (8GB+ RAM) to run Ollama directly, or standing up a small dedicated
box just for that — both are real recurring cost increases, which is why
this repo ships with the hosted option by default.

## Adding a model

The Models tab has a form: display name, the LiteLLM model name (must
already be registered in `litellm-config.yaml` with its own API key —
this form only tells the router the model's price and capability tier, it
doesn't provision new provider credentials), provider, tier 1-5, price per
1K input/output tokens, and whether it's trusted for sensitive-data
requests. No redeploy needed — it's a live SQLite row. To add a genuinely
new provider (not already wired into LiteLLM), you still need to add its
API key to `.env` and a `model_list` entry to `litellm-config.yaml` once;
after that, everything else is on-page config.

Prices are plain editable fields, not pulled from a pricing library —
deliberately avoids taking on the full `litellm` Python package just for
its bundled cost table, since every app here already talks to the LiteLLM
*proxy* over HTTP. Each seeded price is commented with the rate it was
based on; edit it whenever a provider changes pricing.

## Policies, beyond "cheapest wins"

- **Sensitive-data restriction** — if the classifier flags personal,
  financial, or medical content, routing is restricted to models marked
  `trusted_for_sensitive`, regardless of price or capability tier.
- **Daily budget cap** — editable on the Models tab. Once today's real
  spend crosses it, the router ignores the required capability tier
  entirely and forces the cheapest enabled model, and says so in the
  reasoning shown for that message.
- **Fallback on failure** — if the chosen model's API call fails, the
  router automatically retries against the next-cheapest candidate rather
  than failing the whole request. If every candidate fails, it returns a
  normal chat reply explaining that (not an HTTP error) — same pattern as
  this platform's other chat apps use for provider outages.
- **Manual override** — pick a specific model from the dropdown to bypass
  classification and routing entirely; useful for comparing the router's
  pick against a forced choice side by side. Forced turns are excluded
  from the savings totals, since they weren't the router's decision.

## Why savings are trustworthy, not asserted

"Saved" is computed per message as `baseline_cost - actual_cost`, where
both are priced using the *same real token counts* from the actual
response — baseline just re-prices those same tokens at the most expensive
currently-enabled model's rates. It can go negative (if the router's own
pick ends up being the expensive model, e.g. because it was the only one
that qualified), and that's shown as-is rather than floored at zero.

## Stack

- **FastAPI** — API + dashboard UI
- **LangGraph** — the classify → route → call → finalize flow, with the
  fallback retry handled inside the call step
- **SQLite** — model registry, routing-decision log, budget config
- **LiteLLM proxy** — every model call goes through the same shared
  gateway as every other app on this platform, so it inherits the
  guardrail and shows up in the observability console's traces/LLM
  Ops/FinOps tabs automatically (tagged `app:router-lab`)

## Running locally

```bash
pip install -r requirements.txt
export LITELLM_BASE_URL=http://localhost:4000
export LITELLM_MASTER_KEY=your-key
export ROUTER_CLASSIFIER_MODEL=gpt-4o-mini
uvicorn main:app --reload
```

See the
[infrastructure repo](https://github.com/YOUR_USERNAME/sbm78-infrastructure)
for the LiteLLM proxy config (including the `llama-groq` model entry and
required `GROQ_API_KEY`) this depends on.

## Testing

```bash
pip install pytest
pytest tests/ -v
```

Every model call is mocked — these tests cover the routing policy itself
(cheapest-qualifying selection, sensitive-data restriction, budget cap,
fallback, manual override) and the savings/config APIs, not any real
provider.

## API

- `GET /` — dashboard UI (Chat / Models / Savings tabs)
- `POST /api/chat` — `{session_id, message, history, forced_model?}` → reply + full routing explanation
- `GET /api/models` — list the model registry
- `POST /api/models` — add a model
- `PATCH /api/models/{id}` — edit or enable/disable a model
- `DELETE /api/models/{id}` — remove a model
- `GET /api/savings` — totals, daily savings series, spend by model
- `GET /api/budget` / `POST /api/budget` — read/set the daily budget cap
- `GET /health` — health check
