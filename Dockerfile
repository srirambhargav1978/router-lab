# Router Lab — auto-switching LLM router demo.
# Classifies each message, picks the cheapest configured model that meets
# the estimated capability bar, calls it through the shared LiteLLM proxy,
# and logs the real cost vs. a baseline so savings are measurable, not
# asserted. No model weights live in this container — even the "local"
# Llama option is hosted externally (Groq's free tier); this is a thin
# FastAPI + LangGraph orchestration layer with its own small SQLite file
# for the model registry and decision log.

FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
