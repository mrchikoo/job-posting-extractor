# Works as-is on Hugging Face Spaces (Docker SDK, port 7860) and Render (honours $PORT).
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=7860 JOBEX_TRUST_PROXY=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
COPY demo ./demo
RUN pip install ".[llm]" && python -m spacy download de_core_news_sm
# Hugging Face runs containers as uid 1000
RUN useradd -m -u 1000 user
USER user
EXPOSE 7860
# ANTHROPIC_API_KEY (optional) enables the LLM fallback; without it ambiguous fields stay null.
CMD ["sh", "-c", "uvicorn jobex.api:app --host 0.0.0.0 --port ${PORT}"]
