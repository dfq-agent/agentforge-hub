FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY backend ./backend
COPY workflows ./workflows
COPY benchmarks ./benchmarks

ENV PYTHONPATH=/app/backend
EXPOSE 8000

CMD ["uvicorn", "agentforge.main:app", "--host", "0.0.0.0", "--port", "8000"]
