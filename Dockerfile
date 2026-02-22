# AIER API — this directory is the repo root. No secrets in image.
# Pass OPENROUTER_API_KEY and DATABASE_URL at runtime (env_file: .env).

FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
