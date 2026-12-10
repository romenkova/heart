FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir "fastapi>=0.167.0" "uvicorn>=0.56.0"

COPY game/ game/
COPY results/game.json results/game.json

EXPOSE 8000
CMD ["uvicorn", "game.server:app", "--host", "0.0.0.0", "--port", "8000"]
