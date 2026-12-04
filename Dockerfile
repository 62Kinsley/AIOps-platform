# The dashboard as one image: the React front end, built, served by the FastAPI app.
# It serves a read-only demo (AIOPS_DEMO=1) over the database at $AIOPS_DATABASE_URL:
#
#   docker build -t aiops-dashboard .
#   docker run --rm -p 8080:8000 -e AIOPS_DATABASE_URL=postgresql://... aiops-dashboard
#
# The image holds no benchmark data: the pages read only the database.

# 1. the front end
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# 2. the app
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.11.1 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# the dependencies first, so a code change doesn't reinstall them
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --extra dashboard --no-install-project
COPY src/ src/
RUN uv sync --locked --no-dev --extra dashboard
# where `aiops-dashboard serve` looks for the front end
COPY --from=web /web/dist web/dist
RUN useradd --create-home app
USER app
ENV PATH="/app/.venv/bin:$PATH" AIOPS_DEMO=1
EXPOSE 8000
# hosts like Render say the port in $PORT
CMD ["sh", "-c", "exec aiops-dashboard serve --host 0.0.0.0 --port ${PORT:-8000}"]
