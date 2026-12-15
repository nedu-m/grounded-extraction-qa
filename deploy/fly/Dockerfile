# The root Dockerfile plus Caddy in front, which supplies the security headers,
# the probe blocking and the request size limit. Build context: repository root.
FROM caddy:2.11.9 AS caddy

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY data ./data
COPY sql ./sql
COPY tools ./tools

COPY --from=caddy /usr/bin/caddy /usr/local/bin/caddy
COPY deploy/fly/Caddyfile deploy/fly/boot-fly.sh ./

# Runtime credentials are Fly secrets, never baked in.
ENV GEQ_CORPUS=data/golden

RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8080

CMD ["/bin/bash", "/app/boot-fly.sh"]
