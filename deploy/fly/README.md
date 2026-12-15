# Fly stage app

`grounded-qa-stage-7c49`, region `iad`, one shared-cpu-1x machine with 256MB.

Deploy from the repository root:

```bash
fly deploy . --config deploy/fly/fly.toml --remote-only --ha=false
```

Do not run a bare `fly deploy`. It would build the root `Dockerfile`, which has no
Caddy, so the security headers, probe blocking and 2MB body limit would be lost.

- `Caddyfile` and `boot-fly.sh` were copied byte for byte from the running v3 image
  on 2026-12-15. Keep the headers in step with `deploy/qa.nedum.xyz.caddy`.
- `fly.toml` was written from the live machine config.
- `Dockerfile` was recreated, because the original was not kept.

Secrets live on the Fly app and survive deploys: `DEEPSEEK_API_KEY`,
`GEQ_LLM_MODEL` and `GEQ_LLM_BASE_URL`. Check them with `fly secrets list`.

The machine stops when idle. The first request after that takes several seconds, and
Fly may report a failing health check until uvicorn is up. That is expected.
