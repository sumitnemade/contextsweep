# contextsweep proxy — zero runtime dependencies, so python:slim suffices.
# Build:  docker build -t contextsweep-proxy .
# Run:    docker run -p 8787:8787 -v cs-data:/data \
#           -e CS_UPSTREAM=https://api.openai.com/v1 \
#           -e CS_UPSTREAM_API_KEY=sk-... \
#           -e CS_PROXY_TOKEN=$(openssl rand -hex 24) \
#           contextsweep-proxy
FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md ./
COPY contextsweep ./contextsweep
RUN pip install --no-cache-dir --prefix=/install .

FROM python:3.12-slim
LABEL org.opencontainers.image.title="contextsweep-proxy" \
      org.opencontainers.image.description="Automatic LLM context-window manager: curation proxy + searchable archive" \
      org.opencontainers.image.licenses="MIT"
# non-root user; archive and logs live on the /data volume
RUN useradd --system --uid 10001 --home /data csuser
COPY --from=build /install /usr/local
USER csuser
WORKDIR /data
VOLUME /data
# Inside a container the loopback default makes no sense: agents reach the
# proxy over the docker network. CS_ALLOW_UNSAFE_BIND=1 acknowledges that the
# *container* network is the boundary — publish the port deliberately and
# prefer setting CS_PROXY_TOKEN (see docker-compose.yml for the full setup).
ENV CS_HOST=0.0.0.0 \
    CS_PORT=8787 \
    CS_DB=/data/contextsweep.db \
    CS_LOG=/data/proxy.jsonl \
    CS_ALLOW_UNSAFE_BIND=1
EXPOSE 8787
HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
  CMD ["python", "-c", "import os,urllib.request,sys; port=os.environ.get('CS_PORT','8787'); sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz', timeout=2).status == 200 else 1)"]
CMD ["contextsweep-proxy"]
