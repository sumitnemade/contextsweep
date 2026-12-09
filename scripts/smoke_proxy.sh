#!/bin/bash
# Smoke: proxy with zai backend against the REAL GLM API (no mocks).
set -e
mkdir -p /home/z/my-project/live-pass
cd /home/z/my-project/download/contextsweep
export CS_UPSTREAM_BACKEND=zai \
       CS_DB=/home/z/my-project/live-pass/smoke.db \
       CS_SESSION=smoke \
       CS_LOG=/home/z/my-project/live-pass/smoke.jsonl \
       CS_PORT=8891 CS_RECALL_HINT=1
rm -f "$CS_DB" "$CS_LOG"
python3 -m contextsweep.proxy & PID=$!
sleep 2

echo "=== health ==="
curl -s http://127.0.0.1:8891/health | jq -c '{service, version, backend, db}'

echo "=== non-stream (real GLM) ==="
curl -s http://127.0.0.1:8891/v1/chat/completions \
  -H 'Content-Type: application/json' -H 'X-CS-Session: smoke' \
  -d '{"model":"gpt-any","messages":[{"role":"system","content":"You are terse."},{"role":"user","content":"Reply with exactly: SMOKE-OK-123"}]}' \
  | jq -c '{model, content: .choices[0].message.content, usage}'

echo "=== stream (real GLM) ==="
curl -sN http://127.0.0.1:8891/v1/chat/completions \
  -H 'Content-Type: application/json' -H 'X-CS-Session: smoke' \
  -d '{"model":"gpt-any","stream":true,"messages":[{"role":"user","content":"Count from 1 to 3, one number per line, nothing else."}]}' \
  | head -14
sleep 1
kill $PID 2>/dev/null || true

echo "=== archive rows (session=smoke) ==="
python3 - <<'EOF'
import sqlite3
c = sqlite3.connect('/home/z/my-project/live-pass/smoke.db')
for r in c.execute("select aid, role, tokens, substr(content,1,55) from items where session='smoke' order by rowid"):
    print(r)
EOF

echo "=== proxy log ==="
grep '"dir": "req"' /home/z/my-project/live-pass/smoke.jsonl | tail -2
