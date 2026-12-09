#!/usr/bin/env node
/**
 * contextsweep "zai" backend — bridges the Python proxy to the real GLM API
 * through z-ai-web-dev-sdk (the only sanctioned way to reach the API here; the
 * SDK keeps its own credentials, we never touch them).
 *
 * Contract (stdin → stdout), one request per process:
 *   stdin : {"payload": <OpenAI chat-completions body>}
 *   stdout: SSE lines, always ("data: {...}\n" ..., "data: [DONE]\n")
 *           - payload.stream=true  → upstream SSE lines forwarded live
 *           - payload.stream=false → deltas merged into ONE completion object
 *                                    emitted as a single SSE event
 *   errors are emitted as a data: {"error": ...} event, exit code 1.
 *
 * The SDK's stream mode yields raw SSE byte arrays, so this helper buffers to
 * complete lines before forwarding. Unknown OpenAI params codex/opencode send
 * (reasoning_effort, store, ...) are dropped by a whitelist — GLM 400s on them.
 */
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

// ---------------------------------------------------------------- SDK loader
async function loadSdk() {
  try {
    return (await import('z-ai-web-dev-sdk')).default;
  } catch { /* fall through to explicit locations */ }
  const candidates = [
    process.env.ZAI_SDK_DIR,
    '/home/z/.bun/install/global/node_modules/z-ai-web-dev-sdk', // bun global install
  ].filter(Boolean);
  for (const dir of candidates) {
    try {
      const pkg = JSON.parse(fs.readFileSync(path.join(dir, 'package.json'), 'utf8'));
      const main = pkg.main || 'dist/index.js';
      return (await import(pathToFileURL(path.join(dir, main)).href)).default;
    } catch { /* try next */ }
  }
  throw new Error(
    'z-ai-web-dev-sdk not found — install it (bun add -g z-ai-web-dev-sdk / npm i -g ' +
    'z-ai-web-dev-sdk) or set ZAI_SDK_DIR to its package directory');
}

const WHITELIST = ['model', 'messages', 'tools', 'tool_choice', 'temperature',
  'top_p', 'max_tokens', 'stream', 'thinking', 'stop', 'presence_penalty',
  'frequency_penalty', 'user'];

function sanitize(p) {
  const out = {};
  for (const k of WHITELIST) if (p[k] !== undefined) out[k] = p[k];
  const alt = p.max_completion_tokens ?? p.max_output_tokens;
  if (alt !== undefined && out.max_tokens === undefined) out.max_tokens = alt;
  if (out.thinking === undefined) out.thinking = { type: 'disabled' };
  return out;
}

function emit(obj) { process.stdout.write(`data: ${JSON.stringify(obj)}\n\n`); }

function fail(message, upstream) {
  emit({ error: { message: String(message).slice(0, 500),
                  type: 'zai_backend_error', upstream: upstream ?? null } });
  process.stdout.write('data: [DONE]\n\n');
  process.exit(1);
}

// ------------------------------------------------- merge delta stream (JSON)
// GLM's OpenAI-compatible stream sends choices[0].delta; fold content and
// tool_calls (by index) back into one chat.completion object.
function mergeChunks(chunks) {
  let content = '', model = null, finish = null, usage = null, id = null;
  const calls = [];
  for (const obj of chunks) {
    if (obj.error) return { error: obj.error };
    id = obj.id ?? id; model = obj.model ?? model; usage = obj.usage ?? usage;
    const ch = obj.choices?.[0];
    if (!ch) continue;
    if (ch.finish_reason) finish = ch.finish_reason;
    const d = ch.delta ?? ch.message;
    if (!d) continue;
    if (d.content) content += d.content;
    for (const tc of d.tool_calls ?? []) {
      const i = tc.index ?? 0;
      if (!calls[i]) calls[i] = { id: tc.id, type: 'function',
                                  function: { name: '', arguments: '' } };
      if (tc.id) calls[i].id = tc.id;
      if (tc.function?.name) calls[i].function.name = tc.function.name;
      if (tc.function?.arguments) calls[i].function.arguments += tc.function.arguments;
    }
  }
  const message = { role: 'assistant', content: content || null };
  if (calls.length) message.tool_calls = calls.filter(Boolean);
  return {
    id: id ?? 'cs-zai', object: 'chat.completion', model: model ?? 'glm',
    choices: [{ index: 0, message, finish_reason: finish ?? 'stop' }], usage,
  };
}

// --------------------------------------------------------------------- main
let req = {};
try {
  req = (JSON.parse(fs.readFileSync(0, 'utf8')).payload) ?? {};
} catch (e) {
  fail('bad stdin JSON: ' + e.message);
}

let ZAI;
try { ZAI = await loadSdk(); } catch (e) { fail(e.message); }

try {
  const zai = await ZAI.create();
  const payload = sanitize(req);
  const wantStream = !!payload.stream;
  payload.stream = true; // always take the iterator; merge if !wantStream

  // rate-limit hardening: 429/5xx before any output is emitted gets
  // exponential backoff (3s/8s/20s/40s) — after output started we must not
  // retry. Agentic clients (claude code) burst parallel requests, so the
  // quota window needs real patience, not two quick nudges.
  const RETRYABLE = /429|too many|rate.?limit|502|503|504/i;
  const BACKOFF_MS = [3000, 8000, 20000, 40000];
  let iter = null, emitted = false;
  for (let attempt = 0; attempt <= BACKOFF_MS.length; attempt++) {
    try {
      iter = await zai.chat.completions.create(payload);
      break;
    } catch (e) {
      if (attempt < BACKOFF_MS.length && !emitted &&
          RETRYABLE.test(String(e?.message ?? e))) {
        await new Promise(r => setTimeout(r, BACKOFF_MS[attempt]));
        continue;
      }
      throw e;
    }
  }
  if (!iter || typeof iter[Symbol.asyncIterator] !== 'function') {
    emit(iter); // SDK ignored stream and returned a plain completion
    process.stdout.write('data: [DONE]\n\n');
    process.exit(0);
  }

  const enc = new TextDecoder();
  let buf = '';
  const collected = [];
  for await (const chunk of iter) {
    emitted = true;
    buf += typeof chunk === 'string' ? chunk : enc.decode(chunk, { stream: true });
    let idx;
    while ((idx = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, idx).replace(/\r$/, '');
      buf = buf.slice(idx + 1);
      if (!line.trim()) continue;
      if (wantStream) process.stdout.write(line + '\n');
      else collected.push(line);
    }
  }
  if (wantStream) { process.exit(0); }
  const chunks = [];
  for (const line of collected) {
    if (!line.startsWith('data:')) continue;
    const body = line.slice(5).trim();
    if (!body || body === '[DONE]') continue;
    try { chunks.push(JSON.parse(body)); } catch { /* skip broken line */ }
  }
  emit(mergeChunks(chunks));
  process.stdout.write('data: [DONE]\n\n');
  process.exit(0);
} catch (e) {
  fail(e?.message ?? e);
}
