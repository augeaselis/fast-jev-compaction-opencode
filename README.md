# fast-jev-compaction-opencode

[![CI](https://github.com/overbit/fast-jev-compaction-opencode/actions/workflows/ci.yml/badge.svg)](https://github.com/overbit/fast-jev-compaction-opencode/actions/workflows/ci.yml)
[![OpenCode](https://img.shields.io/badge/OpenCode-v2-111827)](https://opencode.ai/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**JEV-guided context compaction for OpenCode V2.**

Instead of asking a generative model to rewrite old conversation history into a summary,
this plugin asks a decision model which completed tool calls and outputs are still useful.

**Keep what matters. Drop what can be re-read or re-run.**

This project ports the core approach from
[tamaratran/fast-jev-compaction](https://github.com/tamaratran/fast-jev-compaction)
to the OpenCode V2 plugin API, with hosted JEV and native local System One support
for LM Studio and Ollama. The legacy LM Studio chat adapter remains available.

> Status: experimental. The compaction strategy is intentionally conservative and falls
> back to OpenCode's native compaction when classification fails or the reduction is too
> small to justify an override.
>
> Supported today: hosted TypeSafe JEV, native local System One (LM Studio 0.4.26+,
> Ollama 0.35+, or another compatible server), and the legacy LM Studio
> `/chat/completions + top_logprobs` adapter.

## Why this exists

Coding agents accumulate a lot of context that is useful briefly and expensive later:
source reads, searches, test output, build logs, directory listings, diffs, and other tool
results.

Traditional compaction asks an LLM to rewrite that history into a shorter summary. That
can work well, but rewriting introduces a different failure mode: exact paths, commands,
constraints, errors, or other details may be shortened, merged, or omitted.

fast-jev-compaction takes a narrower approach:

- **classify instead of summarize** — JEV decides whether old tool history still matters;
- **preserve retained text** — retained user/assistant text and retained tool output are
  copied into the checkpoint rather than rewritten by another model;
- **protect recent work** — the newest messages are pinned by default;
- **fail open** — classifier errors or weak reductions fall back to native OpenCode
  compaction;
- **run hosted or local** — use TypeSafe JEV or local System One decision models via
  LM Studio, Ollama, or a compatible server.

The plugin is most useful for long, tool-heavy coding sessions. If a session contains few
completed tool calls, there may be little or nothing for JEV to remove.

## How it works

```text
OpenCode session
      │
      ▼
pair completed tool calls + results
      │
      ▼
protect first + recent messages
      │
      ▼
build compact JEV state
      │
      ▼
ask: keep call? keep full result?
      │
      ▼
 keep │ truncate result │ drop call + result
      │
      ▼
deterministic checkpoint
      │
      └── classifier failure / weak reduction ──► native OpenCode compaction
```

For every eligible completed tool call, JEV receives two yes/no (`noul`) questions:

```text
Tool call t1 (read) should stay in the history:
knowing this call was made, with its input, still matters
for what the assistant does next
```

```text
The full output of tool call t1 (read, 8421 chars)
should stay in the history verbatim:
the assistant still needs its contents and re-running
the tool would not do
```

With the default `keepThreshold: 0.5`:

| Decision | Result |
| --- | --- |
| full result probability >= threshold | keep call + full result |
| call probability >= threshold | keep call + truncate result |
| both below threshold | remove call + result |
| call is pinned | always keep |

The classifier sees the surrounding conversation and the tool call/input, but large tool
outputs are replaced in the JEV state with notes such as `ok, 8421 chars (omitted)`.
This keeps the decision prompt bounded while still giving the model the context needed to
judge whether the result is likely to matter later.

## Quick start

### 1. Install

```sh
opencode plugin add github:overbit/fast-jev-compaction-opencode
```

The package exposes:

- `./server` — the OpenCode V2 compaction plugin;
- `./tui` — a lightweight companion so the package appears in OpenCode's Plugins UI.

### 2. Choose a backend

#### Hosted JEV — simplest setup

TypeSafe JEV is the default backend:

```sh
export TYPESAFE_API_KEY=...
```

No plugin options are required.

#### Local System One — LM Studio (recommended)

LM Studio **0.4.26+** has a native `POST /v1/systemone` endpoint. Load a **decision
model** such as [Jev-Style 0.8B v3 GGUF](https://huggingface.co/chaoliangUNSW/Jev-Style-0.8B-Decision-v3-GGUF)
in LM Studio, start its server, and use the model identifier shown in LM Studio:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "plugins": [{
    "package": "github:overbit/fast-jev-compaction-opencode",
    "options": {
      "backend": "systemone",
      "localModel": "YOUR_LOADED_DECISION_MODEL_ID"
    }
  }]
}
```

Default endpoint: `http://127.0.0.1:1234/v1/systemone`. Unlike the legacy adapter,
System One accepts multiple JEV questions with **one shared state** per request. The
model ID must be configured explicitly; the plugin does not automatically download or
load model weights.

#### Local System One — Ollama

Ollama **0.35+** offers the same API. For a small starting model:

```sh
ollama pull tev1:0.8b
```

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "plugins": [{
    "package": "github:overbit/fast-jev-compaction-opencode",
    "options": {
      "backend": "systemone",
      "localBaseUrl": "http://127.0.0.1:11434/v1",
      "localModel": "tev1:0.8b",
      "maxStateTokens": 1200,
      "maxRequestTokens": 1800
    }
  }]
}
```

This calls `http://127.0.0.1:11434/v1/systemone`. The `tev1:0.8b` model is tuned
for short inputs (about 2,000 tokens of context), so this example deliberately uses
smaller state/request ceilings than the general System One defaults. Larger decision
models can use larger budgets. No TypeSafe API key is required for either local setup.
See [Local models](#local-models) for the legacy `backend: "local"` chat-completions
path and additional server options.

## Backend status

| Backend | Model / runtime | Status | API |
| --- | --- | --- | --- |
| `typesafe` | TypeSafe `jev-latest` | Supported (default) | Hosted `/v1/systemone` |
| `systemone` | LM Studio 0.4.26+ with a loaded decision model (e.g. Jev-Style 0.8B v3) | Supported | Local `/v1/systemone` |
| `systemone` | Ollama 0.35+ with `tev1:0.8b` or another compatible decision model | Supported | Local `/v1/systemone` |
| `local` | Legacy LM Studio-compatible Jev-Style Qwen3.5 2B v1 | Supported | `/v1/chat/completions + top_logprobs` |

Native System One servers score typed answers directly; they do not require chat-generation
`logprobs`. Both local backends use `localBaseUrl`, `localModel`, and optional
`localApiKey` for a proxy; the TypeSafe API key is never forwarded to local servers.

## Design goals

### Non-generative pruning

JEV makes retention decisions. It does not generate a replacement summary of the
conversation.

### Conservative by default

The first message and the newest `preserveRecentMessages` messages are pinned. The
default is `6`.

Calls without completed results are never candidates.

### Safe fallback

Nothing is dropped without a classifier answer. If a request fails, unanswered calls
default to keep. Partial answers are never thrown away either: when some batches
answered, the plugin applies them and only lets go of its own checkpoint if the
reduction still misses `minReductionRatio` (shipped with a `partial: true` flag
otherwise). If the overall reduction is below `minReductionRatio`, the plugin
leaves OpenCode's compaction result untouched so native compaction can run.

### Observable

The plugin writes its own diagnostics file with:

- resolved backend/model;
- number of adapted messages;
- completed, pinned, and candidate calls;
- classifier request/response status;
- reduction ratio;
- final override/fallback reason.

Default log:

```text
~/.local/share/opencode/log/fast-jev-compaction.log
```

Override it with `logFile`.

## Local models

### Native System One: LM Studio, Ollama, and compatible servers

Set `backend: "systemone"`, `localBaseUrl`, and the **required** `localModel`
decision-model identifier. `localBaseUrl` accepts a server origin
(`http://127.0.0.1:11434`), a `/v1` base URL, or a complete
`/v1/systemone` endpoint. It defaults to LM Studio's `http://127.0.0.1:1234/v1`.

The plugin sends one request containing the compact state and a batch of yes/no
(`noul`) questions; responses are probabilities between 0 and 1. Servers cap one
request at **64 questions** (the hosted gateway rejects more), and local endpoints
stay under a conservative **60 KiB UTF-8 JSON** request size. Both caps are client
defaults — `maxQuestions` and `maxRequestBytes` override them for servers with
different limits. Batches therefore hold
at most **32 tool calls** — `maxCallsPerBatch`, default `32` in System One mode — and
additional batches reuse the same state. The plugin defaults to `maxStateTokens: 8000`
and `maxRequestTokens: 12500` in System One mode, room for a full 32-call batch; both
can be overridden if your loaded model supports more context. `localConcurrency`
caps how many of those requests are in flight at once on this machine, so several
batches from one compaction cannot oversubscribe a shared decision pool.

A small decision model may have a shorter context window than the request limit.
For example, [Ollama's Tev1 0.8B model](https://ollama.com/library/tev1)
recommends short requests, so the quick start limits its state to 1,200 tokens.
If the server rejects a long state, lower `maxStateTokens` and
`maxRequestTokens`. An optional `localApiKey` sends
`Authorization: Bearer <token>` to an authenticated local endpoint or proxy.

Official server documentation:

- [LM Studio Jev-compatible System One endpoint](https://lmstudio.ai/docs/developer/jev-compat/systemone)
- [LM Studio 0.4.26 changelog](https://lmstudio.ai/changelog/lmstudio/lmstudio-v0.4.26)
- [Ollama decision models and System One](https://ollama.com/blog/ollama-now-supports-jev-style-decision-models)

### Legacy chat-completions path: LM Studio + 2B v1

The existing `backend: "local"` adapter remains supported for the older 2B v1
model. Unlike `backend: "systemone"`, it sends one classification prompt per
question to an OpenAI-compatible chat endpoint.

The request is effectively:

```json
{
  "model": "jev-style-qwen3.5-2b-decision-mlx",
  "messages": [
    {
      "role": "user",
      "content": "[State] ... [Question] ... [Options] A. yes B. no ... Answer:"
    }
  ],
  "temperature": 0,
  "max_tokens": 2,
  "logprobs": true,
  "top_logprobs": 10
}
```

The plugin renormalizes the log-probabilities of the answer letters into the JEV
probability.

For this older 2B model, a practical baseline is **8 GB system RAM** with a quantized
build and `localConcurrency: 1`. **16 GB RAM/unified memory or 8 GB+ VRAM** is a
comfortable target for larger contexts and concurrency 2.

Override the endpoint/model when needed:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "plugins": [
    {
      "package": "github:overbit/fast-jev-compaction-opencode",
      "options": {
        "backend": "local",
        "localBaseUrl": "http://127.0.0.1:1234/v1",
        "localModel": "jev-style-qwen3.5-2b-decision-mlx"
      }
    }
  ]
}
```

`localBaseUrl` must include the OpenAI-compatible path prefix (`/v1` for LM Studio).

A proxy that authenticates can use a separate local bearer token:

```jsonc
{
  "plugins": [
    {
      "package": "github:overbit/fast-jev-compaction-opencode",
      "options": {
        "backend": "local",
        "localBaseUrl": "http://127.0.0.1:8080/v1",
        "localModel": "jev-style-qwen3.5-2b-decision-mlx",
        "localApiKey": "{env:MODEL_PROXY_API_KEY}"
      }
    }
  ]
}
```

`localApiKey` is intentionally separate from the TypeSafe `apiKey`. The plugin never
logs the credential itself.

### Jev-Style 0.8B Decision v3 — supported via System One

The newer
[`chaoliangUNSW/Jev-Style-0.8B-Decision-v3-GGUF`](https://huggingface.co/chaoliangUNSW/Jev-Style-0.8B-Decision-v3-GGUF)
is a 0.8B Qwen3.5 decision model with a substantially smaller footprint:

| Quantization | Model file | Notes |
| --- | ---: | --- |
| Q4_K_M | 0.53 GB | smallest practical build |
| Q8_0 | 0.81 GB | higher precision, still compact |
| F16 | 1.52 GB | full-precision GGUF reference |

Published runtime limits:

- up to **25,600 input tokens per decision**;
- **32,768-token runtime context** to leave room for questions/options/readout.

A GPU is not required. Practical guidance for running the classifier alongside OpenCode:

| Setup | Practical starting point |
| --- | --- |
| CPU-only | 4-core 64-bit CPU, **4 GB free RAM**, Q4_K_M |
| General laptop / desktop | **8 GB RAM**, Q4_K_M or Q8_0 |
| Apple Silicon | M1+, **8 GB unified memory**; 16 GB recommended for a full dev workload |
| Discrete GPU | **2 GB VRAM minimum**, **4 GB+ recommended** |
| Long 20K-25.6K states | **16 GB system/unified RAM** or **4-8 GB+ VRAM** |

The weight file is only part of memory use. Runtime state, tokenizer, KV/cache, OpenCode,
and any locally hosted coding model all need additional memory.

#### Important compatibility note

v3 is not a normal chat classifier. Its decision scores come from dedicated verdict slots.

Ordinary chat/text generation does not expose v3's verdict scores. Recent LM Studio
(0.4.26+) and Ollama (0.35+) releases can instead expose the native
`/v1/systemone` endpoint when running a compatible decision model. Configure the
plugin with `backend: "systemone"` and the model identifier supplied by the server.

The model author's own scoring server also exposes a compatible endpoint:

```sh
# CPU / CUDA / Linux / Windows
pip install "jev-style[torch]"

# Apple silicon
pip install "jev-style[mlx]"

jev-style serve
```

That server exposes a System One-compatible endpoint, normally:

```text
http://127.0.0.1:8765/v1/systemone
```

**Use `backend: "systemone"` for v3.** The legacy `backend: "local"` path still
requires chat-completions `top_logprobs` and cannot score v3 correctly. Model support
depends on the decision model actually loaded by the configured server.

References:

- [Jev-Style 0.8B v3 GGUF](https://huggingface.co/chaoliangUNSW/Jev-Style-0.8B-Decision-v3-GGUF)
- [Jev-Style runtime](https://github.com/lawrence3699/jev-style)
- [original fast-jev-compaction](https://github.com/tamaratran/fast-jev-compaction)
- [LM Studio local reference implementation](https://github.com/lkntfnd/fast-jev-compaction-local)

## OpenCode V2 integration

The server entrypoint is a native OpenCode V2 plugin:

```ts
Plugin.define({
  id: "fast-jev-compaction-opencode",
  async setup(ctx) {
    await ctx.session.hook("compaction", async (event) => {
      // classify old tool calls/results with JEV
      // set event.result.summary when the reduction is useful
    })
  }
})
```

On a compaction request:

1. OpenCode supplies the transcript to the V2 compaction hook.
2. The plugin adapts the transcript to the fast-JEV message model.
3. Completed tool calls are paired with their results.
4. JEV classifies eligible calls/results — the history is fitted into one state,
   or sliced into consecutive buckets when it cannot fit one.
5. The plugin rebuilds the retained transcript.
6. When `fallbackModel` is set, the retained transcript from step 5 is **always
   chained** into the chunked summarizer, which produces the checkpoint summary
   regardless of transcript size or reduction ratio (see
   [Chunked fallback](#chunked-fallback)). JEV does the pruning; the summarizer
   only sees what is left. If classification fails before producing a result, the
   original transcript is chained instead.
7. Without `fallbackModel`, a reduction reaching `minReductionRatio` ships the
   deterministic checkpoint verbatim; otherwise OpenCode's normal compaction path
   remains available.

### Current OpenCode limitation

OpenCode V2 currently lets a compaction plugin provide a **summary string**, not an
arbitrary replacement message list.

That means this port cannot yet hand OpenCode the pruned structured messages directly.
Instead, it serializes the retained transcript deterministically into the compaction
checkpoint. Retained text is not model-rewritten, but the original message/tool structure
is flattened into that checkpoint string.

This is the biggest difference between the ideal upstream fast-JEV behavior and what the
current OpenCode V2 compaction hook can express.

## Configuration

| Option | Default | Description |
| --- | --- | --- |
| `backend` | `typesafe` | `typesafe`, `systemone` (native local API), or `local` (legacy chat) |
| `apiKey` | `TYPESAFE_API_KEY` | TypeSafe API key |
| `model` | `jev-latest` | TypeSafe JEV model |
| `baseUrl` | TypeSafe System One | Remote TypeSafe endpoint |
| `localBaseUrl` | `http://127.0.0.1:1234/v1` | Local server base; System One accepts origin, `/v1`, or full `/v1/systemone` URL |
| `localModel` | legacy: `jev-style-qwen3.5-2b-decision-mlx` | Required explicitly for `systemone`; decision model ID from your local server |
| `localApiKey` | none | Optional bearer token for a proxied local endpoint |
| `localConcurrency` | `2` | Requests in flight at once (`systemone` and legacy `local` backends) |
| `localContextTokens` | `64000` | Legacy chat-backend safety ceiling; must not exceed loaded context |
| `keepThreshold` | `0.5` | Minimum probability to retain a call/result |
| `preserveRecentMessages` | `6` | Newest adapted messages that are always pinned |
| `maxStateTokens` | `25000` (`8000` System One) | Estimated JEV state ceiling; lower when `serverContextTokens` is set |
| `maxRequestTokens` | `30000` (`12500` System One) | Estimated core state + question budget; lower when `serverContextTokens` is set |
| `maxCallsPerBatch` | unlimited (`32` System One) | Tool calls one request asks about; 32 calls = the 64-question server cap |
| `truncateHeadChars` | `300` | Characters retained when only a result is dropped |
| `serverContextTokens` | none | Decision server's binding prompt ceiling; derives `requestBudget` and caps `maxStateTokens`/`maxRequestTokens` |
| `maxRequestBytes` | `61440` (System One) | Serialized request-body cap; raise together with `maxStateTokens`/`maxRequestTokens` on servers that accept larger bodies |
| `maxQuestions` | `64` (System One) | Questions per request; the hosted gateway rejects more than 64 |
| `minReductionRatio` | `0.25` | Fall back to native compaction below this reduction |
| `logFile` | OpenCode data log path | Override diagnostics file |
| `fallbackModel` | none | Model for the plugin's chunked summarizer fallback (e.g. `small_summarizer`); `"self"` uses the session's own model, chunked at 60% of its configured `limit.context` |
| `fallbackBaseUrl` | `localBaseUrl` | Base URL the fallback summarizer model is served at |
| `fallbackApiKey` | `localApiKey` | Bearer token for the fallback summarizer endpoint |
| `fallbackContextTokens` | `131072` | Fallback summarizer's context window; chunks use 60% of it. With `fallbackModel: "self"` this is the ceiling / miss fallback when the session model's `limit.context` is unknown |
| `fallbackTimeoutMs` | `300000` | Per-request deadline for fallback summarizer calls |
| `fallbackReasoningEffort` | none | `reasoning_effort` sent on summarizer requests (e.g. `"none"` to skip thinking) |

## Sizing to the decision server

Pooled decision models have a **binding prompt ceiling** — the `max_model_len` of the
serving rung (`serverContextTokens`). A request over it gets HTTP 400, and the
whole compaction used to fall back with every answered batch discarded.

When it is set, the plugin derives its request budgets from it instead of the
configured ones:

- `REQUEST_MARGIN = 0.1`: a request runs under the ceiling by a tenth, which covers
  the chat-template overhead and the estimator's documented 2–18% slack.
- `requestBudget = floor(serverContextTokens * (1 - REQUEST_MARGIN))`.
- `maxRequestTokens = min(configured, requestBudget)`.
- The state shares one request with its batches' questions, so
  `maxStateTokens = min(configured, requestBudget - maxCallsPerBatch * TOKENS_PER_CALL)`
  with `TOKENS_PER_CALL = 130` — the safe upper bound of the two `noul` questions
  asked about one call (measured 125 across real OpenCode tools).
- Explicit values can only lower the derived caps, never raise them.

The System One backend serializes state into a JSON request body, so a small body
cap can bind before the token budget does: at the measured ~3 bytes per estimated
state token, the default 60 KiB cap stops one request at roughly 14K state tokens.
Deployments whose decision server accepts larger bodies should raise
`maxRequestBytes` together with `maxStateTokens`/`maxRequestTokens` (131072 bytes
pairs with a 40000-token `serverContextTokens`), or the token budget goes unused.

Example — a ceiling of 12288 with the System One defaults (`maxCallsPerBatch: 32`,
`maxStateTokens: 8000`, `maxRequestTokens: 12500`):

```text
requestBudget    11059    floor(12288 * 0.9)
maxRequestTokens 11059    min(12500, 11059)
questionReserve  4160     32 calls x 130 tokens each
maxStateTokens   6899     min(8000, 11059 - 4160)
```

Without it every cap behaves exactly as before.

When the whole history still cannot fit `maxStateTokens`, the plugin **slices it into
consecutive buckets** instead of degrading it wholesale or losing the compaction: it
cuts oldest→newest at full input quality, preferring a cut at a turn boundary so a
bucket always opens with a user prompt, and gives a single oversized message its own
bucket for the ladder to abridge. Every bucket is fitted, batched, and answered
independently; the first message and the newest `preserveRecentMessages` messages are
pinned against the **original** transcript, so they are never candidates in any bucket.

**Quality**: sliced buckets trade cross-bucket context for per-message fidelity — each
call's neighborhood arrives intact at full input detail instead of one whole-history
state degraded to one-line call notes. The `goal` (the last user prompts) is in every
bucket's state, so every bucket knows what the work is about.

## Chunked fallback

OpenCode core's compaction summarizer runs with a **131072-token window**. It is fed
the whole transcript on the fallback path, and when that does not fit it **silently
drops the oldest exchanges** to make the request fit — history is lost.

The summarizer model is a different kind of model from the classifier, and it lives
elsewhere. The chunked fallback runs one request per chunk against
`fallbackBaseUrl`, so it can run alongside a pooled decision model without
oversubscribing it.

The plugin can summarize instead: set `fallbackModel` (e.g. `summarizer`) and every
compaction **chains**.

Set `fallbackModel: "self"` to summarize with the session's own model instead of
a separate summarizer: the fallback resolves per compaction event to that
model and chunks at 60% of its configured `limit.context` (from the provider
model config in `opencode.json`, read via the host's model list), falling
back to `fallbackContextTokens` when the limit is unknown. No separate
summarizer model needs to be configured, and the fallback can use the same
large context window as the session itself.

With a named `fallbackModel`, behaviour is unchanged: that model is used
with `fallbackContextTokens` as its context window.

1. **Prune (fast-JEV)**: classify completed tool calls and rebuild the retained
   transcript. Partial answers are applied; unanswered calls stay.
2. **Chunk**: take the JEV-retained transcript (`result.messages`, not the raw
   original) and split it into consecutive message slices whose serialized form fits
   60% of the resolved fallback context (the session model's `limit.context` for
   `fallbackModel: "self"`, otherwise `fallbackContextTokens`) estimated tokens.
   A single message over the budget
   is head+tail truncated to fit, and the count is logged as `truncatedMessages`.
   A small retained transcript still goes to the summarizer as one chunk rather than
   falling back to OpenCode core. If classification itself failed before producing a
   result, the original transcript is chunked instead.
3. **Single chunk (one request)**: when the retained transcript fits one chunk, it
   goes straight to the final checkpoint prompt in one chat-completions call
   (`model: fallbackModel`, `temperature: 0`, `max_tokens: 3000`, optional
   `reasoning_effort: fallbackReasoningEffort`) — no map+reduce round trip. The
   prompt carries strict bullet/word limits because some gateways do not enforce
   `max_tokens` for reasoning models.
4. **Multi-chunk map**: through the same `localConcurrency` cap, one call per chunk
   (`max_tokens: 1200`) with the part prompt and the chunk's serialized text.
5. **Reduce**: one final call (`max_tokens: 3000`) through the same scheduler,
   combining the part summaries in order into the final checkpoint summary using the
   exact section template OpenCode core expects.
6. `event.result = { summary, metadata: { plugin, backend, fallback: "chunked-summary",
   chained, chunks, model, transcriptTokens, originalTranscriptTokens, ...JEV stats } }`.

Progress is logged as `chunked fallback planned` (with `mode`), then either
`chunked fallback summary complete` for a single chunk, or `chunked fallback part
complete` (per chunk, with duration) and `chunked fallback reduce complete`.

Any summarizer failure (transport, non-200, empty reply) — warn log; if the JEV
result meets `minReductionRatio`, its verbatim pruned checkpoint ships instead,
otherwise OpenCode's normal compaction path remains available. `minReductionRatio`
only governs this failure fallback when `fallbackModel` is configured.

Per-request deadlines: 300s (`fallbackTimeoutMs`) for summarizer requests,
`requestTimeoutMs` (default 180000) for classifier batches. A timed-out classifier
batch fails alone; with the partial-answer handling the rest of the compaction
survives.

## Troubleshooting

<details>
<summary><strong>/compact does not contact the local model</strong></summary>

A request is only necessary when there is at least one **completed tool call outside the
pinned recent-message window**.

With the default `preserveRecentMessages: 6`, a short session can run `/compact`
without contacting the configured local model server. This is expected.

For a deterministic smoke test:

```jsonc
{
  "plugins": [
    {
      "package": "github:overbit/fast-jev-compaction-opencode",
      "options": {
        "backend": "local",
        "preserveRecentMessages": 0,
        "minReductionRatio": 0
      }
    }
  ]
}
```

Complete at least one tool call, then run `/compact`.

The log should show at least one candidate and classifier request.

</details>

<details>
<summary><strong>Local classifier falls back</strong></summary>

Each compaction ends with a `compaction outcome` line.

| Reason | Meaning |
| --- | --- |
| `no-eligible-completed-tool-calls` | Nothing outside the pinned window |
| `server-error-envelope` | Endpoint returned an error envelope, sometimes with HTTP 2xx |
| `http-request-failed` | Server rejected the request |
| `request-timed-out` | Classifier batch hit its per-request deadline; the batch fails alone |
| `endpoint-unreachable` | Nothing is listening at the configured endpoint |
| `context-overflow` | Prompt exceeded the model's context |
| `model-has-no-logprobs` | Model returned no usable probability distribution |
| `invalid-classifier-response` | Missing `logprobs/top_logprobs` |
| `malformed-classifier-response` | Response was not a valid chat completion |
| `classifier-error` | Other classifier error; inspect the logged server diagnostic |

A proxy must preserve `logprobs` and `top_logprobs` and must not rewrite the request
into an incompatible tools/streaming form.

</details>

<details>
<summary><strong>Invalid V2 TUI plugin module</strong></summary>

This normally means OpenCode has cached an older V1 revision.

```sh
rm -rf "${XDG_CACHE_HOME:-$HOME/.cache}/opencode/packages/github:overbit/fast-jev-compaction-opencode"
opencode plugin add github:overbit/fast-jev-compaction-opencode
```

Restart OpenCode afterwards.

</details>

<details>
<summary><strong>NpmInstallFailedError</strong></summary>

Verify Git/GitHub access to the repository and clear stale package cache if needed.

The package intentionally avoids npm lifecycle fields that trigger OpenCode's git
dependency preparation path.

</details>

## Updating from the earlier V1 build

Earlier revisions used `@opencode-ai/plugin`. OpenCode 2 requires the V2
`@opencode/plugin` module shape.

If upgrading from an old cached revision:

```sh
rm -rf "${XDG_CACHE_HOME:-$HOME/.cache}/opencode/packages/github:overbit/fast-jev-compaction-opencode"
opencode plugin add github:overbit/fast-jev-compaction-opencode
```

Then restart OpenCode.

## Development

### GitHub Pages developer guide

The dependency-free site lives in [`site/`](site/). Preview it locally:

```sh
npm run site:check
npm run site:serve
```

Open `http://localhost:4173`. The illustrative retention review makes no model
requests; backend instructions and copy buttons run entirely in the browser.
Both backend instructions remain available when JavaScript is disabled.

To publish, set **Settings → Pages → Build and deployment → Source** to
**GitHub Actions**. The [`GitHub Pages` workflow](.github/workflows/pages.yml)
validates changes on pull requests and deploys only `site/` on matching pushes
to `main` or a manual run from `main`. No API key or custom deployment secret is
needed. After enabling Pages, run the workflow once or push a site change.

The default project URL is
`https://overbit.github.io/fast-jev-compaction-opencode/`.
All site assets use relative paths so the guide also works under a project URL
in a fork. The self-hosted Geist fonts include their SIL Open Font License in
`site/assets/OFL.txt`.

```sh
npm install
npm run typecheck
npm test
npm run compile
```

Tests use mocked HTTP responses and do not contact TypeSafe, LM Studio, or Ollama.

## Credits

This project is an OpenCode V2 port of
[tamaratran/fast-jev-compaction](https://github.com/tamaratran/fast-jev-compaction).

Local OpenAI-compatible classifier behavior was also informed by
[lkntfnd/fast-jev-compaction-local](https://github.com/lkntfnd/fast-jev-compaction-local).

Jev-Style local decision models and runtimes are maintained in
[lawrence3699/jev-style](https://github.com/lawrence3699/jev-style).

## License

MIT. See [NOTICE](NOTICE) for upstream attribution.
