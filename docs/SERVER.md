# lmq serve: an OpenAI-compatible server

`lmq serve` loads the model once and answers HTTP requests in the OpenAI chat-completions format, so terminal agents such as opencode and pi can use LM-QWENT as their model. The agent keeps its own interface, tools and permission prompts; the engine only produces tokens.

```sh
./build/lmq serve                 # model folder, context, port and sampling come from the lmq-modelfile
./build/lmq serve /path/to/UD-IQ1_S --port 8080     # or pass them explicitly
```

The first run asks for the settings and saves them (see [CHAT.md](CHAT.md#the-lmq-modelfile)); `--modelfile FILE` selects another file.

Defaults match the chat: 131,072-token window, 8-bit KV cache, thinking on with low effort, temperature 0.7, top-k 20, top-p 0.95, replies up to 32,768 tokens. The server binds to 127.0.0.1. Binding to any other address requires `--api-key KEY`; clients then send `Authorization: Bearer KEY`.

## Options

| Option | Meaning |
|---|---|
| `--host IP`, `--port N` | bind address (default 127.0.0.1) and port (default 8080) |
| `--api-key KEY` | require this bearer token |
| `--context N`, `--kv-bits 8\|16`, `--ram-gb N`, `--ram-fraction F`, `--os-cache on\|off`, `--expert-cache-mb N`, `--experts N`, `--cache-route on\|off\|SKIP,MARGIN`, `--prefill-block 1024\|2048` | engine settings, as for `lmq chat` |
| `--effort xhigh\|high\|low`, `--no-think` | reasoning defaults; a request can override them |
| `--temp T`, `--top-k K`, `--top-p P`, `--max-tokens N`, `--seed S` | sampling defaults; a request can override temperature, top_p, top_k, max_tokens and seed |
| `--no-snap`, `--no-checkpoint`, `--snap-dir DIR` | turn off the system-prompt snapshot or the rolling checkpoint, or move them (default `~/.cache/lmq`) |

## Endpoints

- `GET /health` returns the model, the window and how many tokens the live session holds.
- `GET /v1/models` lists the one model.
- `POST /v1/messages` and `POST /v1/messages/count_tokens`: the Anthropic Messages API (system, text, thinking, tool_use and tool_result blocks, streaming events), used by Claude Code.
- `POST /v1/responses`: the OpenAI Responses API (instructions, input items, function calls and their outputs, streaming events), used by Codex. Only function tools are passed to the model.
- `POST /v1/chat/completions` accepts `messages`, `tools`, `tool_choice` (`none` hides the tools), `stream` and `stream_options.include_usage`, `max_tokens` or `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stop`, `reasoning_effort` (`none` turns thinking off, `minimal` and `low` map to low, `medium` and `high` to high, `xhigh` to xhigh) and `chat_template_kwargs.enable_thinking`.

Replies carry the reasoning in `reasoning_content` (also in streaming deltas), tool calls in `tool_calls`, `finish_reason` `stop`, `length` or `tool_calls`, and `usage` with `prompt_tokens_details.cached_tokens` set to the number of prompt tokens the server did not have to read again. A prompt longer than the window returns HTTP 400 with code `context_length_exceeded`, which agents use to start their own compaction. During a long prompt read, a streaming response sends `: prefill N/M` comment lines so clients do not time out.

Not supported: images in messages (replaced by a short note), several choices (`n`), log probabilities, penalties, chunked request bodies (send `Content-Length`).

## What the terminal shows

At a terminal `lmq serve` draws a load screen while the model opens (stage, bar, elapsed) and, for every prompt longer than one block of 1,024 tokens, a screen with the sender (from the User-Agent), the tokens to read, how many were restored from the cache, a bar, tok/s, ETA and elapsed time; it disappears when the read ends and the usual one-line summary follows. `lmq chat` shows the same load and prompt screens (outside the full-screen interface). When stderr is not a terminal, or with `NO_PANEL=1`, the output is plain lines; `NO_COLOR` turns off colour.

## Warm-up: prepare the coding tools once

    lmq warm-up [pi|opencode|claude|codex]... [--model DIR] [--port N]

A coding tool's first request carries a system prompt and tool list of 6,000 to 19,000 tokens, which takes 1 to 4 minutes to read (about 110 tokens per second). `lmq warm-up` does that read once, ahead of time, for every supported tool found on `PATH`. For each tool it starts the server in warm mode, runs the tool non-interactively (`pi -p`, `opencode run`, `claude -p`, `codex exec`), lets it send its first request, saves the snapshot of its system prompt and tool list, and stops both. Replies are cut to one token; thinking and effort are left alone because they are part of the prompt.

At a terminal it draws a live screen: which tools were found, an overall bar, and for the tool being read whether the snapshot is new or an update, the token count, a prefill bar, speed, ETA and elapsed time. Piped output gets plain lines. A second `lmq warm-up` while one runs attaches to it and shows the same screen (Ctrl-C only closes the view). Logs: `~/.cache/lmq/warm-<tool>.log` for the tool, `serve.log` for the server, `warm-progress.json` for the live numbers.

Measured on the M2 Pro 16 GB (cold, one model): pi 12,351 tokens in 2:10, opencode 19,150 in 3:39, Claude Code 9,600 in 3:37, Codex 5,571 in 1:05; about 11 minutes for all four. Afterwards the first request of each tool restores the snapshot in 0.1 to 0.4 s and reads only the tokens that follow it.

`~/.cache/lmq/tools.txt` is the record: one line per tool and model folder (name, version, prompt hash, tokens, time). It is also the warm-up status: `lmq serve` and `lmq chat` print a short notice when a model folder has no entry, and carry on without it. When a tool's prompt changes (an upgrade, a new tool list), the next request saves a new snapshot, named for the tool from the User-Agent header, and the tool's old snapshot file is removed. Snapshots every 4096 tokens (see above) mean most of a changed prompt is still restored from the cache. `lmq warm-up` skips a tool whose version and snapshot are unchanged (`--force` reads it anyway), so running it after an upgrade refreshes only the tools that changed. `lmq launch` says so up front when no warm-up is on record, when the tool's version differs from the warmed-up one, or when its snapshot is gone, and goes on regardless.

A snapshot only hits when every token before the first user message is identical. Tools that put the working directory or the date in the prompt hit exactly in the same folder; elsewhere the 4096-token snapshots still restore the shared part.

## Why follow-up turns are fast

One session stays loaded between requests. When a request's prompt starts with exactly the tokens the session has processed, only the new tokens are read. When it does not (the agent re-sends the history without the reasoning, or a small side request such as a title replaced the session), the server falls back, in order, to:

0. a prompt whose only difference is how the last reply tokenizes: the model's own tokens for its reply are not always the ones the tokenizer picks for the same text (long replies nearly always have a few). When the text matches, the server keeps the tokens it holds and does not read the reply again;
1. the rolling checkpoint: a snapshot of the session taken just before the last prompt token of the newest long prompt (512 tokens or more), about 23 KB per token at 8-bit KV, written in 1 to 2 seconds for 18,000 tokens;
2. the snapshot grid: while reading a prompt the server saves the session every 4096 tokens (`*.lmqgrid` in the snapshot folder, named by a hash of the tokens before it; the oldest files go when the folder holds more than 3 GB, `LMQ_GRID_CAP_MB` changes the limit, nothing is written when less than 4 GB of disk is free). A prompt that starts with the same tokens, for example a resumed chat after a server restart, restores the longest such snapshot and reads only what follows it (at most 4095 tokens plus the new ones). `--no-checkpoint` turns this off;
2b. the prompt-tail snapshot (`*.lmqtail`, newest 3 kept): the session as it stood at the end of the last prompt, named by a hash of the tokens and their count. After a restart, or when a chat is resumed later, the newest one whose tokens are a prefix of the new prompt is restored, so only what was added since is read (Claude Code's 18,969-token prompt, restart, one more message: 18,476 tokens restored in 0.35 s, 22 read in 5.4 s);
3. the system-prompt snapshot: the state after the system message and tool definitions, shared with the chat and stored by content hash, so a new agent session in the same project starts in seconds;
4. reading the whole prompt.

Measured on the M2 Pro 16 GB with opencode 2.4.6 (its prompt is about 18,500 tokens of instructions and tool definitions): the first request in a fresh project took 403 s to read the prompt (46 tokens/s); the same project in a new opencode session restored the snapshot and answered in 3.3 s; later turns of one session read only the new tokens (4 to 8 s including a 1.5 s checkpoint). The first request of any new agent configuration pays the full prompt read once.

## Tool calls stream while the model writes them

The model writes a tool call as text, and a long call (a whole file in a `write` call) takes minutes at 10 to 14 tokens per second. The server passes the call on as it is written: the tool name first, then the arguments in pieces (OpenAI `tool_calls` deltas, Anthropic `input_json_delta`, Responses `function_call_arguments.delta`), so the client can show the file growing instead of waiting for the end. String parameters stream character by character; numbers, booleans, arrays and objects are sent whole when their closing tag arrives. A client that disconnects stops the generation within a few tokens.

## Using it with opencode

Add a provider to `opencode.json` (project or user level):

```json
{
  "model": "lmq/qwen4",
  "provider": {
    "lmq": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "LM-QWENT",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "none" },
      "models": {
        "qwen4": { "name": "Qwen4-35B-A3B", "tool_call": true, "reasoning": true, "limit": { "context": 131072, "output": 8192 } }
      }
    }
  }
}
```

Checked: `opencode run "Read notes.txt and tell me what it says."` called the read tool and answered from its result.

## Using it with pi

Put a provider in pi's `models.json`:

```json
{
  "providers": {
    "lmq": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "none",
      "compat": { "supportsDeveloperRole": false, "supportsReasoningEffort": true, "thinkingFormat": "qwen" },
      "models": [ { "id": "Qwen4-35B-A3B", "reasoning": true, "input": ["text"], "contextWindow": 131072, "maxTokens": 8192 } ]
    }
  }
}
```

Then `pi --provider lmq --model Qwen4-35B-A3B`. Checked: `pi -p "Read notes.txt and tell me what it says."` called the read tool and answered. Pi's own prompt is small (1,469 tokens with extensions, skills and MCP off, read in 23 s; about 7,400 tokens in a default install with extensions, about 2.5 minutes the first time). Every extra tool, skill or context file adds to the first-request cost.

## One command for every agent: lmq launch

```sh
lmq launch pi        --model /path/to/UD-IQ1_S      # first time; the folder is remembered
lmq launch opencode
lmq launch claude
lmq launch codex -- exec "explain this repo"        # arguments after -- go to the agent
lmq launch --list                                   # what is installed, whether a server runs
```

`lmq launch CLIENT` starts `lmq serve` on port 8080 (or reuses a server already there), points the agent at it, runs the agent in the foreground and stops the server it started when the agent exits. `--port N` changes the port; `--serve-arg ARG` passes an option to `lmq serve`.

| Agent | How it is wired | Your own config |
|---|---|---|
| pi | adds an `lmq` provider to `~/.pi/agent/models.json` (backup `models.json.bak-lmq` the first time) and runs `pi --provider lmq --model Qwen4-35B-A3B` | edited (provider added) |
| opencode | writes `~/.config/lmq/opencode.json` and sets `OPENCODE_CONFIG` | not touched |
| claude | sets `ANTHROPIC_BASE_URL`, a dummy `ANTHROPIC_AUTH_TOKEN`, the model names, a one-hour `API_TIMEOUT_MS` and turns off non-essential traffic, for that run only | not touched |
| codex | passes `-c model_providers.lmq=...`, `model_provider`, `model` and `model_context_window` for that run only | not touched |

Claude Code and Codex send large prompts (Claude Code about 20,000 tokens or more), so the first request in a new setup takes minutes; the saved system-prompt state makes later sessions fast.

## Limits to know

- One request at a time. A second client waits in the listen queue.
- One live session and one checkpoint. Two agents with different prompts used in turn (or an agent that sends sub-agent requests) make each other reload from a snapshot.
- Agents with very large prompts feel slow on the first request; the engine reads about 45 to 85 tokens per second.
- The model is a 1-bit checkpoint of a 35B mixture-of-experts model. Tool use works, but expect more mistakes than from a hosted frontier model.

## Smoke tests

With a server on port 8089, `python3 scripts/serve_smoke_tools.py` runs a tool-call round trip and `python3 scripts/serve_smoke_reuse.py` checks prefix reuse across turns with a long system prompt.
