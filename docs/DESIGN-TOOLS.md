# Tool calls and skills without bloating the context (design, 2026-12-09)

Constraint that shapes everything: the KV cache and the delta-net state are strictly sequential. Changing anything early in the prompt (the tool list sits in the system block) invalidates every later position, so a change there means a full re-prefill (minutes at 60 tok/s). Context is append-only; nothing can be removed from the middle without re-reading what follows.

## Rules
1. **Stable prefix.** The system prompt, core tool schemas and skill index are fixed for a session and snapshotted to disk (restore in about a second). Never reorder or edit them mid-session.
2. **Index in the prefix, bodies on demand.** Each tool and skill costs one line (name and a one-sentence description, about 15 tokens) in the prefix. Full tool schemas and skill bodies are fetched with a `describe_tool(name)` / `read_skill(name)` call, and arrive as an ordinary tool result at the end of the context. Later calls may use schemas that appeared earlier in the conversation.
3. **Compact schemas.** Minified JSON, short descriptions, no repeated defaults; target at least 2x fewer tokens than the stock rendering. The template's `<tools>` format stays, so the model sees what it was trained on.
4. **Bounded results.** Every tool result is capped (default 1,500 tokens): head and tail kept, the middle replaced by a marker. Larger outputs are stored on disk under a handle; `read_result(handle, offset, length)` pages them in. Search and file tools return snippets with locations, not whole files.
5. **Constrained tool-call decoding.** While generating inside `<tool_call>`, restrict sampling to valid JSON for the named tool's parameters. This removes malformed-call retries (each costs a full reply of tokens) and lets the call end early.
6. **Parallel calls.** Several independent calls in one reply, executed together, results appended in one block (one prefill pass instead of several).
7. **Compaction at a budget.** At about 70% of the window, summarise old turns and large results into a short note, restore the prefix snapshot and prefill the note plus the recent turns. Cost is one prefill of the shortened context, paid once.
8. **Cheap incremental prefill.** The per-turn cost is only the new tokens (the interactive session keeps its state); disk snapshots cover restarts and long documents.

## Not worth doing
- Per-turn tool retrieval that changes the tool list (breaks the prefix cache).
- Reusing KV for a skill body at a different offset (attention and delta-net state depend on everything before it).

## Order of work
1. Interactive session that keeps state across turns (done, being tested), prefix snapshot on disk.
2. Result caps and handles, compact schemas, `describe_tool` / `read_skill`.
3. Constrained decoding for tool calls, parallel calls.
4. Compaction.
