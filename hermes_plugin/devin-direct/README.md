# Devin Subscription (Direct) — `devin-direct`

Hermes Agent model-provider plugin (`devin-direct`, display name **Devin Subscription (Direct)**) that runs Devin's official CLI (`devin acp --process-model in-process`) with Hermes-owned tools, persistent per-conversation sessions, incremental turn replay, and streaming text/reasoning.

## Architecture

### 1. Hermes-Owned Tools via Loopback HTTP MCP (Parked-Turn Bridge)
- When Hermes passes `tools`, each session starts a private loopback HTTP MCP server (`127.0.0.1:0` on a random per-session `/mcp/<token>` path) and registers it in the session's isolated `mcp_config.json` (connecting in parallel with ACP boot before `session/new` completes, eliminating Turn-1 MCP init races).
- Tool schemas are delivered through three complementary layers so the model never falls back to `tool_describe` for directly-listed tools or suffers `mcp_list_tools` truncation:
  1. **Inline parameter catalog in `<hermes_tools_runtime>` (Turn 1 prompt)**: lists every direct Hermes tool's exact parameter signature (`name(req*:type, opt:type)`) synchronously right above the user request, visually separated from Hermes' deferred-only bridge (`tool_search` / `tool_describe` / `tool_call`).
  2. **Compact MCP `initialize.result.instructions`**: carries every tool's concise summary and compact structural JSON `inputSchema` (~4× smaller than raw tool prose), with the `notifications/initialized` HTTP `202` response flushed before unblocking Turn 1.
  3. **Compact MCP `tools/list` manifest**: stays under Devin's tool-output truncation budget (~7.5 KB) so even if Devin calls `mcp_list_tools`, late-alphabet tools (`read_file`, `terminal`, `tool_describe`) are never cut off.
- **Opt-in telemetry (`HERMES_DEVIN_DIRECT_STATS=<file>`)**: when set, appends one `0600`-permission JSON line per `create()` containing only numeric sizes and tool-name lists (`tool_count`, `tool_names`, `tools_json_bytes`, `system_prompt_chars`, `mcp_instructions_bytes`, `initial_prompt_bytes`, `called_tools`) — never system prompt text, messages, arguments, or tool results.
- Tool names longer than 50 characters receive a deterministic hash-suffixed alias (`<head>_<sha256[:8]>`) and are mapped back from `mcp__hermes__<alias>` to their original Hermes tool name.
- When Devin calls a Hermes MCP tool (`tools/call`), the HTTP handler parks on a `threading.Event` and immediately returns an OpenAI `tool_calls` completion (`finish_reason="tool_calls"`) to Hermes.
- Hermes runs approvals, execution, and persistence, then calls `chat.completions.create()` again with the `role: "tool"` result.
- `devin-direct` matches the parked session, delivers the tool result to the parked HTTP handler, and resumes streaming the exact same Devin `session/prompt` turn.

### 2. Disabling Devin's Built-In Tools & Local Config/Skills/Rules
Four layers prevent Devin from running its own tools or loading user/project instructions:
1. **Isolated per-session temp directories**: `HOME`, `XDG_CONFIG_HOME`, `XDG_DATA_HOME`, and an empty `cwd` all live in a private temporary directory removed on close. Only `credentials.toml` is symlinked read-only into `XDG_DATA_HOME/devin/` so Devin reuses the user's existing login without ever writing to `~/.config/devin` or `~/.local/share/devin` and without reading `~/.claude.json`, `~/.agents/skills`, project `AGENTS.md`, or `.windsurf/rules`.
2. **Private `--config` file**: disables all built-in Devin tools (`disabled_tools`) and `mcp_list_tools`, sets `subagents_enabled: false`, `auto_update: false`, `skip_workspace_trust: true`, `process_model: "in-process"`, allows `mcp__hermes__*` (when tools are present), and denies `Exec(*)`, `Read(**)`, `Write(**)`, `Edit(**)`, `WebFetch(*)`, `WebSearch(*)`. When Hermes sends no tools, `mcp_call_tool` is disabled as well.
3. **Empty ACP `clientCapabilities`**: `initialize` advertises `{}` (no `fs` or `terminal` host callbacks).
4. **ACP `session/request_permission` gate**: only `hermes` MCP requests are allowed; every other permission or host-method request is denied/cancelled.

### 3. Conversation Identification & Incremental Replay
- Each `create()` splits leading `system`/`developer` messages (`system_prompt`) from canonicalized conversation history (`[(role, content, ...)]`) and hashes the tool manifest (`tools_signature`).
- A live idle persistent session in the client's pool is reused when:
  - `model`, `system_prompt`, `tools_signature`, and `hermes_session_id` match (both explicit `str` IDs and `None` persist within their own `DevinDirectClient`, matching only sessions with the same `hermes_session_id`);
  - `session.synced_history` is a strict prefix of the incoming `history`;
  - If parked, the new tail consists of `role: "tool"` messages covering all parked `tool_call_id`s (resuming the parked turn);
  - If idle (not parked), the new tail consists purely of new `role: "user"` message(s) (sent alone via `session/prompt`, without resending `system_prompt` or prior turns).
- Whenever the prefix does not match (compaction, history edit, model/system-prompt/tool change, or crashed process), a fresh session is created with the full current history. When `hermes_session_id` is explicitly set, any stale idle session for that exact ID is closed immediately; when `hermes_session_id` is `None`, unmatched sessions are kept safe for concurrent conversations and bounded by `max_sessions` (evicting oldest idle non-parked sessions first) and `idle_timeout`.
- Requests flagged `hermes_auxiliary=True` (including Hermes' auxiliary client path) remain strictly ephemeral: they never reuse or evict existing sessions and close their process immediately on completion.
- Two concurrent conversations (even with identical first messages) never mix because in-use sessions cannot be claimed by another caller and prefix matching compares the full synced history (plus `hermes_session_id` when present).

### 4. Lifecycle, Cancellation & Errors
- Spawned processes run in their own process group (`start_new_session=True` / `CREATE_NEW_PROCESS_GROUP`). `cancel()`, early `stream.close()`, idle reaping (`HERMES_DEVIN_DIRECT_IDLE_TIMEOUT`, default 300s), `client.close()`, and `atexit` kill the entire process tree and shut down the loopback MCP server.
- Typed errors carry `status_code`: missing CLI (`503`), logged out / auth (`401`), refusal (`400`), rate limit (`429`), cancelled (`499`), process/protocol failure (`502`), timeout (`504`).
