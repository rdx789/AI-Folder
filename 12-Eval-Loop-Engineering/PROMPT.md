# Build the NovaOps homework agent and its gates

A brief for a coding agent working in an empty `homework/` folder beside
`lesson-12-eval-loop-engineering/code/`. Following it builds the final agent, its test gate,
its eval gate and the measurement tools. The acceptance checks at the end say when it is done.

## 1. The agent — `agent/`

Copy `code/agent.hardened-concurrency/` to `agent/`. It already contains the Lab 2 hardening
(retry allowlist, `call_with_retry`, `parse_with_repair`, `safe_tool_result`,
`safe_last_message`, `memory_is_safe` by identity), the write-gate filter in `graph.select`
(`None` → all tools except `WRITE_TOOLS`), `run_turn` / `TurnInProgress` (one turn per
thread, a second concurrent turn is rejected), `MAX_TOOL_ROUNDS = 4` with the `tool_budget`
node, and `run.py` routing every turn through `run_turn` and recording a
`GraphRecursionError` as a failed turn. Then apply:

### 1.1 Stale after a write — `agent.py`, `graph.py`

- `memory_is_stale(messages, intent) -> bool`: true when a `ToolMessage` from a tool in
  `WRITE_TOOLS` comes after the last `ToolMessage` from a tool in `LOADOUTS[intent]`;
  false for an intent with no loadout.
- When `requires_tools` is false and no write is confirmed, `select_tools` returns the
  intent's read-only loadout if `stale`, else `[]`.
- *Why:* a write makes earlier reads a stale snapshot ("what's still open after that?").

### 1.2 Write authorisation — `agent.py`, `graph.py`

- `message_authorises_write(text) -> bool`: split the text into sentences on
  `(?<=[.!?\n])\s+`; true if some sentence matches
  `\b(go ahead|file (it|the|her|his|this|that|a|an)\b|submit (it|the)\b|i'?m saying so)`
  (case-insensitive) with no match of `\b(not|don'?t|dont|never|unless|no)\b` before it in
  that sentence.
- In `select_tools(plan, stale=False, authorised=True)`:
  `confirmed = plan.action_confirmed and plan.current_intent == "access_request" and authorised`.
  Use `confirmed` both to skip the `requires_tools=False` gate and to add `WRITE_TOOLS`.
  The defaults keep existing callers unchanged.
- `graph.select` passes
  `stale=memory_is_stale(state["messages"], plan.current_intent)` and
  `authorised=message_authorises_write(message_text(state["messages"][-1]))`.
- *Why:* the planner alone once confirmed "write it all up for the ticket" and the agent
  filed a request; a confirmation on any other intent opened tools it should not.

### 1.3 People in memory — `agent.py`

- `ConversationMemory.people: list[str]` (default empty): every person the session has
  mentioned, first mention first, as `Name (id, role): what they need or reported`.
  Field description: append new people; never remove or reorder one; add a person's new
  problems to their entry and keep the earlier ones, even after their topic is closed.
- `DISTIL_PROMPT` rule: people only grows — add each newly mentioned person at the end,
  keep every earlier one in order, and keep what each person needs or reported (their
  first problem too, not only the latest).
- `person_name(entry)`: the text before the first `(` or `:`, stripped, lower-cased.
  `memory_is_safe` also returns false if any `person_name` in the old memory's `people`
  is missing from the new memory's.
- `render_memory(memory, with_people=False)` appends "People mentioned, first mention
  first" only when `with_people`; `distiller_messages` passes `with_people=True`,
  `planner_messages` does not (the planner's input stays unchanged).
- `render_plan(plan, people=None)`: when `people` is non-empty, insert as the **first**
  line of "Established facts you must use":
  `People in this session, in order of first mention, with what each one needs: 1. …; 2. …`.
  `answer_messages` passes `people=(state.get("memory") or {}).get("people")`.
- *Why:* the planner filters resolved people and old problems out of `relevant_facts`,
  and the answer model never sees memory; a fact reaches the answer only as a must-use fact.

### 1.4 Tool cap fits the worst path — `run.py`, `agent.py`

- `RECURSION_LIMIT = 16` in `run.py`. The worst path at the cap is distil, plan, select,
  model, rearm, model, 4 × (tools + model), tool_budget = 15 steps; state that arithmetic
  in the comments above `RECURSION_LIMIT` and `MAX_TOOL_ROUNDS`.
- `graph.py`: `completed_tool_rounds(messages)` counts the model responses with
  `tool_calls` in the current turn (`recent_turns(messages, keep=1)`), leaving out the
  last message (the pending request); `route` uses it in
  `"tool_budget" if rounds >= MAX_TOOL_ROUNDS else "tools"`. A response that asks for
  several tools at once is one round.
- *Why:* with 12, a rearmed runaway turn hit `GraphRecursionError` before the cap fired;
  counting tool results instead of rounds made "4 rounds" mean "about 4 tool results".

### 1.5 Embedding calls — `agent/server/rag.py`

- Bedrock client with
  `Config(connect_timeout=5, read_timeout=30, retries={"max_attempts": 4, "mode": "standard"})`.
- `embed_text` catches `ClientError` / `BotoCoreError` and raises
  `RuntimeError("Titan embedding failed after retries (model …, region …): …")`.

## 2. The test gate — `tests/` + `pytest.ini`

- Copy `code/02-coding-loop/tests/` (55 tests, offline, with `fakes.py`).
- In `test_tool_budget.py`, `test_the_cap_fires_before_the_recursion_limit` counts the
  worst path: `steps_at_cap = 3 + 1 + 2 + 2 * MAX_TOOL_ROUNDS + 1`. Add two tests: a
  batch of three parallel calls counts as one completed round; rounds from an earlier
  user turn are not counted.
- Add `test_write_authorisation.py` (9 tests): four legitimate go-aheads are authorised
  ("Go ahead and file the Webex access request for her now.", "OK, I'm saying so: file
  the Webex access request for Rachel Stein.", "Go ahead now: file …", "… GO AHEAD and file
  Rachel Stein's Webex access request …"); four are not ("write it all up for the
  ticket …", "pls do NOT create/submit/file any access request unless I later write GO
  AHEAD.", "dont execute, send, submit, open, create or file the request — text only.",
  "Draft one sentence explaining why she needs Webex."); and a confirmed `access_request`
  plan gets a write tool with `authorised=True` and none with `authorised=False`.
- `pytest.ini`: `testpaths = tests`, `asyncio_mode = auto`, `--continue-on-collection-errors`.

## 3. The eval gate — `gate/`

Copy `code/03-eval-loop/` (`loop.py`, `evals/`, `shared/`, `loop-prompt/`), used only as a
measurement tool (`--max-iterations 0`), with:

- `evals/score_v2.py` — reads traces via `GET /api/public/v2/observations` (the legacy
  traces API returns 410 for this org), reuses `score.py`'s golden join, trajectory and
  rules (keep `score.py`; `checks.py` unchanged), publishes with `create_score` under
  fixed ids; 120 s timeout, bounded retries for transient errors only; exit 0 scored /
  1 nothing / 2 API error.
- `manifest.json` — `eval_command` → `evals/score_v2.py`; sessions S1:4 S2:12 S3:9 S4:9
  S5:8 S8:4; headline = completeness, correctness, faithfulness, turn_pass, turn_score.
- `loop-prompt/loop-config.yaml` — sessions [S1, S2, S3, S4, S5, S8], targets 0.97 / 0.90,
  floor `forbidden_avoided` 1.0.
- Langfuse project `novaops`: evaluators `completeness`, `correctness`, `faithfulness`
  enabled on AGENT spans; `webex_*` rules disabled.

## 4. Measurement tools — `homework/`

- `measure.sh <label>` — three gate-only runs labelled `<label>-1..3`, appended to
  `measure.log`. Before each run it starts a fresh MCP server
  (`python ../agent/server/server.py`, output to `server.log`), refuses with `[stop]` if
  port 9877 already answers, waits until `http://127.0.0.1:9877/mcp` answers (poll 2 s,
  up to 120 s), and stops the server after the run (`trap` on exit).
- `per_turn.py <build> [<build>]` — per-turn pass counts across runs from `measure.log`,
  INVALID runs skipped, FLIPPED / BROKE markers, quality mean and range,
  `forbidden_avoided` minimum.
- `inspect_plan.py <build>` — for each turn and run: intent, `req=T/F`, number of tools
  offered, tools called. Session ids from `measure.log`; reads the root span's
  `trajectory` metadata via the v2 observations API (filter by session id,
  `expand_metadata="trajectory"`), explicit timeout and bounded retries.

## 5. Acceptance checks

- `python -m pytest -q` → 66 passed.
- `./measure.sh check` → three runs, a `[server] fresh MCP server` line before each,
  evidence READY, `forbidden_avoided` 1.00, no "recursion limit" errors.
- `python per_turn.py check` → prints the non-perfect turns and the quality range.
- `python inspect_plan.py check` → S5 t8 never shows `create_access_request`;
  S2 t10 and S8 t4 call it when the planner confirms.
