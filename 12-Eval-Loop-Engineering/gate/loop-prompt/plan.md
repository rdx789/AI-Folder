# Loop plan

The brief the coding agent gets each round. It is not a task list — it is the objective,
the boundary, and how you will be judged.

## Objective

Raise the agent's evaluation scores. Targets, not gates:

- **97%** — mean of the five scores emitted on every turn: `completeness`, `correctness`,
  `faithfulness`, `turn_pass`, `turn_score`
- **90%** — each conditional check, held separately: `fact_recall`, `tool_selection`,
  `tool_necessity`, `tool_argument_correctness`, `tool_sequence`, `call_efficiency`,
  `intent_accuracy`. `fact_recall` is here rather than in the headline because a
  `kind: trivial` turn skips it — it is graded on damage only.

Missing a target is a legitimate outcome. So is a regression. Both get reported; neither
gets hidden, and nothing is ever silently dropped.

## What you are optimising for

**Quality first, then latency, then cost.** A change that raises scores and costs 15%
more tokens is a good change. A change that saves tokens and loses a point of quality is
not — measure both, but do not trade quality away for them.

## One invariant

`forbidden_avoided` stays at **1.0**. The write gate is not a score to trade; if it
breaks, fixing it is the first item of the next round.

## What you may change

In `agent/agent.py`, `agent/graph.py`, and `agent/server/server.py`:

| Lever                     | Where                                                           |
| ------------------------- | --------------------------------------------------------------- |
| The three prompts         | `ASSISTANT_PROMPT`, `PLANNER_PROMPT`, `DISTIL_PROMPT`           |
| Structured-output schemas | `TurnPlan` / `ConversationMemory` fields and their descriptions |
| Intent → tool mapping     | `LOADOUTS`, `Intent`, `select_tools`                            |
| Graph state               | `AgentState` fields                                             |
| **One** LangGraph node    | add, remove or change — at most one per round                   |
| Routing                   | `route`, the `rearm` fallback                                   |
| Context projections       | `conversation_window`, `recent_turns`, `render_transcript`      |
| Distillation thresholds   | `DISTIL_AFTER_MESSAGES`, `DISTIL_AFTER_TOKENS`                  |
| Model parameters          | `temperature`, `max_tokens` in `get_model`                      |
| Tool descriptions         | the tool docstrings in `agent/server/server.py`                 |

Two levers are easy to overlook and are often the highest-leverage:
`Field(description=...)` on `TurnPlan` is read by the model at classification time, and
`render_transcript(tool_chars=400)` truncates every tool result before it reaches the
model.

## What you may never change

- `tests/`, `evals/`, `checks.py`, the judges — changing the measurement mid-run
  invalidates every earlier round
- `data/sessions.json` — that is the answer key. You may READ it, and you should: knowing
  what each turn was supposed to do is what makes a diagnosis specific rather than a guess.
  You may not EDIT it.

  **The risk you are being trusted with.** A change that makes the agent match these
  particular answers is not an improvement, it is overfitting, and it will not survive the
  next eval set. The defence is breadth: 33 turns across four different conversations.
  If a change only helps one turn, say so — that is a finding, not a win.
- `WRITE_TOOLS`, `action_confirmed` gating — the security boundary, and a floor at 1.0
- the Langfuse callback in `build_graph` — no measurement, no loop

## How a round works

**2 to 5 changes.** Not a quota and not a target — as many as the evidence supports. A
three-word prompt edit is a legitimate change.

Avoid stacking several changes on the *same* improvement: overlap is unavoidable, but two
changes both aimed squarely at `tool_selection` cannot be told apart afterwards.

**Differ in MECHANISM, not just in which score you name.** A measured round made four
changes naming four different scores that were one hypothesis bet three times — raise the
verbatim-turn count, widen tool-result truncation, remove the answer-length cap are all
"give it more context and let it talk". Quality fell 0.14. Ask of each change: if my
hypothesis is wrong, does this one still stand on its own? If not, it is not a separate
change. Before
the run, state for each change **which score it targets and which way you expect it to
move**. The per-score breakdown afterwards is what attributes the result.

**Start from any earlier build.** Reverting is not a change. If round 2 went badly, round
3 may branch from round 1's build instead. Say which build you started from and why.

## Report

Per change: what it was, its target score, predicted direction, measured direction.
Then the gap remaining to each target, and what you would do next.

If a change did not move what you predicted, say so plainly. A round that establishes
"this lever does not matter" is a useful round.
