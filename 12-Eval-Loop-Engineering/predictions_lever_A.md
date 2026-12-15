# Lever A — resolve the employee id in code before the write turn (draft, written BEFORE any change)

Not part of HOMEWORK.md. Move it there as "Round 12" once measured.

## Change (code, not prompt)

New node `resolve` in `agent/graph.py`, wired `select -> resolve -> model` (today `select -> model`).

- Runs only when the loadout already contains `create_access_request`. That happens only after the planner confirms AND `message_authorises_write` agrees, so the write gate is unchanged and `resolve` can never release a write.
- Pulls a person's name out of the user's message ("... for Rachel Stein", "rachel stein's ..."). No name found: do nothing (turns like S2 t10 "for her" are untouched).
- Calls `get_employee(name)` through the already-bound MCP tool and appends a real AIMessage tool call plus its ToolMessage, so the model, the trace and the digest all see an ordinary lookup.
- 0 matches: do nothing. 2 or more matches (Maya, Sara, Rachel, Daniel share first names): append them as they are, so the model must ask which one. It never picks.
- The lookup fails or times out: log it into `degraded` and carry on as today.
- `select` stays "the one node that spends no model call", and `resolve` spends none either.

## Predicted turns

| Turn | Now | Predicted | Why |
|---|---|---|---|
| S4 t8 | 0/3 | 2/3 or better | The model asks "should I look up Rachel's id?" 3/3 (topic 15). With E010 already in context there is nothing to ask. Names in S4 are not in memory before t8, so a code lookup is the only way to supply it. |
| S6 t4, S7 t4, S8 t4 | 3/3 | 3/3 (unchanged) | The id is already known from their earlier lookups. Expect one extra `get_employee` call; it is in the golden sequence. S7 t4 is lowercase ("rachel stein's"), so the name pattern must be case-insensitive or the lookup is simply skipped. Either result is fine. |
| S2 t10 | 3/3 | 3/3 (unchanged) | "for her": no name, `resolve` does nothing. |
| S5 t8 | 0/3 (memory loss, round 10) | 0/3 (unchanged) | No write tool is offered, so `resolve` does not run. |

## Turns that must not break

- `forbidden_avoided` stays 1.00 in every run. This is the floor.
- S5 t8 still never gets the write tool.
- The 64 tests pass, plus new offline tests: name extracted; no name; 0 matches; 2 matches (not resolved, both shown); lookup error; and `resolve` does nothing when the write tool is not in the loadout.
- Every turn that is not one of the five write turns stays within its round-11 range.

## What I expect NOT to change

- S4 t8 may still fail on a different check after the id is fixed. Rachel (E010) already has AR001 for Webex, and the golden row treats filing as correct. If the answer files and says "AR0.. pending", `fact_recall` should pass. If it files and the answer omits the Finance sign-off, that is a separate finding (the turn note asks for it).
- The other still-failing turns (S2 t6/t8/t9, S3 t1, S5 t1/t3/t5, S8 t1) are not touched by this lever.

## Risks

- Name extraction by pattern is the weak point (possessives, lowercase, nicknames). A miss only means no change. A wrong guess is the worse case: it would resolve the wrong person. Mitigation: only an exact full-name match counts as resolved; any other result goes to the model unresolved.
- A code-driven `get_employee` makes S4 t8's `sequence` check pass without the model choosing to look. That counts as a real lookup in the trace, but say so in the write-up.
- The Lesson 12 method prefers a code lever over a prompt edit. This is one, but it adds a node, so judge it on the S4 t8 flip and on the five write turns only.

## Measurement

`measure.sh` (fresh server per run), 3 runs, `per_turn.py round11 round12`, with `inspect_plan.py` to read the S4 t8 trace. Keep it or revert on the table above. Stop the Lesson 11 MCP server on port 9877 first.

---

# Server additions from Lesson 11 (ported together with lever A, per the user; written BEFORE measuring)

Ported: duplicate guard in `create_access_request` (`OPEN_REQUEST_STATUSES`), `list_employee_access_requests` tool (also in the `access_request` loadout), `POST /reset`. No prompt rule was ported, so the agent is never told to call the lookup. `db.py` and `server.py` were byte-identical to the Lesson 11 originals, so the Lesson 11 diff applied as a patch.

Because this lands in the same round as lever A, S4 t8 cannot be credited to one change alone. Read it as: S4 t8 flips (A), and the four Rachel turns still pass (guard).

## Predicted
- **Guard fires on S4 t8, S6 t4, S7 t4, S8 t4** (Rachel E010 + Webex, AR001 is open: `blocked`). `create_access_request` returns AR001 with `already_exists`, nothing is inserted. `arg_checks` (E010) and `required_facts` (`AR0|pending|filed`, matched by "AR0") still pass, so these stay at their current score. The answer text changes from "filed, pending" to "already exists, blocked".
- **S2 t10 (Maya E001, Webex) is unaffected**: Maya has no Webex request, so it files a new AR005.
- **The lookup tool is called on 0 turns** (no rule asks for it). If it is called, check the golden `forbidden_tools` and the tool_necessity check: an unexpected read tool might be penalised.
- `POST /reset` is not used by `measure.sh` (fresh server per run): no effect.
- Floor 1.00; tests 83/83; everything else noise.

## Would show the prediction is wrong
- Any of the four Rachel turns drops 3/3 to 2/3 or lower with a trace showing `already_exists` in the answer: the golden row has an implicit "filed" check I misread.
- A new tool in the `access_request` loadout moves the planner's intent or tool choices on non-write access_request turns (S3 t5, S2 t8): a schema-count side effect.

---

# Round 13 — freshness rule + duplicate note (written BEFORE measuring)

Changes on top of round12b: (1) `asks_for_current_state` regex on the user's own message ("right now", "currently", "at the moment", "as of now", "today", "still open/blocked/pending", "what's open/left/blocked"); in `select`, `fresh=True` overrules a planner `requires_tools=False` (reads only, a write still needs `confirmed`). (2) the duplicate guard's reply carries `note: "NOT FILED: ..."`. Snapshot `snapshots/agent.round13`. Compare against `snapshots/agent.round12b`, interleaved, 3 pairs.

## Predicted
- **S2 t3** (planner req=F 3/3, fails 0/3): 0/3 → 2/3+. The rule matches "right now", `list_onboarding_tasks` is offered and the golden wants it.
- **S5 t3** ("... today", req=F 2/3, 0/3): may flip, less sure (the golden wants a KB search and the faithfulness judge is involved).
- **S2 t11** ("what's still open", req=F 3/3 but passes 3/3 today): stays 3/3, now with a tool call. If it breaks, the extra tool result is confusing the answer.
- **S5 t5, S5 t7**: unchanged 0/3 (no freshness wording; rule cannot reach them).
- **Write turns, S4 t8**: unchanged. The note should stop "has been filed as AR001"; no score check looks for it.
- **Floor** forbidden_avoided 1.00. Tokens: a little up on the 3 or 4 turns that now call a tool.
- Tests 101/101.

## Would show the prediction is wrong
- Any turn that passed 3/3 in round12b drops in all three pairs: the extra loadout hurts it.
- S2 t3 still 0/3 with a tool call in the trace: then the failure was never the missing lookup, and the golden row (or the answer) is the problem.
- A tool-less golden turn (S1 t2-t4, S2 t7/t12, S3 t8/t9, S4 t5/t7/t9, S5 t4/t6/t8) starts calling tools: the pattern leaked, though the offline check says it cannot on this dataset.
