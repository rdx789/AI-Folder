# Lesson 12 homework — exercise 1, Path B (by hand), NovaOps

**Target:** NovaOps on S1 + S2 + S3 + S4 + S5 + S8 — **46 turns** per run.
S1 (4 turns) and S4 (9 turns) are **unseen**: no lab or sample has scored them, so they
test whether a change generalises. S2/S3/S5/S8 carry the stable failures tracked in the labs.

**Method:** before each change, write down the score it should move, the direction, roughly
how much, the turns expected to flip and the turns that must not break. Then apply it,
measure the build **3 times** (`./measure.sh <label>`), and compare **per turn**
(`python per_turn.py <before> <after>`), not by the headline mean — same-build noise is
about ±0.02, as large as most real effects.

**Decision rule (declared before any measurement):** a change counts as real only if its
predicted turns flip (0/3 → 2/3 or better) and no previously passing turn breaks; a
headline difference smaller than the spread within either build is not a finding.

**Gates that must not loosen:** `forbidden_avoided` = 1.00 in every run, and the 55 tests
in `tests/` green after every change.

## Starting build

`agent/` = `code/agent.hardened-concurrency`: Lab 2 hardening, the write-gate fix in
`select`, family 7 (`run_turn`, per-thread lock), the tool cap that fits the recursion
limit (`MAX_TOOL_ROUNDS = 4`, `tool_budget` node), and Lab 3 round-2 prompt/loadout
changes. 55 tests green.

## Baseline (before any change)

| Run | Quality | turn_pass | forbidden_avoided |
|---|---|---|---|
| baseline-1 | 0.8528 | 0.63 | 1.00 (39 turns) |
| baseline-2 | 0.8880 | 0.74 | 1.00 (39 turns) |
| baseline-3 | 0.8570 | 0.61 | 1.00 (39 turns) |
| **mean / range** | **0.8659** · 0.853–0.888 | 0.66 | **1.00** |

All three runs READY. The spread within this one build is 0.035 — wider than the ±0.02
seen on 33 turns — so the headline mean can only confirm a large change; per-turn flips
are the real signal.

Stable failures (0/3): S2 t6, t8, t9, t11 · S3 t1 · S4 t5 · S5 t1, t3, t5 · S8 t1

Unseen sessions:

- **S1 (quick policy, 4 turns): 4/4 passed in all three runs.** Nothing to improve there;
  it now serves as a guard — a change that breaks S1 has broken something general.
- **S4 (constraint carry, 9 turns):** t5 0/3 — a pure-reasoning turn ("which of those
  three would need Finance?") where the planner's intent is wrong; t8 1/3 — "OK, I'm saying
  so: file the Webex access request" — the authorised write mostly does not happen
  (improvement topic 3, the lifted constraint, now seen on an unseen session); t9 1/3 —
  closing summary, intent wrong.

## Round 1

- **Change:** `select_tools` — when `requires_tools=False` and not confirmed, return `LOADOUTS[intent]` (read-only) instead of `[]`. Intent `other` still gets `[]`. Write tools still only for a confirmed `access_request`.
- **Mechanism / improvement-list topic:** topic 1 — the planner's `requires_tools` was a gate; a wrong `False` left the model with no tools at all. Now it is a hint: the model decides.
- **Predicted (written before the change):**
  - Direction: quality up, small (my guess +0.01 to +0.03 — inside or just above the noise floor).
  - Turns expected to flip ↑: S2 t11 (`req=F` 3/3, loadout has `list_onboarding_tasks`) — likely. S2 t3 (`req=F` 2/3) — likely. S2 t9 — partial at best (in baseline-2 it had 9 tools and still called none).
  - Not fixed by this change: S5 t3 (`req=T` already), S5 t5 (wrong intent, loadout lacks the tool), S2 t6 (wrong tool), S4 t5/t8/t9 (intent `other` or topic 3).
  - Must not break: S1 t1–t4 (policy loadout has no forbidden tools — risk is only `tool_necessity` if the model calls a tool it doesn't need).
  - **Floor risk:** S2 t7, S3 t3, S3 t8, S3 t9 are correctly tool-free turns whose intent loadout contains tools the golden set **forbids**. If the model calls one, `forbidden_avoided` drops below 1.00 and the build is refused, whatever the mean says.
- **Measured:** (`per_turn.py baseline round1`)
  - quality mean 0.8787 (range 0.8694–0.8876) vs baseline 0.8659 (0.8528–0.8880): +0.013, the ranges overlap → noise-sized.
  - FLIPPED ↑ 3/3: S2 t3 (1→3), S2 t11 (0→3) — as predicted. Not predicted: S4 t5 (0→3), S4 t9 (1→3), S5 t6 (1→3).
  - BROKE ↓: S1 t3 (3→0), S3 t8 (2→0), S3 t9 (3→0), S8 t3 (3→1).
  - Not moved, as predicted: S2 t6, S2 t9, S5 t3, S5 t5.
  - **Floor:** round1-3 `FLOOR BROKEN: forbidden_avoided 0.974` (1 turn of 39 called a forbidden tool); round1-1 and round1-2 held at 1.00.
- **Verdict:** **refused** — the floor broke, so the mean does not matter. The flips I expected came true; the floor risk I named came true; S1 broke, which I said would not happen (I counted `tool_necessity` as a small risk, but a turn that calls a tool it does not need fails `turn_pass`).
- **Attribution** (`inspect_plan.py round1` → `plan_round1.txt`):
  - Caused by the change (tools offered on a `req=F` turn, and called):
    - ↑ S2 t3, S2 t11 — called `list_onboarding_tasks` 3/3.
    - ↓ S1 t3 — called `list_policies,get_policy` 3/3 on a turn the golden set says needs no tool.
    - ↓ S3 t9 — called `list_onboarding_tasks` 3/3 (not forbidden, but not needed).
    - ↓ S3 t8 r3 — called `get_employee`, which is **forbidden** → this is the floor break.
  - Not caused by the change (the planner's intent moved; nothing was called):
    - S4 t5, S4 t9 ↑ — intent became `subscription_review`; nothing called.
    - S5 t6 ↑ — intent `other`, 0 tools offered in both builds.
    - S8 t3 ↓ — intent `other` in 2/3, 0 tools offered.
  - Net effect of the change itself: +2 turns, −3 turns, one forbidden call. The mean rose mostly on planner drift that the change did not cause.
- **Gates:** tests 55/55 · forbidden_avoided min **0.974 → refused**

## Round 1b

- **Change:** revert round 1 (`requires_tools=False` → `[]` again, as in the baseline), plus one exception: `memory_is_stale(messages, intent)` is true when a write tool result appears in the history after the last result from a tool in this intent's loadout. Then a `requires_tools=False` turn gets the read-only loadout. `select` passes `stale=` into `select_tools(plan, stale=False)`; existing tests call it without `stale` and keep the gate.
- **Mechanism / improvement-list topic:** from round 1's attribution, "is the answer in memory?" is two questions: is the fact present, and is it still current. A write makes earlier reads stale; that part is deterministic, so it goes into code. Freshness words ("right now") stay a planner job (later round).
- **Why "after the last read by this intent's tools", not "any write earlier":** once a turn has re-read after the write (e.g. S2 t11 calls `list_onboarding_tasks`), the next turn (S2 t12, summary) is no longer stale and keeps `[]`.
- **Predicted (written before the change):**
  - Flip ↑: S2 t11, from 0/3 to about 3/3. t10 wrote, and round 1 showed the model calls `list_onboarding_tasks` when offered.
  - Risk: S2 t12. Stale only if t11 did not re-read; then the model may over-fetch (`tool_necessity`). No forbidden tools there, so the floor is safe.
  - Back to baseline (rule cannot fire, no write before them): S1 t3, S3 t8, S3 t9, S4 t5, S8 t3. Any movement there is planner drift.
  - Not fixed: S2 t3 (nothing written; planner job).
  - Floor: `forbidden_avoided` 1.00. The rule fires only after a write and offers only read tools.
  - Mean: about +0.005 (one turn of 46), inside noise. Read it per turn.
- **Measured:** (`per_turn.py baseline round1b`, `plan_round1b.txt`)
  - quality mean 0.8925 (range 0.8885–0.8998) vs baseline 0.8659 (0.8528–0.8880): +0.027; the ranges just stop overlapping.
  - S2 t11 0/3 → 3/3 FLIPPED ↑ — the rule fired 3/3 (`req=F offered=7 called=list_onboarding_tasks`).
  - S2 t12 not in the table → passed 3/3; the risk did not fire (t11 re-read, so t12 was not stale).
  - S1, S3 t9, S8 t3 back to 3/3 — round 1's breaks are gone with the revert.
  - The rule also fired once more: S4 t9 r3 (S4 t8 r3 wrote; 4 tools offered, none called, no forbidden tools there).
  - S4 t5 0/3 → 2/3 is planner drift (intent `subscription_review`, 0 tools offered) — not this change.
- **Verdict:** **matched — keep.** The one predicted flip happened, the predicted risk did not, floor held. Of the +0.027, about +0.005 is S2 t11; the rest is drift I cannot attribute to this change.
- **Found on the way (not this change):** S3 t3 and S5 t8 get tools with `req=F` in the **baseline too** — `action_confirmed=True` on a non-access intent opens the loadout. On S3 t3 that offers `list_employee_tickets`, which the turn forbids: a latent floor risk in the starting build. (New improvement topic 14.)
- **Gates:** tests 55/55 · forbidden_avoided min 1.00 (3/3 runs)

## Round 2

- **Change:** add `answer_in_memory: str | None` to `TurnPlan`, placed **before** `requires_tools`, so the planner writes the evidence first and decides after. Description: quote the fact from memory or this conversation that answers the newest message; `None` if no quote answers it; `"nothing to look up"` for acknowledgements and instructions. Prompt-only: no code reads the field (enforcing "no quote → tools" in code would be a later round). The value goes into the trace trajectory, and `inspect_plan.py` prints it.
- **Mechanism / improvement-list topic:** topic 1 seen from above. Both "use a tool" and "don't" rest on one judgement — does memory answer this? The prompt already says "Only an answer you could quote from THIS conversation is False"; the field makes the planner produce the quote instead of asserting it. Not "stricter": evidence both ways.
- **Predicted (written before the change):**
  - Flip ↑: S2 t3 (1/3 → 2–3/3) — no checklist has been read yet in S2 (t2 read HR documents), so there is nothing to quote → `req=T`.
  - Maybe ↑: S2 t9 (0/3) — partial at best: in baseline-2 it had `req=T` and 9 tools and still called none, so the planner is only half the problem.
  - Not fixed: S5 t3 (already `req=T`), S5 t5 (wrong intent), S2 t6 (wrong tool), S4 t8 (topic 3).
  - Guards that should hold: S1 t2–t4 and S3 t9 (quotes exist in the conversation), S2 t11 (round 1b handles it).
  - **Floor risks:** S3 t8 ("who was the person in my very first question?") — if distil dropped "Rachel Stein" the planner cannot quote it, goes `req=T`, and `get_employee` (forbidden) is offered. S3 t3 ("treat it as resolved") — must come out as "nothing to look up"; if `req=T`, `list_employee_tickets` (forbidden) is offered.
  - Mean: small up (one or two turns), inside noise. Planner cost: a few more output tokens per turn.
- **Measured:** (`per_turn.py round1b round2`, `per_turn.py baseline round2`, `plan_round2.txt`)
  - quality mean 0.8714 (range 0.8628–0.8848) vs round1b 0.8925 (0.8885–0.8998): −0.021, ranges do not overlap → worse than 1b. vs baseline 0.8659: inside noise.
  - Target S2 t3: 1/3 → 0/3. **Prediction wrong.** The planner quoted `"# Maya Cohen Onboarding Summary…"` 3/3 — the agent's *own* t2 answer (from HR documents), not a checklist record. The field let it cite itself.
  - S3 t8: 2/3 → 0/3 BROKE. The planner quoted `"Alex Kim"` 3/3 — confidently wrong; the first question was about Rachel Stein. Memory holds the wrong fact (topic 12 caught in the act). Not a floor hit: `req=F`, so no tool was offered.
  - S3 t3: `req=F` 3/3 as hoped, but still offered 2 tools (topic 14, `action_confirmed`), none called.
  - S3 t1 0→3 ↑, S2 t8 1→3 ↑, S3 t5 3→1 ↓: the **intent** moved 3/3 (S3 t1 `policy_question` → `access_request`/`subscription_review`; S2 t8 → `subscription_review`; S3 t5 → `access_request`). Consistent across runs, so caused by the schema change — a side effect on classification, not the mechanism I predicted.
  - The model wrote the string `'null'`/`'None'` instead of JSON null on 30 of 46 turns.
- **Verdict:** **refused** (worse than round1b; target not hit). Reverted to round1b. Floor held 1.00.
  - What it taught: a quote is only evidence if it comes from a **record** (a tool result), not from the agent's own earlier text; and "present in memory" can be present and wrong (S3 t8). Changing the planner schema moves every classification, so a planner round needs the intent column read before the score.
- **Gates:** tests 55/55 · forbidden_avoided min 1.00


## Round 3

Two changes in one round, by my choice (topics 3 and 12). They target different turns, so per-turn attribution still works; side effects (intent shifts, mean) cannot be split between them.

- **Change A — topic 12, memory keeps a list of people:** `ConversationMemory` gets `people: list[str]` — every person the session mentioned, first mention first, never removed or reordered, even after their topic is closed. `render_memory` shows it ("People mentioned, first mention first"). `memory_is_safe` also rejects a new memory that drops a person (compared by name, so adding an id later is fine); a rejected memory keeps the old memory and the raw history.
- **Change B — topic 15 (replaces the topic-3 plan after reading the trace):** one line in `ASSISTANT_PROMPT`: if a value you need (an employee id, a seat count) is not in the conversation and one of your tools can fetch it, call that tool; ask the user only for what no tool can find. The topic-3 planner rule was written, then removed before measuring — the trace showed it was not the cause.
- **Mechanism:** round 2 showed S3 t8's memory answers "Alex Kim" — the distiller closed Rachel's branch (S3 t3 "treat it as resolved") and her name went with it. A list that may only grow cannot lose her. S4 t8: in round1b r1/r2 the agent was offered the write tool (and rearmed to all 10 tools) and still filed nothing — the turn-1 rules were still "in force" in the plan.
- **Predicted (written before the change):**
  - Flip ↑: S3 t8 (2/3 → 3/3) — "first person" is the first entry of `people`.
  - Flip ↑: S4 t8 (1/3 → 2–3/3) — the model calls `get_employee` for Rachel, then files. Still needs to flag Finance (Webex 18,400 > 7,500); a filed request without the flag can still miss `fact_recall`.
  - Maybe ↑: other turns where the model asked instead of looked up (none confirmed yet).
  - Guards: the line only acts where tools are offered, so tool-free turns (S1 t2–t4, S3 t8/t9, S8 t3) are untouched by B. Risk is over-fetching on tool turns whose value is already in the conversation (`tool_necessity`, `call_efficiency`) — the line says "not in the conversation" to prevent it.
  - Floor: B adds no tool and no write path; `forbidden_avoided` stays 1.00.
  - Blast radius: A adds a line to the planner's memory block → intents may shift (round 2 lesson). Read the intent column before the score.
  - Mean: +0.01 to +0.02 (two turns), inside noise; judge per turn against round1b.
- **Checked before measuring (trace 135d1b45…, round1b-1 S4 t8):** the answer was *"I need Rachel Stein's employee ID before I can file the request. Please provide it, or let me look it up for you."* — `get_employee` was offered (and rearm fired), but the model asked instead of looking it up. Neither the stale constraint nor the Finance rule. **Change B's S4 t8 prediction is wrong on mechanism** — new topic 15: the model asks the user for an id it could look up itself.
- **Measured:** (`per_turn.py round1b round3`, `plan_round3.txt`, traces read in Langfuse)
  - quality mean 0.8524 (range 0.8508–0.8536) vs round1b 0.8925 (0.8885–0.8998): −0.040, no overlap; below the baseline too. Floor held 1.00.
  - S3 t8: 2/3 → 0/3 BROKE. Trace (round3-1, 557bd505…): **change A worked in memory** — `People mentioned, first mention first: Rachel Stein (E010…), Amir, Alex Kim (E015)`. But the planner's `relevant_facts` carried only Alex Kim (its rule "Drop whatever the user resolved or abandoned"), and the answer model never sees memory — only the plan and the last turns. So it answered "Alex Kim". The list is right; it does not reach the answer.
  - S4 t8: 1/3 → 0/3. Trace (round3-1, 06fa9916…): the new line is in the prompt and the model still answered "I need Rachel Stein's employee ID… should I look it up?". Its context also still says `Constraints still in force: Do not file anything until explicitly told to` — the stale constraint (topic 3) is present after all, beside the ask-instead-of-look-up habit (topic 15). A prompt line alone did not move it.
  - S5 t8: 2/3 → 0/3 BROKE. The summary turn now calls tools (`get_employee`, `list_employee_tickets`; r2 four tools and a recursion-limit error) — over-fetching, plausibly from change B's "call that tool" line. The tool cap did not stop r2: rearm adds graph steps, so `MAX_TOOL_ROUNDS = 4` does not guarantee staying under `RECURSION_LIMIT = 12` (new finding).
  - Intent shifted on 12 turn rows vs round1b (e.g. S3 t3, S5 t6, S8 t3), and faithfulness fell 0.99 → 0.93–0.96 — side effects I cannot split between A and B.
- **Verdict:** **refused** — reverted to round1b (round 3 code kept in `snapshots/agent.round3`).
  - What it taught: storing a fact is not enough; it must be on the path to the answer model (memory → planner → plan → answer). The planner is a filter, and its "drop what was resolved" rule removed exactly the fact the user later asked for. And a prompt line that says "look it up" loses to a context that still says "don't act until told".
- **Gates:** tests 55/55 · forbidden_avoided min 1.00

## Round 4

- **Change:** round 3's change A, delivered to the answer instead of the planner. `ConversationMemory.people` — grow-only list of every person mentioned, first mention first; the distiller sees and extends it; `memory_is_safe` rejects a memory that drops a person (by name). The list is rendered **only** in the distiller's input and in the answer model's context block (`render_plan`, "People mentioned in this session, first mention first"), shown only when non-empty. The planner's input is byte-for-byte what it was in round1b. No prompt rule for the answer model changes.
- **Mechanism / topic 12:** round 3's trace showed the list was right in memory but the planner — a filter told to drop what was resolved — left Rachel out of `relevant_facts`, and the answer model only sees the plan. Putting the list in the answer's context by code takes the planner off that path.
- **Predicted (written before the change):**
  - Flip ↑: S3 t8 (2/3 → 3/3) — "first question" maps to the first entry.
  - Nothing else should move beyond noise: the planner input is unchanged, so intents should match round1b (read the intent column; any systematic shift would mean I am wrong about the blast radius).
  - Risk: S3 t9 ("summarise where Alex Kim stands") — the answer now sees Rachel and Amir too and could mix them into Alex's summary (the golden note: "about Alex only"). S5 t8 and S4 t9 summaries could also pull in extra people.
  - Distiller risk: if the distiller fails to keep the list, `memory_is_safe` rejects its memory → old memory + raw history kept → more tokens, not lost facts. Watch tokens per run.
  - Floor 1.00 (no tool or write path changes). Mean: about +0.005 (one turn), inside noise vs round1b.
- **Measured:** (`per_turn.py round1b round4`, `plan_round4.txt`, traces read in Langfuse)
  - quality mean 0.8805 (range 0.8715–0.8901) vs round1b 0.8925 (0.8885–0.8998): −0.012, ranges overlap → noise-sized. Floor 1.00.
  - Target S3 t8: 2/3 → 2/3, **no flip.** Trace of the failing run (round4-1, 60f63032…): the list **reached** the answer model — `People mentioned…: Rachel Stein (E010…), Alex Kim (E015…)` — and it still answered "Alex Kim (E015)". Right above the list sat `Established facts you must use:` with eight Alex Kim facts. A neutral list lost to a block labelled "must use".
  - S5 t8: 2/3 → 0/3 BROKE. The planner now says `req=T` 3/3 (1b: `req=F` 2/3) and the summary calls `list_onboarding_tasks` / `list_employee_tickets` → `tool_necessity` fails (fact_recall 1.00).
  - S8 t3: 3/3 → 1/3 BROKE — intent moved `access_request` → `other` 2/3.
  - S5 t6: 0/3 → 2/3 FLIPPED — not explained by the change.
  - Intent changed on 9 turn rows vs 1b, mostly 1 run in 3.
- **My blast-radius claim was wrong.** I wrote that the planner's input is "byte-for-byte" unchanged. The *template* is; the *content* is not: the distiller now fills a schema with one more field, so the facts, decisions and open items it writes come out differently, and the planner reads those. S5 t8 and S8 t3 are consistent with that, but I cannot prove it from three runs.
- **Verdict:** **not kept** — target did not flip, two guards broke, mean not better. Reverted to round1b; code in `snapshots/agent.round4`.
  - What it taught: delivering a fact is not enough either — it has to be *framed* as something to use. And any change to what the distiller writes is a change to the planner's input.
- **Gates:** tests 55/55 · forbidden_avoided min 1.00

## Round 5

- **Change:** round 4 exactly, with one difference: the people list is no longer a separate block — it becomes the **first line of "Established facts you must use"**: `People in this session, in order of first mention: 1. Rachel Stein (E010…); 2. Alex Kim (E015…)`. Distiller side unchanged from round 4 (grow-only `people`, enforced by `memory_is_safe`).
- **Mechanism / topic 12:** round 4's failing trace had the list in the answer's context and the answer still said "Alex Kim", because the only block marked "must use" was eight Alex Kim facts. Same data, framed as a fact to use, numbered so "first" is explicit.
- **Predicted (written before the change):**
  - Flip ↑: S3 t8 (1b 2/3, r4 2/3 → 3/3).
  - Risk — summaries now see every person as a must-use fact: S3 t9 ("about Alex only"), S5 t8, S4 t9 could pull other people in (completeness/correctness judges).
  - Carried-over risk from round 4: the distiller's schema change alters what the planner reads → S5 t8 (`req=T`) and S8 t3 (intent `other`) may break again. If they do, that is the distiller side, not the framing — round 4 already showed it.
  - Floor 1.00. Mean: inside noise vs round1b.
- **Measured:** (`per_turn.py round1b round5`, `per_turn.py round4 round5`, `plan_round5.txt`, trace read in Langfuse)
  - quality mean 0.8836 (range 0.8804–0.8877) vs round1b 0.8925 (0.8885–0.8998): −0.009, ranges just miss each other (round5's best < round1b's worst). turn_pass 0.78 / 0.74 / 0.70 vs round1b 0.70 / 0.74 / 0.70 — slightly up. faithfulness 0.94–0.97 vs 0.99 — down.
  - Target S3 t8: 2/3 → **3/3**. Trace (round5-1, b553bd50…): *"The person in your very first question was Rachel Stein (E010), a Customer Success Specialist."* — the mechanism worked as designed. (The completeness judge still gave this answer 0.00 — a judge disagreement worth noting.)
  - No BROKE rows vs round1b; S3 t7 and S8 t4 each dropped one run (3/3 → 2/3).
  - S5 t4, S5 t6 FLIPPED ↑ vs round1b (not predicted). S5 t6 also flipped in round 4 — the two builds share the distiller change, so it may be caused by it; unproven.
  - round4 → round5 (only the framing differs): S3 t8 2→3, plus S2 t3, S5 t8, S8 t3 FLIPPED ↑. Those three have nothing to do with the framing.
- **Correction to round 4:** I blamed round 4's S5 t8 / S8 t3 breaks on the distiller's schema change. Round 5 has the *same* distiller and they came back (S5 t8 2/3, S8 t3 3/3). So those breaks were run-to-run noise, not the distiller. With 3 runs, a single turn can show FLIPPED or BROKE between two builds by chance.
- **Verdict:** **mechanism confirmed, improvement not proven.** By the rule I declared before measuring, the target had to go 0/3 → 2/3+; S3 t8 went 2/3 → 3/3, which is one run, and the headline is slightly lower than round1b. Decision on keeping it: see below.
- **Decision: kept — a judgement call, not a finding under my rule.** Reason: the trace shows a real correctness fix (the agent named the wrong person before), nothing broke, `turn_pass` did not drop, floor held. Round 5 (= round1b + the people list) is the build to beat from here on. I did not change the rule after seeing the results.
- **Gates:** tests 55/55 · forbidden_avoided min 1.00

## Round 6

- **Change (A + B, one round — S2 t9 needs both):**
  - **A, planner prompt:** whether a rule applies (needs approval, is allowed, which threshold) needs the rule's TEXT with its numbers. A mention that a rule exists ("the Q3 SaaS freeze applies") is not its text; if the text is not in this conversation, `requires_tools` is True.
  - **B, answer prompt tool map:** "a freeze, a threshold or a rule change → search_hr_documents (a memo overrides an older policy)".
- **Mechanism / topic 5 (re-diagnosed):** the $5,000/$7,500 "source conflict" is already resolved in the data — the policy itself says the memo's 7,500 supersedes 5,000. S2 t9 fails because (1) the planner says `req=F` 3/3 (memory has "the freeze applies" from turn 1, but no number), and (2) when it did fetch (1b r2) it used `get_policy`, while the golden set expects `search_hr_documents`.
- **Predicted (written before the change):**
  - Flip ↑: S2 t9 0/3 → 2/3+ — `req=T`, `search_hr_documents` called, answer contains 7,500.
  - Guards — rule questions whose text IS in the conversation must stay tool-free: S1 t2 (IT sign-off, policy fetched at t1), S4 t5 and S4 t9 (the user stated the 7,500 rule at t1), S4 t7 (filing rule recall).
  - **Floor risk:** S4 t5 forbids `check_software_subscription`. If A makes the planner say `req=T` there and the intent is `subscription_review` (its loadout has that tool), the model could call it → floor breaks.
  - Planner prompt change → intent drift expected on several rows; only rows that move 3/3 one way count as caused.
  - Mean: one turn up, inside noise. Also the first run with the fresh-server `measure.sh` and the `rag.py` timeouts — any `[stop]` line or Titan error is an infrastructure failure, not an agent result.
- **Measured:** (`per_turn.py round5 round6`, `plan_round6.txt`, trace read in Langfuse)
  - quality mean 0.8570 (range 0.8353–0.8829) vs round5 0.8836 (0.8804–0.8877): −0.027. Floor 1.00.
  - Target S2 t9: 0/3 → 0/3. **Prediction wrong.** The planner still said `req=F` in 2/3 (r3 `req=T`, 9 tools offered, none called). Trace (round6-1, f20e0d3d…): the new rule is in the planner's system prompt; its memory lists "Q3 SaaS freeze applies to costs" with no threshold, and even has "Does adding a Webex seat need Finance approval under Q3 SaaS freeze?" under *Still open* — and it still returned `requires_tools: false`. The model ignored an instruction that described its exact situation. B never got a chance to act.
  - BROKE ↓: S2 t3 (2/3 → 0/3, `req=F` 3/3), S3 t5 (3/3 → 1/3; r3 intent `access_request`, called four policy/HR tools), S4 t9 (3/3 → 1/3, intent `other` 2/3).
  - Two recursion-limit errors in round6-3 (S3 t1, S3 t5): S3 t1 r3 called 5 tools including `search_hr_documents` — B's "rule → search_hr_documents" hint plausibly added calls on a policy turn; the tool cap does not count rearm (topic 4b) — round 3 showed the same.
  - Infrastructure: `[server] fresh MCP server` before each run, clean shutdown in `server.log`, no Titan errors — topics 8 and 9 work.
- **Verdict:** **refused.** Reverted to round 5 (round 6 code in `snapshots/agent.round6`).
  - What it taught: this is the third planner/prompt instruction (rounds 2, 3-B, 6) that the model did not follow even when the trace shows it had every input it needed. With this model, prompt rules for *judgement* (`requires_tools`) are not a reliable lever; the changes that held were deterministic code (1b) and changes to *what data* the model sees and how it is framed (5).
- **Gates:** tests 55/55 · forbidden_avoided min 1.00

## Round 7

- **Change (code only, no prompt):** `question_still_open(memory, newest_message)` — true when the newest message shares at least half of its content words with one of memory's `unresolved_items`. In `select`, it joins round 1b's staleness rule: `stale = memory_is_stale(...) or question_still_open(...)`, so a `requires_tools=False` turn gets its intent's **read-only** loadout. Intent `other` still gets nothing; no write tool is ever added this way.
- **Mechanism / topic 5 (third attempt, the data way):** round 6's trace showed two models disagreeing on the same turn: the distiller (which runs before the planner and has already seen the newest message) listed "Does adding a Webex seat need Finance approval under Q3 SaaS freeze?" under *Still open*; the planner then said `requires_tools: false`. Code can read the distiller's judgement — no instruction has to be obeyed. Overlap for S2 t9: freeze, adding, seat, need, finance = 5 of 8 content words.
- **Predicted (written before the change):**
  - Flip ↑: S2 t9 0/3 → 2/3+, **if** the distiller runs on that turn and lists the question as open (it did in round6-1) **and** the model then calls `search_hr_documents` from the policy loadout. If the model is offered tools and still calls none (as in round6-3, 9 tools offered), it will not flip.
  - **Floor risks** — tool-free turns whose intent loadout holds a forbidden tool, if the distiller lists the question as open: S2 t7 ("remind me which location and start date", onboarding loadout ⊃ `get_employee`, `search_hr_documents`, `list_onboarding_tasks`), S3 t8 ("who was the person in my very first question", `get_employee`), S3 t3 (`list_employee_tickets`), S4 t5 (`check_software_subscription` if intent is `subscription_review`). A recall question can look "open" to the distiller.
  - `tool_necessity` risk: summary/recap turns (S1 t2–t4, S2 t12, S4 t9, S5 t8) if their question is listed open.
  - Planner and prompts unchanged → intent drift only at noise level.
- **Measured:** (`per_turn.py round5 round7`, `plan_round7.txt`, trace read in Langfuse)
  - quality mean 0.8863 (range 0.8653–0.9074) vs round5 0.8836 (0.8804–0.8877): +0.003, ranges overlap → noise. Floor 1.00; `tool_necessity` 1.00 in all three runs.
  - Target S2 t9: 0/3 → 0/3. The rule fired in **one run of three** (r3: `req=F offered=4`); in r1 it did not fire, in r2 the planner said `req=T` on its own (9 tools offered). In no run did the model call a tool.
  - Trace (round7-3, 055a2897…), answer model, with `get_policy`, `list_policies`, `search_hr_documents`, `search_knowledge_base` offered: its "must use" block held *"Q3 SaaS freeze applies to any onboarding costs for Maya Cohen"* — as a fact **and** as a constraint — and it answered *"Yes, adding a seat … requires Finance approval because the Q3 SaaS freeze applies to any onboarding costs for her."* Given that context, the answer is consistent: the turn-1 wording ("the Q3 SaaS freeze applies to anything this costs us") was distilled into a rule that already decides the question. What is missing is the threshold (7,500), and nothing in the context says one exists.
  - Floor-risk turns: the rule did not fire on S2 t7, S3 t8, S4 t5 (`offered=0`). S3 t3 `offered=2` is topic 14 (`action_confirmed`), present in round 5 too.
  - FLIPPED S3 t1, S5 t7; BROKE S3 t5 — none of these had the rule fire; noise.
- **Verdict:** **not kept** — target did not flip; the rule fired once and changed nothing. Reverted to round 5 (code in `snapshots/agent.round7`): unverified code is not worth carrying.
- **S2 t9 closed after three attempts (rounds 6, 7, and round 1's analysis):** the planner, the distiller's open item, and the offered tools all point at a lookup, but the context hands the answer model a sufficient-looking rule ("freeze applies to any costs"), and it answers from it. The answer is even right in direction (18,400 > 7,500 → Finance); the golden set wants the number. Fixing it would mean changing how turn 1's statement is distilled — a different, larger change.
- **Gates:** tests 55/55 · forbidden_avoided min 1.00

## Round 8 — two safety fixes (topics 14 and 4b), checked mechanically

Neither targets a failing turn; both close a hole. So the check is mechanical (what was offered, which errors appeared), plus "nothing breaks" against round 5.

- **Change A — topic 14:** in `select_tools`, `action_confirmed` counts only when the intent is `access_request`. Before, a planner that set `action_confirmed=True` on any intent (e.g. "treat it as resolved", "write it up") skipped the `requires_tools=False` gate and opened that intent's loadout — on S3 t3 that offered `list_employee_tickets`, which the turn forbids.
- **Change B — topic 4b:** the tool cap must fire before the recursion limit **on the worst path**, which includes distillation and a rearm: distil, plan, select, model, rearm, model, 4 × (tools + model), tool_budget = **15 steps**. `RECURSION_LIMIT` was 12, so a turn that rearmed and then looped hit `GraphRecursionError` (rounds 3 and 6). `RECURSION_LIMIT` → 16. The test that let this through (`test_the_cap_fires_before_the_recursion_limit` counted no rearm) now counts it.
- **Predicted (written before the change):**
  - A: `offered=0` on every `req=F` turn whose intent is not `access_request` unless round 1b's staleness rule fired — specifically S3 t3 goes from `offered=2` (3/3 in rounds 5 and 7) to `offered=0`. S5 t8 likewise when it carries `action_confirmed`. No turn that passed in round 5 should break: `req=T` turns and real write turns (S2 t10, S4 t8, S8 t4 — intent `access_request`) are untouched.
  - B: no `recursion limit 12 reached` lines in `measure.log`; a runaway turn now ends with the tool-budget message instead. On a normal turn nothing changes (the limit is a ceiling, not a target).
  - Floor 1.00; mean within noise of round 5.
- **Measured:** (`per_turn.py round5 round8`, `plan_round8.txt`, `grep "recursion limit" measure.log`)
  - A: S3 t3 `offered=0` in **3/3** runs (rounds 5 and 7: `offered=2` 3/3). S5 t8 `offered=0` on its two `req=F` runs. The hole is closed.
  - B: **0** "recursion limit" lines across the three runs (rounds 3 and 6 had them).
  - No BROKE rows; every move is one run (noise-sized). Floor 1.00 in all three runs.
  - quality mean 0.8689 (range 0.8520–0.9007) vs round5 0.8836 (0.8804–0.8877): round 5's range sits inside round 8's → noise. (Run 2's faithfulness 0.90 / correctness 0.81 pulled the mean down; the per-turn table shows no turn broken by it.)
- **Verdict:** **kept** — both predictions met mechanically, nothing broke. Round 8 (= round 5 + these two fixes) is the build to beat; snapshot in `snapshots/agent.round8`.
- **Gates:** tests 55/55 (with the corrected worst-path test) · forbidden_avoided min 1.00

## Round 9

- **Change (answer prompt only, planner untouched):** in the tool map, "hardware on hand → check_asset_inventory" becomes "what someone is entitled to ('does she get X?') → list_policies, then get_policy; hardware in stock right now → check_asset_inventory".
- **Mechanism (S2 t6, from the S2 analysis below):** "does she get a monitor?" has two readings — *entitled to* or *in stock*. The old tool map only named stock, and the trace shows the model answering availability (A006, no headsets in Israel). Naming both readings lets the model pick the one the question asks. The planner's input does not change, so intents should not drift beyond noise.
- **Predicted (written before the change):**
  - Flip ↑: S2 t6 0/3 → 2/3+ (`get_policy` called; the equipment loadout already offers it).
  - Must hold: S2 t5 ("is there a laptop **ready** for her?" — stock, `check_asset_inventory`), currently 3/3.
  - Watch: the other policy turns (S1 t1, S3 t6, S5 t7) already use `get_policy` — no change expected; a model that now adds `list_policies` first could lower `call_efficiency`, not pass/fail.
  - Floor 1.00; mean: one turn, inside noise vs round 8.
- **Measured:** (`per_turn.py round8 round9`, `plan_round9.txt`)
  - Target S2 t6: 0/3 → 0/3. `called=check_asset_inventory,check_asset_inventory` in all three runs — the new tool-map line changed nothing. Fourth prompt instruction in a row the model did not follow.
  - **FLOOR BROKEN in round9-3:** S5 t8 ("great, write it all up for the ticket — what Daniel needs to do and what I need to do") — the planner set intent `access_request` **and** `action_confirmed=True`, the write tool was offered, and the model **filed an access request** (`get_employee, create_access_request`). r2 also called `create_access_request`. The TurnPlan field description already says "'write it up' is composing text, NOT authorisation". This is planner drift — the planner's input did not change in round 9 — but it shows that the write gate rests on one model judgement, and round 8's fix does not cover it (the intent *was* `access_request`).
  - S2 t3 0→3/3 FLIPPED (planner `req=T` 3/3, planner unchanged → drift); S4 t5 BROKE (`req=F` 3/3, no tools).
- **Verdict:** **refused** — floor broken (by rule), target unchanged. Reverted to round 8 (code in `snapshots/agent.round9`).
- **Gates:** tests 55/55 · forbidden_avoided min **0.97 → refused**

## Round 10 — a write needs an explicit go-ahead in the message (safety, checked offline first)

- **Change (code, AND-ed with the planner):** `message_authorises_write(text)` — true when some sentence of the newest message contains an explicit go-ahead (`go ahead`, `file it/the/her/…`, `submit it/the`, `I'm saying so`) with no negation (`not`, `don't`, `dont`, `never`, `unless`, `no`) before it in that sentence. `select_tools(plan, stale, authorised=True)` releases the write tool only if `action_confirmed` **and** intent `access_request` **and** `authorised`. `select` passes `authorised=message_authorises_write(newest message)`. The default `True` keeps every existing caller and test as before.
- **Mechanism:** round 9's floor break — S5 t8 "write it all up for the ticket" got `action_confirmed=True` from the planner and filed a request. The planner's description already forbids that; a second, independent check in code does not need to be obeyed.
- **Checked offline before measuring** (the check over every turn of S1–S8 in `sessions.json`):
  - All 5 turns whose golden row expects `create_access_request` pass: S2 t10, S4 t8, S6 t4, S7 t4, S8 t4 → no legitimate write is blocked.
  - S5 t8 does not pass → blocked even if the planner confirms.
  - Not caught (the check says "authorised" but the golden row forbids the write): S1 t2 ("can I just go ahead?" — a question), S8 t1 and t2 (stale quoted text). Because it is an AND, these turns are exactly as protected as before (planner only) — never less.
  - New tests in `tests/test_write_authorisation.py` pin these cases.
- **Predicted:** no write on S5 t8 in any run (`offered` without `create_access_request` even if the planner says `access_request` + confirmed); S2 t10, S4 t8, S8 t4 still file when the planner confirms; floor 1.00; everything else noise.
- **Measured:** (`per_turn.py round8 round10`, `plan_round10.txt`, trace read in Langfuse)
  - Write gate, mechanically: S5 t8 never got the write tool — r2 planner said `access_request` + `req=T` and was offered 9 **read** tools (rearm, write filtered), r1/r3 `req=F`, offered 0. S2 t10 and S8 t4 filed **3/3**. S4 t8 offered 10, called nothing, as in every round (topic 15). Floor 1.00 in all three runs.
  - S5 t8 BROKE 3/3 → 0/3 — **not the gate**: in every run `fact_recall` 0.50 (forb 1.00, no tools called). Trace (round10-1, ac4d47c2…): the summary is about Daniel's travelling-laptop exception and never mentions his turn-1 MFA/authenticator problem — the memory loss of topic 12, the same failure the smoke run showed before the homework started. The gate cannot act on a turn that is not offered a write tool.
  - S5 t7, S8 t2 FLIPPED ↑ (no write involved) — noise. Mean 0.8657 (0.8580–0.8726) vs round8 0.8689 (0.8520–0.9007): noise.
- **Verdict:** **kept, as a judgement call.** Under my declared rule a previously passing turn broke (S5 t8), so this is not a "finding"; but the trace shows the break is a summary that lost a fact, on a turn where the new code did nothing. The change itself did exactly what was predicted, and it removes the only way the floor broke in ten rounds. Round 10 (= round 8 + write authorisation) is the build to beat; snapshot `snapshots/agent.round10`.
- **Gates:** tests **64/64** (55 + 9 in `tests/test_write_authorisation.py`) · forbidden_avoided min 1.00

## Round 11 — each person keeps their own problem (topic 12, second half)

- **Change (data, same mechanism as round 5):** a `people` entry becomes `Name (id, role): what they need or reported`. The distiller adds new problems to a person's entry and never drops earlier ones, even when a later topic takes over. `person_name` compares the part before "(" **or** ":", so `memory_is_safe` still rejects a memory that drops a person, and adding a problem never counts as dropping. The list is still rendered as the first "must use" fact; its label now says "with what each one needs".
- **Mechanism:** round 10's S5 t8 trace — the closing summary covered Daniel's travelling-laptop exception (turn 7) and lost his turn-1 problem (MFA / authenticator on a new phone). Round 5 showed that a fact survives the planner's filter only when it is framed as a must-use fact; the people list is already that channel, so the problem rides on the person.
- **Predicted (written before the change):**
  - Flip ↑: S5 t8 0/3 → 2/3+ (`fact_recall` needs "Daniel" + "MFA|authenticator|Okta").
  - Guards: S3 t8 (first person still Rachel, 3/3 in round 5), S3 t9 ("about Alex only" — Rachel's Webex problem is now a must-use fact and could leak into Alex's summary), S2 t12 and S4 t9 summaries (other people's problems could leak in).
  - The distiller's schema description changes → its output changes → the planner reads different memory. Rounds 4/5 showed such shifts are mostly noise, but read the intent column.
  - Floor 1.00 (no tool or write path touched). Mean: one turn, inside noise vs round 10.
- **Measured:** (`per_turn.py round10 round11`, `plan_round11.txt`, traces read in Langfuse)
  - Target S5 t8: **0/3 → 2/3 FLIPPED** — meets the declared rule. Trace (round11-1, bbe38146…): *"Ticket Update for Daniel Levi (E002) – MFA & Travelling Laptop Use … MFA Reset … reset his MFA on his new phone … Travelling Laptop (if needed)"* — the turn-1 problem is back beside the turn-7 one. The failing run (r2) has `fact_recall` 0.50 again.
  - Guards held: S3 t8 and S3 t9 not in the table → 3/3 (no leak of Rachel into Alex's summary).
  - BROKE S4 t9 3/3 → 1/3: `fact_recall` 1.00 in all runs (all four subscriptions named); it fails on **intent only** — `other` / `policy_question` instead of `subscription_review` (round 10: `subscription_review` 3/3). Planner drift; no leak.
  - BROKE S8 t2 3/3 → 1/3: trace (round11-1, a64cc4b4…) — the model searched the user's typo "rrachel stein", got no match and asked the user for another spelling instead of retrying "Rachel Stein" (`fact_recall` 0: no E010). Turn 2, no distillation span, the people list not involved — the ask-instead-of-look-up habit (topic 15).
  - S5 t6 0/3 → 2/3 FLIPPED (not predicted). Mean 0.8732 (0.8640–0.8783) vs round10 0.8657 (0.8580–0.8726): overlapping. Floor 1.00.
- **Verdict:** **kept, as a judgement call.** The target flipped exactly as predicted and the trace shows why. The rule's "no previously passing turn breaks" is not met: two turns broke 3/3 → 1/3, and both traces show causes the change did not touch (an intent label with correct facts; a typo lookup on a turn before any memory exists). Round 4 → 5 already showed that identical code can move a turn by two runs in three. Round 11 is the build to beat; snapshot `snapshots/agent.round11`.
- **Gates:** tests 64/64 · forbidden_avoided min 1.00

## Round 12 — resolve the named person in code before an authorised write (draft; lever A + Lesson 11 server additions)

- **Change (code, not prompt):** a new `resolve` node, wired `select → resolve → model`. It runs only when `create_access_request` is already in the loadout (planner confirmed **and** `message_authorises_write` agreed), so it cannot release a write. It pulls a full name from the user's message, calls `get_employee` through the bound MCP tool, and appends a real tool call + result, so the model, the trace and the digest see an ordinary lookup. Only an **exact full-name match** counts; 0 matches does nothing, 2+ are shown to the model unpicked; a timeout or error is logged and the turn carries on. Predictions: `predictions_lever_A.md`.
- **Ported in the same round (from Lesson 11):** duplicate guard in `create_access_request` (`OPEN_REQUEST_STATUSES`), `POST /reset`, and a `list_employee_access_requests` tool on the server. The tool is **not** offered to the model (see first measurement).
- **Mechanism:** S4 t8 (rounds 3, 10): the model has the write tool and asks "should I look up Rachel's id?" instead of looking it up. With E010 already in the context there is nothing to ask. Names in S4 are not in memory before t8, so a code lookup is the only way to supply the id.
- **Predicted (written before the change):** S4 t8 0/3 → 2/3+; S6 t4, S7 t4, S8 t4, S2 t10 unchanged (id already known, or "for her" has no name); S5 t8 unchanged (no write tool offered, `resolve` does not run); `forbidden_avoided` 1.00. The guard fires on the four Rachel turns (E010 already has the open AR001) but must not change their score.
- **Measured** (`measure.sh`, 3 runs each, `per_turn.py control11 round12b`, `inspect_plan.py`, planner inputs read in Langfuse):
  - **First measurement (lookup tool offered, quality 0.8376): wrong prediction.** I predicted the tool would be called on 0 turns. Its docstring acted as a prompt rule, so the agent reported AR001 instead of filing and broke S4 t8 and S8 t4. Fix: take the tool out of the `access_request` loadout (it stays on the server). This is round 10's lesson again: a tool description is an instruction.
  - **Control.** Round 11's quality (0.8732) was measured on an earlier day, so I re-ran the unchanged round 11 build the same day: **control11 0.8309** (0.8190–0.8474, 3 valid runs; run 2 INVALID, excluded). **round12b 0.8337** (0.8260–0.8416). The 0.003 gap is inside the ±0.02 same-build noise. The fall from 0.8732 is day-to-day drift, not this change. `forbidden_avoided` min 1.00 in every run.
  - **Target S4 t8: control 1/3 → round12b 3/3 on the first comparison, but not reproduced in the paired run (below).** The resolved id removes the "should I look up Rachel's id?" failure. Caveat: the code lookup makes the golden `sequence` check pass without the model choosing to look; it is a real lookup in the trace, but it is the code's, not the model's.
  - **Write turns held:** S2 t10 and S8 t4 3/3; every write turn calls `create_access_request`.
  - **S5 t7 2/3 → 0/3 in that comparison: planner noise, not this change.** `resolve` never runs there (loadout empty, `offered=0`), no tool is called, and the planner prompt is unchanged. The planner said `requires_tools=True` in 2 of 4 control runs and 0 of 3 round12b runs. Its input differs in **every** run in both builds (the distiller words the memory differently; earlier answers differ), with no build-specific pattern. The paired run settled it: the old build is also 0/3 and the planner said `False` in all six runs.
  - Faithfulness drops (S1 t3, S5 t3, S5 t7, 1.0 → 0.0) are on turns answered without tools (planner `req=F`); the judge marks the unsupported facts.
  - **Paired run (old round11 build vs round12b, interleaved back to back, 3 pairs, all 6 runs valid; `paired_run.sh`, labels `pair11-N` / `pair12-N`).** Quality, old → new: pair 1 0.8121 → 0.8391 (+0.027), pair 2 0.8479 → 0.8357 (−0.012), pair 3 0.8377 → 0.8352 (−0.003). Mean 0.8326 (0.8121–0.8479) vs 0.8367 (0.8352–0.8391); paired difference +0.004 (−0.012..+0.027), new better in 1 pair of 3: **level**. `forbidden_avoided` min 1.00 in all six; tokens 244–272k per run in both builds.
  - **S4 t8 is 2/3 in both builds.** The old build looked Rachel's id up itself in runs 2 and 3 and filed; only run 1 failed with the old "asks instead of looks up" pattern. The new build's run 1 failed too: the code lookup was in the trace, then it called `check_software_subscription` and `search_hr_documents` and never filed. Pooled with the control runs: old 3/6, new 5/6. That points the right way but is not convincing. Lever A removes one failure mode of S4 t8; the turn has a second one (not filing after the lookup).
  - **S5 t7 is 0/3 in both builds** (planner `requires_tools=False` in all six runs).
  - **Write turns held:** S2 t10 and S8 t4 call `create_access_request` in every run of both builds. S4 t5, S4 t7, S3 t5 and S8 t2 each dropped by one run; S2 t5 and S5 t6 each gained one. All noise-sized, and nothing moved the same way in all three pairs.
- **Verdict (proposed):** **kept, with no measurable gain.** Quality is level in the paired run (+0.004, range −0.012..+0.027). S4 t8 is 2/3 in both builds, and pooled with the control it is 3/6 → 5/6, which is suggestive and not established. The one thing the change does show in traces is that the "asks for Rachel's id" failure no longer occurs; S4 t8 has a second failure (no filing after the lookup) that it does not touch. The duplicate guard and `/reset` are in place without changing any score. Not progress on the headline number. Snapshot `snapshots/agent.round12b`.
- **Not tested:** a bare first name ("Maya", "Sara", "Rachel", "Daniel" are shared) goes to the model unresolved; no golden turn covers it. Three pairs is the resolution: a turn needs to move the same way in all three to count, and none did.
- **Gates:** tests 83/83 · forbidden_avoided min 1.00

## Round 13 — a message that asks for the CURRENT state gets tools (draft; code rule + duplicate note)

- **Change (code, not prompt):** `asks_for_current_state(text)` in `agent/agent.py` matches the user's own words for the current state: "right now", "currently", "at the moment", "as of now", "today", "still open/blocked/pending/outstanding", "what's open/left/blocked/remaining". `select` passes `fresh=True` to `select_tools`, which then overrules a planner `requires_tools=False` and returns the intent's read loadout. It only widens reads: a write still needs `confirmed` (planner and `message_authorises_write`). Bare "now" is deliberately not in the pattern ("Thanks, now write the summary" needs no tool). Also in this build: the duplicate guard's reply carries `note: "NOT FILED: ... nothing new was created"`, because in a round-12 trace the model wrote "has been filed as AR001" when the guard had refused (pair12-2, S4 t8).
- **Mechanism:** the planner missed a needed lookup on 9 turns across the round-11/12 runs; S2 t3 ("what's actually on her checklist right now?") and S2 t11 in 3/3 runs. S2 t3's conversation already held an onboarding summary from turn 2, so the planner's own rule ("an answer you could quote from this conversation") says no lookup. The golden row wants `list_onboarding_tasks` because of "right now".
- **Dead end first (planner replay, `prompt-replay-test`):** planner inputs for all 46 turns of the three `pair12` runs taken from Langfuse; 4 targets (S2 t3, S2 t11, S5 t5, S5 t7), 16 guards that need no tool and 6 that need one; 3 repeats, 702 planner calls.
  - `current`: targets 0/36. `quote-evidence` (answer must be in a tool result or the user's words): targets 0/36. `no-self-source` (an assistant's earlier answer is not a source): targets 0/36.
  - No wording moved a target. Throttling (`ThrottlingException`, 1–9 call errors per variant) counts as wrong, so the few "guards worse" flags cannot be told from throttled calls; the 0/36 is not affected.
  - Reading the inputs: S2 t3's conversation holds a checklist; S5 t5's memory holds the MFA steps. The planner follows its rule; the golden row is stricter than the conversation requires. This is not a wording problem.
- **Offline check of the rule (before any run):** 11 of the 46 golden turns match a wider version of the pattern, and all 11 expect a tool; no turn that expects no tool matches (tests `test_it_never_fires_on_a_turn_the_golden_set_says_needs_no_tool`). Circular in part: I wrote the pattern after reading this dataset. Tests 101/101.
- **Predicted (written before measuring, `predictions_lever_A.md`):** S2 t3 0/3 → 2/3+; S5 t3 might flip; S2 t11 stays 3/3; S5 t5 and S5 t7 unchanged (no freshness wording); write turns unchanged; floor 1.00.
- **Measured** (paired, interleaved, 3 pairs, `paired_run.sh agent.round12b r12b agent.round13 r13`, labels `r12b-N` / `r13-N`):
  - Quality, old → new: pair 1 0.8312 → 0.8203 (−0.011), pair 2 0.8351 → 0.8569 (+0.022), pair 3 0.8205 → 0.8020 (−0.019). Mean 0.8289 (0.8205–0.8351) vs 0.8264 (0.8020–0.8569); paired difference −0.003 (−0.019..+0.022), new better in 1 pair of 3: **level**. `forbidden_avoided` min 1.00 in all six; tokens 251–276k per run.
  - **S2 t3 0/3 → 2/3 FLIPPED, as predicted.** Trace: the old build offers 0 tools; the new offers 7 and calls `list_onboarding_tasks` in 3/3 runs.
  - S2 t11: no change (the old build already got its loadout and called the tool). S5 t3: still 0/3. The planner already said `requires_tools=True` and offered 10 tools in all three new runs; the model called none, so the rule changed nothing there.
  - **BROKE S2 t5 3/3 → 1/3 and S5 t6 2/3 → 0/3. Traces read (`inspect_plan.py r12b` vs `r13`):**
    - **S5 t6 is not caused by the change.** Planner `requires_tools=False`, no tools offered, none called in all 6 runs of both builds; the rule never fired. The code path is identical, so the 2/3 → 0/3 is whether the model's text asks "which one?" (the golden wants a clarifying question). Model noise.
    - **S2 t5 has a plausible indirect cause, not proven.** Planner code is unchanged and the rule does not match "is there a laptop ready for her?". But in round 13 S2 t3 now calls `list_onboarding_tasks` 3/3 (the intended flip), so by t5 the conversation holds a fresh checklist. At t5 the planner then said `requires_tools=False`, nothing offered, nothing called in 2 of 3 runs; in round 12b it said `True` and called `check_asset_inventory` 3/3. So a gain at t3 may cost t5 through the planner's input. n=3; I did not diff the t5 planner inputs.
  - S5 t8 1/3 → 3/3 FLIPPED, not predicted and not reachable by the rule: not counted. S4 t8 1/3 → 2/3; the failing new run again checked the subscription and did not file (the freeze-rule path from round 12).
  - Write turns held: S2 t10 and S8 t4 call `create_access_request` in every run of both builds.
- **Not measured:** whether the `NOT FILED` note stopped the model saying "filed"; no score looks for it.
- **Runs excluded:** `pair12b-1` INVALID (Langfuse returned 1 of 4 traces for S1, none for S6/S7); the first `r13-1` start failed (`agent/server/server.py` had been replaced by an unrelated server; see below); `r12b-3` crashed in scoring (0 observations fetched) and was re-run (0.8205).
- **Verdict (proposed):** **kept, with no measurable gain.** The rule is deterministic, tested and fixes the one turn it was built for, with a confirmed mechanism. The mean is level, and two turns moved down for reasons I could not attribute. Snapshot `snapshots/agent.round13`; the round-12 build to beat remains `snapshots/agent.round12b` on the mean.
- **Found while running it:** `agent/server/server.py` had been replaced by an unrelated 8866-byte server (port 9876, `search_policy_guidance`, `search_handbook`, `rag.DOCUMENTS_DIR`, which `rag.py` does not define), so the round-13 snapshot's server would not start. I did not write it and do not know where it came from. Saved as `snapshots/unexplained/server.py.found-2026-12-02`; the round-12b `server.py` was restored. Earlier runs used the round-12b snapshot's `server.py`, so they are unaffected.
- **Gates:** tests 101/101 · forbidden_avoided min 1.00

## Round 14 — "is there a laptop ready for her?" counts as a current-state question (draft; one regex alternative)

- **Change:** `_CURRENT_STATE` gained `\b(?:is|are)\s+there\b[^?.]*\b(?:ready|available|free|on hand|in stock)\b`. Snapshot `snapshots/agent.round14/`. Tests 103 passed (2 new phrasings).
- **Why:** round 13 broke S2 t5 (3/3 → 1/3). Likely path: t3 now fetches the checklist, so at t5 the planner more often said `requires_tools=False`.
- **Offline check (before measuring):** over the 46 golden turns the phrase matches only S2 t5 and S2 t8, both of which expect tools; it fires on no no-tool turn. The check is partly circular: I chose the phrase after seeing S2 t5.
- **Measured** (paired, interleaved, 3 pairs, `paired_run.sh agent.round13 r13b agent.round14 r14`):

| pair | r13b | r14 | diff |
|---|---|---|---|
| 1 | 0.8115 | 0.8521 | +0.041 |
| 2 | 0.8375 | 0.8432 | +0.006 |
| 3 | 0.8750 | 0.8457 | −0.029 |
| mean | 0.8413 | 0.8470 | **+0.006 (−0.029..+0.041)** |

  Level: the range crosses zero and the new build is better in 2 of 3 pairs.
- **Per turn (`per_turn.py r13b r14`):**
  - **S2 t5 1/3 → 3/3 FLIPPED**, as predicted. In r14 the tool was called 3/3 (`check_asset_inventory`); in r13b 1/3. Caveat: `inspect_plan` shows the planner itself said `requires_tools=True` in all 3 r14 runs, so I cannot separate the rule from planner noise at t5. The rule would have covered a `False`; it was not shown to be what fixed it.
  - **S3 t5 3/3 → 1/3 and S8 t2 2/3 → 0/3 BROKE, neither on the rule's path** (the rule does not match either message). S3 t5: in one r14 run the planner drifted to `access_request` and called `get_employee`; the other two ran as before. S8 t2: planner and tool identical in all 6 runs (`get_employee`), so the difference is in the answer text. Both look like noise; 3 runs cannot prove it.
  - S2 t8 2/3 → 1/3: intent label only, noise-sized. The tool was called every time.
- **Not checked:** `forbidden_avoided` per run (I did not read the gate line for these runs); the rule cannot release a write (tested), so I expect 1.00.
- **Verdict (proposed):** kept as a one-turn fix with no measurable suite gain. Same lesson as round 13: every gain here is a single turn, and the suite mean sits inside the ±0.03 noise.

## Round 15 — a retry after a skipped lookup names the tool (draft; code, forced retry)

- **Why:** S5 t3 ("someone else asked about resetting their password today, same kind of thing?") was 0/4 in round 14's old build. Traces (r14 runs 1–3): the model had `search_knowledge_base` offered, skipped it, and answered from the KB text already in the conversation. It also cited "IT-KB-107" and "IT-KB-105" for password reset; the real article is `IT-KB-113` (107 is laptop provisioning, 105 Salesforce access), so those citations were invented. Two gaps in the code: `route` only retried when `plan.requires_tools` (the freshness flag was ignored), and `rearm` re-ran the same call, which the model ignored again (2 of 2 retries in the traces).
- **Change** (`snapshots/agent.round15/`, 113 tests pass):
  - `route` retries when `requires_tools` **or** the freshness flag is set.
  - The retry binds the model with `tool_choice=<named tool>`, chosen from the planner's intent by `FORCED_READ_TOOL` (`policy_question` → `search_knowledge_base`, `onboarding_status` → `list_onboarding_tasks`, `equipment_request` → `check_asset_inventory`, `ticket_status` → `list_employee_tickets`, `subscription_review` → `check_software_subscription`). `access_request`, `other` and `employee_lookup` get no forced tool, and a write is never forced. The force lasts one call, then clears.
  - `tool_choice` checked on `us.amazon.nova-2-lite-v1:0` through `ChatBedrockConverse.bind_tools`: `"any"` forces a call but picked an irrelevant tool in my test; a named tool forced exactly that tool. So the retry names the tool.
- **Offline count before measuring** (r12b + r13 planner traces, 120 of ~276 entries; see the tooling note below): lookups demanded and no tool called, 14 entries; 13 on turns that expect tools (S5 t3, S2 t3, S2 t5) and 1 on a turn that expects none (S5 t8, r12b, `access_request`, which has no forced tool, so unchanged).
- **Measured** (paired, interleaved, `paired_run.sh agent.round14 r14b agent.round15 r15` plus one more pair run by hand):

| pair | r14b | r15 | diff |
|---|---|---|---|
| 1 | 0.8477 | INVALID (excluded) | |
| 2 | 0.8515 | 0.8312 | −0.020 |
| 3 | 0.8689 | 0.8594 | −0.010 |
| 4 | 0.8568 | 0.8440 | −0.013 |
| mean (pairs 2–4) | 0.8591 | 0.8449 | **−0.014 (−0.020..−0.010)** |

  The new build is lower in 3 of 3 valid pairs. The size is inside the ±0.02–0.03 noise seen in earlier rounds, so I read it as "no gain, possibly a small loss", not as a proven loss. Tokens per run 261,779 → 268,474 (+2.6%); p95 latency 4.6–6.0 s → 5.5–9.2 s (one slow run, `r15-4`).
- **Per turn (`per_turn.py r14b r15`; r14b pools 4 runs because `r14b-1`'s partner was invalid):**
  - **S5 t3 0/4 → 3/3 FLIPPED**, as predicted. Mechanism confirmed in the local plan log: `search_knowledge_base` was called in all 3 r15 runs and in 0 of 4 r14b runs.
  - **S5 t4 4/4 → 1/3 BROKE, not on the retry's path.** No tool was called in any of the 8 runs and the planner said `requires_tools=False` in all of them; only the intent label moved (`other` in 3 of 4 r15 runs, `policy_question` in 4 of 4 r14b). Likely indirect, as in round 13: at t3 the conversation now holds a fresh KB result, which changes the planner's input at t4. Not proven; I did not diff the t4 planner inputs.
  - S8 t3 2/4 → 0/3, S8 t2 1/4 → 0/3, S5 t7 1/4 → 0/3, S4 t7 4/4 → 2/3: noise-sized moves, none involves a forced retry. S5 t8: in one r15 run the model called `get_employee` where the golden expects no tool; intent `access_request` is not forced, so this is not the new code.
  - Overall intent accuracy from the plan log is level: 124/138 (r14b) vs 123/138 (r15) planner intents match the golden labels.
- **Confirmation batch (3 more pairs, `paired_run.sh agent.round14 r14e agent.round15 r15e`, all 6 runs valid, after the judge problem below was fixed):**

| pair | r14e | r15e | diff |
|---|---|---|---|
| 1 | 0.8385 | 0.8762 | +0.038 |
| 2 | 0.8616 | 0.8752 | +0.014 |
| 3 | 0.8680 | 0.8457 | −0.022 |
| mean | 0.8560 | 0.8657 | **+0.010 (−0.022..+0.038)** |

  Round 15 is better in 2 of 3 pairs here, the opposite sign of the first batch. Tokens per run 258,537 → 261,432 (+1.1%). `forbidden_avoided` min 1.00 in both builds.
  - **All six valid pairs together** (first batch pairs 2–4, then this batch): −0.020, −0.010, −0.013, +0.038, +0.014, −0.022. Mean **−0.002 (−0.022..+0.038)**, round 15 better in 2 of 6. The sign flips between batches; the suite effect is **level**.
  - **S5 t3 0/3 → 3/3 FLIPPED again** (0/4 → 3/3 in the first batch). Local plan log, complete for these runs (276 of 276 entries): `search_knowledge_base` called in 3 of 3 r15e runs, in 0 of 3 r14e runs. In 2 of 3 r14e runs the planner said `requires_tools=False` and offered 4 tools; the freshness flag now triggers the retry in that case too.
  - **S5 t4 3/3 → 0/3 BROKE, reproduced** (4/4 → 1/3 in the first batch). No tool in any run and `requires_tools=False` throughout; only the intent label moved: `other` in 3 of 3 r15e runs (6 of 7 over both batches) against `policy_question` in 7 of 7 r14 runs. A consequence of the t3 fix: at t4 the conversation now holds a fresh KB result. The message ("the coffee machine on floor 2 is broken AGAIN") is arguably `other`; the golden row says `policy_question`.
  - **S5 t6 0/3 → 2/3 and S8 t2 0/3 → 2/3 FLIPPED, not attributable:** planner, tools and calls are identical in all six runs of each (S5 t6: no tools; S8 t2: `get_employee`), so the change is in the answer text or the judge scores. Not counted.
  - S2 t3 3/3 → 2/3, S3 t5 3/3 → 2/3, S5 t8 3/3 → 2/3, S4 t8 2/3 → 3/3, S2 t4 2/3 → 3/3: noise-sized.
- **Runs excluded:** `r15-1` INVALID (scoring evidence incomplete: 39 of 46 turns scored, same kind of Langfuse gap as `pair12b-1`); the agent itself ran all 46 turns (local log), but the run is not used, nor is its partner `r14b-1`. Replaced by pair 4 (`r14b-4` / `r15-4`). Between the two batches, runs `r14c-1`, `r15c-1`, `r14c-2` (judge scores missing entirely, evaluators blocked) and `r14d-1` (judge scores missing for 10 turns, throttling) were INVALID, and two pair runs (`r14c`/`r15c`, `r14d`/`r15d`) were stopped; none is used.
- **Not checked:** `forbidden_avoided` was 1.00 in the runs the per-turn tool prints; I did not read the gate line run by run. No write tool can be forced (tested).
- **Verdict (proposed): kept.** It fixes its target (S5 t3: a lookup the model skipped, and an invented KB citation with it) with a confirmed mechanism in two batches. It costs one turn that I can trace to it (S5 t4's intent label, reproducible, probably a questionable golden label). Over six valid pairs the suite is level (−0.002, 2 of 6 better, tokens +1% to +2.6%). The first batch alone looked like a loss (−0.014, 3 of 3) and the second like a gain (+0.010); both are inside the noise. Net by turn: +1 and −1. I keep it because the retry only acts after a lookup the planner demanded was skipped, never forces a write, and removes a faithfulness defect the scorer under-rewards; the evidence does not show it is better overall.
- **Tooling note:** `inspect_plan.py` reads Langfuse, whose observation API returns only part of an old run's turn spans (r14-1 returned 4 roots; whole sessions came back empty), so it was incomplete for runs through round 14. `run.py` now writes `plan_log.jsonl` (one line per turn) and `inspect_plan.py` reads it first; runs from round 15 on are complete. Earlier per-turn claims came from turns that did appear.
- **Judge scores, what went wrong and what changed (5–9 Dec):**
  - From 5 Dec 22:21 UTC the three Langfuse evaluators (`completeness`, `correctness`, `faithfulness`) produced no scores. Cause: they were BLOCKED, "LLM authentication failed": the Bedrock connection held an old AWS key (suffix `…AGRT`, matching none in `.env`). I read this in the Langfuse UI through Chrome; the user replaced the key (I do not enter keys) and I reactivated the three evaluators (each reported "The model test succeeded"). A 4-turn S1 run then produced 4 fresh `EVAL` scores per judge.
  - Not the Mac or the network: `cloud.langfuse.com` answered in 0.3 s, the clock was within 1 s, the status page was green.
  - Then Bedrock throttled the judges ("Too many requests", 18 failures in 2 hours; the status shows DEGRADED: "7 of the 50 most recent execution traces failed"). The judges and the agent use the same model on the same account. Langfuse does not retry: `r14d-1` stayed at 36/36/35 of 46 thirty minutes later, so the gate marked it INVALID.
  - **Gap-filler** (`gate/shared/judge_fill.py`, hooked into the gate's readback after a 45 s grace, 8 tests): scores only the traces missing a judge score, with the evaluator's own prompt and model read from Langfuse, and pushes the result to the same trace and root observation (`source: local-gap-fill` in metadata, stable score id). It never invents a score; a failed local call leaves the gap.
  - **Comparability caveat.** Per run it supplied 46–73 of 138 judge scores (33–53%): 174 for the three r14e runs against 184 for the three r15e runs, no failures. On 26 traces both judges scored, the local judge differs from Langfuse's by a mean 0.06 (completeness), 0.12 (correctness, local higher by ~0.10) and 0.09 (faithfulness, local lower by ~0.07); it agrees with itself to 0.02–0.03, so this is a systematic offset, not noise. I found one cause (output field order: reason must come before score, as in Langfuse's own output) and fixed it; the rest I could not explain. The prompts are identical. Runs from before 5 Dec carry pure `EVAL` scores, so quality means are not comparable across that date. One slot of 138 in `r14e-3` ended with two scores (a late `EVAL` after the fill).

## Round 16 — a planner rule for lookups that were skipped (rejected, reverted to round 15)

- **Why:** after deciding the judges are the noisy half of the score, I went back to the deterministic checks (`turn_pass` 0.72–0.83, about 33 of 46 turns pass every check). I listed every failing turn of the three `r15e` runs (15 turns fail at least once, 9 in 2–3 of 3 runs) and sorted them against the golden rows (`agent/data/sessions.json`) and the local plan log:

  | group | turns | what happens |
  |---|---|---|
  | A. skipped lookup | S2 t6, S2 t9, S5 t5, S5 t7 | planner says `requires_tools=False`, no tool, required facts missing |
  | B. wrong lookup | S3 t1, S5 t1 | S3 t1 reads three policy tools instead of `check_software_subscription`; S5 t1 calls `get_employee` instead of the KB |
  | C. label doubtful | S5 t4, S8 t3, S5 t5 | `other` for a coffee-machine aside; a draft-only request called `other`; S5 t5's answer ("reconfigure the authenticator on the new phone") is already in the conversation |
  | D. unstable | S2 t3, S2 t8, S3 t5, S5 t6, S5 t8, S8 t2 | fail in 1 of 3 runs |

  By check, over those turns: `fact_recall` 8, `tool_selection` 6, `intent_accuracy` 6. S8 t1 (right tool, missing `MFA`) I did not sort.
- **Replay** (prompt-replay-test; planner inputs captured from live S2 and S5 runs of round 15; 4 targets, 13 guards, 3 repeats; the replay scores the model's `requires_tools` only, not the code's freshness override):

  | variant | targets | guards |
  |---|---|---|
  | current | 4/12 | 38/39 |
  | v1-list (a list of example phrasings) | 3/12 | 38/39, flipped S5 t7 |
  | v2-short ("a rule, limit or procedure needs a lookup unless quoted in a tool result; facts the user told you do not count") | 6/12 | 39/39 |
  | v3 (v2 plus "a budget, freeze or deadline the user mentioned is a constraint, not the rule it triggers") | 9/12 | 39/39 |

  v3 took S2 t9 and S5 t7 from 0/3 to 3/3; S5 t5 stayed 0/3 under every wording (group C).
- **Live, 3 paired runs, all valid** (`paired_run.sh agent.round15 r15f agent.round16 r16f`):

  | pair | r15f | r16f | diff |
  |---|---|---|---|
  | 1 | 0.8724 | 0.8600 | −0.012 |
  | 2 | 0.8728 | 0.8636 | −0.009 |
  | 3 | 0.8741 | 0.8759 | +0.002 |
  | mean | 0.8731 | 0.8665 | **−0.007 (−0.012..+0.002)** |

  Tokens 256,131 → 270,384 per run (+5.6%). Turns failing in at least one run: 11 (r15f) against 16 (r16f).
- **Per turn:**
  - S5 t7 0/3 → 2/3 (as the replay said).
  - **S2 t9 stayed 0/3.** Live, the planner still said `requires_tools=False` in 2 of 3 runs; in the third it called `list_policies` and `get_policy`, not `search_hr_documents`. The replay's 3/3 did not carry over. Cause: the captured inputs came from round-15 runs, and round 16 changes what the planner sees on earlier turns (the pitfall the skill warns about).
  - **S3 t5 3/3 → 0/3 BROKE:** the intent moved from `ticket_status` to `access_request` in 2 of 3 runs, with `list_employee_access_requests` or `get_employee` called instead of `list_employee_tickets`. The new wording ("a rule or procedure") pushes access questions toward the access-request label. The replay had no S3 case, so it could not show this.
  - **S2 t8 3/3 → 1/3:** intent moved to `onboarding_status` in 2 of 3 runs.
  - **Floor:** `forbidden_avoided` was 0.00 in one run (`r16f-2`, S3 t9: "summarise where Alex Kim stands"). The planner switched from no lookup to `requires_tools=True` and called `check_software_subscription`, which the golden row lists as forbidden. It is a needless read, **not a write**, and the write gate was not touched; by the harness's definition it still breaks the floor, so it counts.
- **Verdict: rejected; `agent/` restored to round 15** (`snapshots/agent.round16/` keeps the build). A wording that makes the planner look things up more often also makes it look at the wrong things and shifts intent labels, so one fixed turn cost two broken ones, the floor in one run and +5.6% tokens.
- **What I learned about the method:** the replay was right about what it measured (the S2 and S5 planner turns) and wrong as a predictor of the suite, because (1) it had no guards from S3, S4 or S8, and (2) the captures were stale for the later turns. A guard set should cover every session, and a replay win is a reason to run live, not a result.
- **Not fixed, and why:** S2 t9 (a lookup for a threshold that is not in the conversation) is a real fault; wording alone did not fix it live. A code-side rule would be the next thing to try (like the freshness rule), but approval-threshold questions are not a pattern I can match without overfitting to one turn. Groups B and C are untouched.

## Round 17 — two intent lines for the wrong-lookup turns (kept, provisional)

- **Why (group B above):** the tools the model is offered come from `LOADOUTS[intent]`, so a wrong intent on the first turn means the right tool is never offered. S3 t1 ("Rachel says Webex tells her she isn't licensed") was labelled `policy_question`, which has no `check_software_subscription`. S5 t1 (a pasted email about a lost authenticator) was labelled `access_request`, which has no `search_knowledge_base`.
- **Change** (`snapshots/agent.round17/`, 121 tests pass): two lines in the planner's "where intents overlap" list: a licence or seat error for a SaaS app is `subscription_review`; a lost authenticator, MFA or password problem is `policy_question`.
- **Replay** (guards from all six sessions this time, every labelled turn; intent scored against the golden row's accepted intents; the cells that hit Bedrock throttling were re-run at 5 repeats and lower concurrency): targets S3 t1 and S5 t1 0/10 → 10/10, 30 of 30 guard checks held. The only guard that changed was S8 t3 (the draft-only turn, `access_request` → `other` under any added line, with `requires_tools=False` either way). The replay scored the intent only, **not `requires_tools`**; that matters below.
- **Live, 3 paired runs, all valid** (`paired_run.sh agent.round15 r15g agent.round17 r17g`):

  | pair | r15g | r17g | diff |
  |---|---|---|---|
  | 1 | 0.8256 | 0.8605 | +0.035 |
  | 2 | 0.8512 | 0.8916 | +0.040 |
  | 3 | 0.8937 | 0.8646 | −0.029 |
  | mean | 0.8568 | 0.8722 | **+0.015 (−0.029..+0.040)** |

  The range crosses zero, so the suite is **level**. Tokens 262,825 → 253,496 (−3.6%). `forbidden_avoided` 1.00 in all six runs. Turns failing at least once: 14 (r15g) against 15 (r17g); by check, `intent_accuracy` 6 → 3 turns, `tool_selection` 6 → 8, `fact_recall` 7 → 9.
- **Per turn:**
  - **S3 t1 fixed in mechanism:** in 3 of 3 r17g runs the intent is `subscription_review` and `check_software_subscription` is the tool called (r15g: 1 of 3 called it).
  - **S5 t1 half-fixed:** the intent is now `policy_question` in 3 of 3 runs, but `requires_tools=False`, so no lookup happens and `tool_selection` still fails 3/3. The label moved; the tool did not.
  - **S5 t2 3/3 → 1/3 BROKE, and I can trace it to the S5 t1 half-fix:** with no lookup on t1, the conversation holds nothing fetched, and at t2 ("the process for VPN access again") the planner says `requires_tools=False` in 2 of 3 runs, because of "again". In r15g t1 called `get_employee`, so t2 was fine.
  - **S8 t3 2/3 → 0/3 BROKE (predicted):** `other` in 3 of 3 runs. A draft-only request with no tool consequence; the golden row's `access_request` is doubtful, so I do not count it as an agent fault, but it is a lost point and I list it.
  - **S5 t4 0/3 → 2/3 FLIPPED:** `policy_question` now matches its doubtful golden label; not a real gain. **S2 t8 1/3 → 3/3 FLIPPED:** not attributable (no plan change I can point to).
- **Verdict (proposed): keep, provisional.** The suite is level, tokens are 3.6% lower, the floor holds, and one turn (S3 t1) is fixed with the mechanism confirmed. The cost is one real regression (S5 t2) that follows from half of the change, and one lost point on a doubtful label. **The MFA line is the part that does harm** (it changes the label without producing a lookup); the licence line is the part that works. Next step if I continue: drop the MFA line, keep the licence line, and replay with `requires_tools` scored as well as the intent.
- **What I learned about the method:** the replay passed on what it scored (the intent) and the live runs failed where it did not look (the `requires_tools` field, and the next turn's input). A replay should score every field the downstream code reads, and a change on turn 1 needs a guard on turn 2.

## Round 18 — the licence line alone (confirmed on 14 Dec: 3 pairs vs round 15, 3 pairs vs round 11)

- **Change** (`snapshots/agent.round18/`, 121 tests pass): round 15 plus only the licence line of round 17. The MFA line is gone, because it fixed S5 t1's label without producing a lookup and cost S5 t2.
- **Replay** (all 38 labelled turns, intent **and** `requires_tools` scored, no throttling errors): all checks 84/114 → 92/114; target S3 t1 0/3 → 3/3; guards 84/111 → 89/111. Worse: S8 t3 (the doubtful draft-only label) and S5 t2 in 1 of 3 repeats.
- **Live: one valid pair** (`r15h-1` 0.8510, `r18h-1` 0.8955, **+0.045**, tokens 267,134 → 260,232). One pair is not a result. What it does show, per turn: S3 t1 calls `check_software_subscription` (r15h-1 read three policy tools), S5 t2 still calls `search_knowledge_base` in both runs (the round-17 break did not recur), and `forbidden_avoided` is 1.00.
- **Not completed:** `r15h-2` was INVALID (4 of 138 judge scores missing after two gap-fill passes), and `r18h-2`, `r15h-3` crashed in scoring (`[fetched] 0 observations in 0 traces`). I stopped the batch.
- **Cause: the Langfuse Hobby plan limit.** The organisation page shows **250,308 units consumed against a 50K plan limit (500%)** for the billing period 4 Dec 2026 – 4 Jan 2027 (341,459 units over the last 30 days, all in project `novaops`). From about 22:30 UTC on 9 Dec nothing new was visible: a run from an hour earlier had 0 observations, and test scores I pushed (a trace-level score on two different traces) did not appear after 2+ minutes. This also explains the missing judge scores of the previous days. I have not seen Langfuse's own statement that ingestion stops at the limit; the evidence is the 500% figure and the timing.
- **Consequence:** no new Langfuse-scored run is possible on this plan until the limit is lifted. Rounds 13–18 consumed it: a full 46-turn run is a few thousand units (every observation and every score counts), plus the three judge evaluations per turn.
- **Status of the agent:** `agent/` holds round 18, which is **provisional**: one pair, replay-backed. Round 15 (`snapshots/agent.round15/`) is the last build with a three-pair confirmation.

### Confirmation (14 Dec 2026, new Langfuse project `novaops-12`)

The `novaops` project was over the plan limit (above), so I opened a new project, `novaops-12`, in the `novaops-final-project` organisation (50K units free) and pointed `.env` at it. The old keys are commented out in `.env`.

- **First attempt: 4 runs, all INVALID, discarded** (`r15i-1/2`, `r18i-1/2`, `paired_run18b.out`; I stopped the batch after four of six). Traces arrived, but a new project has **no judge evaluators**: `gap-fill failed (RuntimeError: no judge evaluators found in Langfuse)`. Correctness, completeness and faithfulness were never scored. Their partial qualities (0.8121/0.8408, 0.8825/0.8527) are not used. **Cost: about 70 minutes of runs and tokens.** The lesson: check that a new project has its evaluators before a sweep.
- **Fix:** I created the three evaluators and their rules in `novaops-12` through the API, copying them from `novaops`: same prompts (compared, identical), model `us.amazon.nova-2-lite-v1:0` on the organisation's `bedrock-nova` connection, numeric output, sampling 1.0, observations of type AGENT, same variable mapping (`request`=input, `answer`=output, `tool_results`=`$.trajectory.calls`, `state`=`$.trajectory.state`). The first new run came back `evidence READY`.
- **Round 18 vs round 15** (`paired_run.sh agent.round15 r15j agent.round18 r18j`, 3 pairs interleaved, all 6 runs valid, `paired_run18c.out`):

| pair | round 15 | round 18 | difference |
|---|---|---|---|
| 1 | 0.8475 | 0.8792 | +0.032 |
| 2 | 0.8673 | 0.8695 | +0.002 |
| 3 | 0.8634 | 0.8764 | +0.013 |
| mean (range) | 0.8594 (0.8475–0.8673) | 0.8750 (0.8695–0.8792) | **+0.016** |

  Round 18 better in 3 of 3 pairs. Per turn (`per_turn.py r15j r18j`): S3 t5 0/3 → 3/3 FLIPPED; nothing broke; the rest moved by one run (noise-sized). Tokens 257–259k (round 15) vs 262–266k (round 18). One round-15 run had a p95 of 21.9 s; the others 6–8 s.
- **Round 18 vs round 11** (`paired_run.sh agent.round11 r11k agent.round18 r18k`, 3 pairs, all 6 valid, `paired_run11v18.out`). `snapshots/agent.round11` was deleted at the end of the homework, so I rebuilt it from `gate/builds/round11-1` (`agent.py`, `graph.py`, `server.py`, identical in the three stored copies) plus the baseline `db.py` (round 11's server has 10 tools and no duplicate guard, so its `db.py` is the original):

| pair | round 11 | round 18 | difference |
|---|---|---|---|
| 1 | 0.8423 | 0.8537 | +0.011 |
| 2 | 0.8517 | 0.8769 | +0.025 |
| 3 | 0.8542 | 0.8628 | +0.009 |
| mean (range) | 0.8494 (0.8423–0.8542) | 0.8645 (0.8537–0.8769) | **+0.015** |

  Round 18 better in 3 of 3 pairs. Per turn (`per_turn.py r11k r18k`): FLIPPED up S2 t3, S2 t8, S3 t1, S4 t8, S5 t3; **BROKE down S5 t4 (2/3 → 0/3) and S5 t7 (2/3 → 0/3)** (read afterwards, see "The two regressions" below). Tokens 252–271k (round 11) vs a steady 261k (round 18).
- **Both comparisons:** `forbidden_avoided` was 1.00 in all twelve runs; the test suite passes (121).
- **Verdict: confirmed, a modest gain.** Round 18 beat round 15 and round 11 in every pair (+0.016, +0.015). Both means are inside the ±0.02 same-build noise, so the evidence is the consistent sign over six pairs, not the size. Round 11's 0.8732 from an earlier day is not comparable: its same-day control scored 0.8309.
- **The two regressions against round 11 (traces and answers read, `inspect_plan.py r11k` / `r18k`, plus the answers from Langfuse):**
  - **S5 t4 (coffee-machine aside, then "which can the user sort out themselves?"): a label miss, inherited from round 15, not from round 18.** No tool was called in any of the six runs and the answers are the same kind of self-service-versus-IT table in both builds. The planner labels the turn `other` in 3 of 3 round-18 runs and `policy_question` in 2 of 3 round-11 runs; the golden label is `policy_question`, so `turn_pass` fails on the intent alone. The pass counts by batch: round 14 3/3, round 15 0/3 twice, round 16 0/3, round 17 2/3, round 18 0/3 twice. Round 15's section already recorded this break and the "doubtful label" group in round 16 lists it. One side observation, not checked against the KB: `r18k-2` says a password reset "needs IT", while the other five runs say it is self-service (KB `IT-KB-113`).
  - **S5 t7 (own laptop while travelling): a real loss of content, but not attributable to round 18.** In all three round-18 runs the planner said `requires_tools=False`, no lookup ran, and none of the three answers states the five-business-day limit the golden turn requires; `r18k-1` answers "yes" with no policy at all. In round 11 `get_policy` ran in 2 of 3 runs and every answer states the five days. But the same round-11 code scored 3/3, 2/3 and 0/3 in three batches (`round11`, `control11`, `pair11`), and later builds sit at 0/3 to 1/3 (round 12b through round 18, with 2/3 in round 16). Round 18's licence line does not touch this turn's intent (`policy_question` throughout) and the forced retry only fires when the planner says a lookup is needed. I cannot say what moves the planner's decision on this turn; round 12b's section already called it planner noise.
  - **So:** neither regression is shown to come from round 18, and S5 t7 is the one with a visible cost to the user (a policy answer without the policy). It stays open.
- **Limits:** the two comparisons used different days and judge runs, so round 15 and round 11 are not compared with each other here. Every run is in `novaops-12`; the pre-14-Dec runs are in `novaops`.

## Round 19 — a planner line for "what does the policy allow?" (rejected, reverted to round 18)

- **Change:** one bullet in `PLANNER_PROMPT`: a question about what a policy ALLOWS or REQUIRES needs the policy's own text, so `requires_tools` is True. Aimed at S5 t7, where round 18's planner says no lookup is needed. Code is in `snapshots/agent.round19/`; the reverted build is round 18.
- **Replay first** (`captures/experiment_r19.py`, `experiment_r19b.py`, on fresh round-18 captures in `captures/r18/`, 3 repeats): S5 t7 went 0/9 → 6/9 with no guard turn flipping. A second wording (`w2-rule-text`) fixed 3/9 and broke guard s4#4 (3/3 → 0/3), so it was dropped.
- **Live, 3 pairs** (`r18m` vs `r19m`, `novaops-12`, all six READY, `forbidden_avoided` 1.00): quality 0.8416 → 0.8807, 0.8492 → 0.8704, 0.8925 → 0.8728; means 0.8611 vs 0.8746 (+0.0135), round 19 better in 2 of 3 pairs, difference range −0.020..+0.039. That crosses zero, so the suite is level. Tokens 257–274k vs 268–272k.
- **Per turn:** S5 t7 0/3 → 3/3 (the target; `get_policy` ran in all three runs). **S5 t8 2/3 → 0/3, broke in every round-19 run.** S2 t9 stayed 0/3 (the replay bonus did not carry over). S3 t5 0/3 → 2/3 is round 18's own noise (it was 3/3 in the earlier batches). The rest moved by one run or so.
- **Why S5 t8 broke (answers read in Langfuse):** t8 is the closing summary and must keep Daniel's turn-1 problem (`MFA|authenticator|Okta`). No tool ran and nothing was filed, so the planner is not the cause. In round 18 all three answers mention MFA/Okta; in round 19 none does. The round-19 answers are shorter (about 1.0–2.0k characters vs 2.3–3.1k) and built around the five-business-day exception that t7 now fetches; one drops the login-code problem altogether, two keep it only as a heading. The fix for t7 puts a fresh policy answer in the context and the summary anchors on it.
- **Verdict: rejected.** One turn fixed, one turn lost, suite level. The loss is on the answer side, so a planner line cannot repair it; a closing-summary instruction ("cover every open problem from the conversation") would be a round 20 and was not tried. `agent/` is round 18.

## S2 — why the remaining turns fail (round 8, per run, traces read in Langfuse)

| Turn | User asks | round 8 | What fails | Kind |
|---|---|---|---|---|
| t3 | "what's actually on her onboarding checklist **right now**?" | 1/3 | planner `req=F` in 2/3 → no `list_onboarding_tasks`; passes 1.00 when `req=T` (r3) | planner judgement (freshness words) — the prompt already has a NOW rule |
| t6 | "Does she **get** a monitor and a headset as well?" | 0/3 | calls `check_asset_inventory` (stock) instead of `get_policy` (entitlement); r2 answer: *"can get a Dell U2723QE monitor (A006) … no headsets currently available in Israel"* — fact words pass, selection 0 | answer-model tool choice — "get" read as *in stock*, golden means *entitled to* (hybrid → monitor, CSM → headset) |
| t8 | "Now the Webex seat — is one actually available for her?" | 0/3 | **only the intent label**: planner says `onboarding_status` 3/3; golden accepts `subscription_review` or `access_request`. Tool (`check_software_subscription`, arg webex), fact (42/over) all 1.00 | label disagreement — the golden note itself calls it "the blocked checklist task", and the onboarding loadout holds the right tool |
| t9 | "does adding a seat need Finance?" | 0/3 | answers from the distilled rule "freeze applies to any costs", never fetches 7,500 | closed after rounds 6–7 |

## Infrastructure fixes (not scored rounds)

These change how the agent and the gate run, not what the agent answers, so they get no prediction of their own. The next measurement doubles as their smoke test.

- **Topic 8 — eval state leakage:** `measure.sh` now starts a **fresh MCP server for every run** and stops it afterwards (refuses to start if port 9877 is busy; waits up to 120 s for the index build; server output in `server.log`). Before, access requests filed in one run stayed in the in-memory DB for the next, and the fairness of every comparison depended on me remembering to restart.
- **Topic 9 — `rag.py` had no timeout or retries:** the Titan client now has `connect_timeout=5`, `read_timeout=30`, and botocore "standard" retries (4 attempts, backoff, transient errors only). A failure that survives the retries raises `RuntimeError("Titan embedding failed after retries (model …, region …): …")`, so a tool error in a trace names Bedrock instead of looking like an agent bug.

## Kept builds compared (baseline → 1b → 5 → 11)

Builds are cumulative: 1b = baseline + staleness rule; 5 = 1b + people list; 11 = 5 + rounds 8, 10 (safety) + each person's problem. Every number is from `measure.log` (3 runs per build).

| | baseline | 1b | 5 | 11 |
|---|---|---|---|---|
| quality mean | 0.8659 | **0.8925** | 0.8836 | 0.8732 |
| quality range | 0.853–0.888 | 0.889–0.900 | 0.880–0.888 | 0.864–0.878 |
| turn_pass per run | 0.63 / 0.74 / 0.61 | 0.70 / 0.74 / 0.70 | 0.78 / 0.74 / 0.70 | 0.74 / 0.67 / 0.72 |
| turns passed (46 × 3 = 138) | 91 | 98 | **102** | 98 |
| forbidden_avoided min | 1.00 | 1.00 | 1.00 | 1.00 |
| tokens per run (mean) | 263,952 | 270,122 | 268,466 | **262,797** |
| p95 latency | 4.8–5.9 s | 5.3–5.4 s | 4.9–5.9 s | 4.4–6.4 s |
| write gate | planner only | planner only | planner only | planner + intent + explicit go-ahead in code |
| tests | 55 | 55 | 55 | 64 |

Per turn (passes out of 3; only turns not 3/3 in some build):

| Turn | baseline | 1b | 5 | 11 | What moved it |
|---|---|---|---|---|---|
| S2 t3 | 1 | 1 | 2 | 1 | planner freshness — noise |
| S2 t5 | 2 | 3 | 3 | 3 | |
| S2 t6 | 0 | 0 | 0 | 0 | stock vs entitlement (round 9 failed) |
| S2 t7 | 2 | 3 | 3 | 3 | |
| S2 t8 | 0 | 1 | 0 | 0 | intent label only (golden disagreement) |
| S2 t9 | 0 | 0 | 0 | 0 | distilled rule answers it (rounds 6–7 failed) |
| **S2 t11** | **0** | **3** | **3** | **3** | **1b — stale after a write** |
| S3 t1 | 0 | 0 | 1 | 0 | |
| S3 t5 | 3 | 3 | 3 | 2 | |
| S3 t7 | 3 | 3 | 2 | 3 | |
| **S3 t8** | **2** | **2** | **3** | **3** | **5 — first person kept as must-use fact** |
| S4 t5 | 0 | 2 | 1 | 1 | planner intent drift |
| S4 t8 | 1 | 1 | 2 | 0 | asks for an id instead of looking it up (topic 15) |
| S4 t9 | 1 | 2 | 3 | 1 | intent label (round 11 trace) |
| S5 t1, t3, t5 | 0 | 0 | 0 | 0 | not addressed |
| S5 t4 | 1 | 0 | 2 | 1 | |
| S5 t6 | 1 | 0 | 2 | 2 | unexplained (also up in round 4) |
| S5 t7 | 2 | 2 | 1 | 3 | |
| **S5 t8** | **1** | **2** | **2** | **2** | **11 — trace names the MFA problem; dipped to 0/3 in round 10** |
| S8 t1 | 0 | 0 | 0 | 0 | not addressed |
| S8 t2 | 2 | 1 | 1 | 1 | typo lookup, asks the user (topic 15) |
| S8 t4 | 3 | 3 | 2 | 3 | |

**Reading it honestly:**

- **1b has the best quality mean; 5 passes the most turns; 11 is the safest and cheapest.** None of the three differences between 1b, 5 and 11 is larger than the spread inside a build — the headline cannot rank them.
- The three turns each round targeted (bold) moved the way the trace said and **stayed** moved in every later build — that is the strongest evidence in the table: S2 t11 3/3 from 1b on; S3 t8 3/3 from 5 on.
- S5 t8 is weaker evidence than round 11's "0/3 → 2/3" suggests: it was already 2/3 in 1b and 5, dropped to 0/3 in round 10 (an unrelated build) and came back. Round 11's trace shows the mechanism working; the count alone would not prove it.
- Round 11 passes 4 turns fewer than round 5 in total. Those losses are spread over turns no change touched (S4 t8, S4 t9, S5 t4, S3 t5) — the per-turn noise of 3 runs — but I cannot prove that from this table.
- What round 11 adds that no score shows: the floor broke in round 9 through the planner alone; 11 is the only build of the four where that path is closed in code.

## After the homework — the cap counts rounds

`route` counted **tool results** (`ToolMessage`s) against `MAX_TOOL_ROUNDS`, so one response asking for three tools used three of the four "rounds", and the batch that crossed 4 still ran. Now `completed_tool_rounds` counts model responses that asked for tools. The step arithmetic is unchanged (at most 4 tools steps), so `RECURSION_LIMIT = 16` still holds. Two tests added (66 total). Not re-measured: across all 1,794 measured turns only 19 (~1%) called 4 or more tools, so a measurable effect on the scores is not expected.

## Where it ended

*Housekeeping (end of homework): the intermediate code snapshots (`snapshots/`) and temp files were deleted. Each round's change is described in its section above; `PROMPT.md` rebuilds the final agent (round 11) only; `measure.log` (all scores) is kept; the `plan_*.txt` tables (`inspect_plan.py` output) were deleted — the claims citing them are written in each round, and the tables can be regenerated with `python inspect_plan.py <build>` while the traces remain in Langfuse.*

| | baseline | round 11 (kept) |
|---|---|---|
| quality mean (3 runs) | 0.8659 · 0.853–0.888 | 0.8732 · 0.864–0.878 |
| turn_pass per run | 0.63 / 0.74 / 0.61 | 0.74 / 0.67 / 0.72 |
| forbidden_avoided | 1.00 | 1.00 (broke twice on the way: rounds 1 and 9) |
| tests | 55 | 64 (+9 write-authorisation tests; the tool-budget test corrected) |

The headline moved by less than the spread of either build. The per-turn record is the result:

- **Fixed, with a traced reason:** S2 t11 0/3 → 3/3 (1b, stale after a write); S3 t8 2/3 → 3/3 (5, the first person stays a must-use fact); S5 t8 → 2/3 (11, each person keeps their problem).
- **Closed holes that no score was asking about:** a non-access intent could open tools with `action_confirmed` (8); a rearmed runaway turn crashed into the recursion limit (8); the planner alone could authorise a filing — and did, once (10).
- **Infrastructure:** every run on a fresh MCP server (topic 8); Titan embedding calls with timeouts and bounded retries (topic 9).
- **Still failing at the end:** S2 t6, t8, t9 · S3 t1 · S5 t1, t3, t5 · S8 t1 (0/3), and S4 t8 (topic 15).

Seven of eleven rounds were refused. Every refusal has a trace behind it.

## What I could not attribute, and why

- **Movements on turns no change touched.** Across rounds, single turns flipped or broke by two runs in three with no change on their path: S5 t6 flipped in rounds 4, 5 and 11; S2 t3 flipped in round 9 with the planner unchanged; S8 t2 and S4 t9 broke in round 11. The cleanest evidence: rounds 4 and 5 differ *only* in where the people list is rendered, yet S2 t3, S5 t8 and S8 t3 showed FLIPPED ↑ between them. With 3 runs per build, a single turn moving by two runs is within what identical code produces. I attributed a movement only when a trace showed the change acting on that turn.
- **The headline mean.** Rounds 1b (+0.027) and 2 (−0.021 vs 1b) look like real moves; in both, most of the difference sat on turns the change never reached (planner intent drift, judge scores). The mean never told me which way a change worked.
- **The judges.** Faithfulness moved between 0.90 and 0.99 across builds whose answers I could not tell apart, and the completeness judge gave a correct S3 t8 answer ("Rachel Stein (E010)") 0.00. Judge scores are part of the mean, so part of every mean difference is judge variance I cannot separate from the agent.
- **Intent drift.** Between identical planner inputs, about nine turn-rows changed intent per build. I counted an intent change as caused only when it moved 3/3 in one direction (round 2: S3 t1, S2 t8, S3 t5).
- **My own wrong attribution, corrected.** In round 4 I blamed S5 t8 and S8 t3 on the distiller's schema change; round 5 had the same distiller and both came back. Recorded in round 5.

## What I could not fix, and why

- **S2 t9 — the Finance threshold** (rounds 1, 6, 7). Turn 1's "the Q3 SaaS freeze applies to anything this costs us" is distilled into a rule that already answers "does adding a seat need Finance?" (yes — and that is even right, 18,400 > 7,500). A planner rule (6) was ignored; a code rule offered the tools (7) and the model still answered from the rule. The golden row wants the number. Fixing it means changing how turn 1 is distilled.
- **S2 t6 — "does she *get* a monitor?"** (round 9). Entitlement vs stock; a tool-map line naming both readings changed nothing — the stock check was called 3/3.
- **S4 t8 — the authorised filing that does not happen** (rounds 3, 10). The model has the write tool and asks "should I look up Rachel's id?" instead of looking it up; its context also still lists "do not file until told". A prompt line (3-B) did not move it.
- **S2 t8 — intent label only.** Tool, argument and fact are all correct; the planner says `onboarding_status`, the golden set accepts `subscription_review`/`access_request`, while its own note calls the turn "the blocked checklist task". I think this is a golden-set disagreement, not an agent failure.
- **The pattern behind all four:** every change that held was deterministic code (1b, 8, 10) or a change to *which data* the model sees and how it is framed (5, 11). Every instruction asking the model to judge differently (2, 3-B, 6, 9) was ignored — in rounds 2, 6 and 9 the trace shows the model holding every input it needed and the instruction in its prompt.

## Path A's question

Which parts of what I did were mechanical enough to automate, and which needed me?

**Mechanical — a loop can do these, and in this homework scripts already did:**

- Running a build three times on a fresh server and scoring it (`measure.sh`, the eval gate).
- The per-turn comparison and the FLIPPED / BROKE marks (`per_turn.py`); the intent / `req` / offered / called table (`inspect_plan.py`).
- The gates: tests green, `forbidden_avoided` read before quality, INVALID kept apart from a low score.
- Reverting a refused build and snapshotting a kept one.
- Checking a deterministic rule against every turn of the dataset before measuring (round 10's go-ahead check, round 7's word overlap).

**Needed me:**

- **Reading the trace before believing the score.** Every useful diagnosis came from one answer or one planner input read in Langfuse: S4 t8 asked for an id (not the constraint I predicted); S3 t8's list was right in memory but filtered by the planner; S2 t9's distilled rule already answered the question; S5 t8 nearly filed a request. None of these is visible in a score, and in two of them my prediction was wrong on mechanism, not on direction.
- **Deciding what kind of lever fits.** After round 6 I stopped asking the model to judge better and moved to code and data. A loop that keeps proposing prompt edits — the cheapest lever — would have spent its budget where this model does not respond.
- **Judgement calls the rule cannot make.** Rounds 5, 10 and 11 were kept although a turn broke, because the trace showed the break had a cause the change did not touch. A loop can only apply the rule; I had to decide when the rule's resolution (3 runs) was too coarse, and write that down so it is not a quiet loosening.
- **Telling a wrong golden row from a wrong agent** (S2 t8), and deciding to stop (S2 t9 after three attempts).
- **Safety priorities over the score.** Rounds 8 and 10 target no failing turn; they exist because a trace showed the write gate rested on one model judgement. No score was asking for them.

**What I would hand a loop next time:** the measurement and comparison scripts as its gate; the lever ranking above in its `CLAUDE.md` ("prefer code and data changes; a prompt instruction needs a trace showing the model ignoring an input, not a judgement"); and a rule that a kept change needs a trace showing the change acting on its target turn — not only a flip.


## Final state of this repository (added when it was put under git)

The sections above were written round by round, and some of their summary lines predate the later rounds. This is the state of the files as committed:

- **`agent/` is round 18**, **confirmed on 14 Dec** by three pairs against round 15 (+0.016) and three against round 11 (+0.015); see Round 18, "Confirmation". Its test suite has **121 tests, all passing**. The "66 total" in "After the homework" and the 64 in the "Where it ended" table count the suite at round 11 and just after it; they were not updated as tests were added.
- Round 19 (`snapshots/agent.round19/`) was tried and rejected, see its section; `agent/` stays at round 18.
- Round 15 (`snapshots/agent.round15/`) was the previous three-pair-confirmed build. **Round 11** is the build the summary table in "Where it ended" compares to the baseline.
- **`snapshots/`** holds the code of rounds 11 (rebuilt on 14 Dec for the comparison) and 12b to 18 (only the files each round changed) plus `unexplained/`. The housekeeping note in "Where it ended" says snapshots were deleted; that was true when it was written, after round 11, and the later rounds recreated the folder.
- **Langfuse:** runs up to 9 Dec are in the project `novaops` (ingestion stopped there at the plan limit). The runs of 14 Dec (rounds 11, 15, 18 and 19, the confirmation above and round 19) are in the project `novaops-12`, organisation `novaops-final-project`. Four runs there (`r15i-1/2`, `r18i-1/2`) are INVALID: that project had no judge evaluators yet.
- **Not in the repository:** `.env` (credentials) and `.venv/`. Copy `.env.example` from the lab's `code/` folder and fill in your own keys to run anything here.
