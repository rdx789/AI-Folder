# Homework — Eval Loop Engineering

Extensions of what you built in the lab. Each exercise pushes a concept further; the
prompt hint helps you drive a coding agent through it.

## Pick your target first

Everything below works against **either** of these. Choose once and stay with it.

| Target                      | Use it if                                                                 |
| --------------------------- | ------------------------------------------------------------------------- |
| **Your own Webex workflow** | you have been building it through the Lesson 9–11 homeworks               |
| **NovaOps on S1 + S4**      | you have not — or you would rather work on unseen data with a known shape |

`S1-quick-policy` (4 turns) and `S4-constraint-carry` (9 turns) are in
[`sessions.json`](../code/agent/data/sessions.json) and **no lab or sample has ever scored
them.** The agent already ships, the golden rows already exist, and the numbers are genuinely
unknown — so nothing here depends on homework you may not have done.

## 1. Improve an agent you cannot cheat on

**Goal.** The lab handed you a loop and a target. Here you get neither: you pick the
workflow, you decide what "better" means, and you find out whether the improvement is real.
The hardened, measured result is the runtime Lesson 14 containerizes, and the record you
produce is what your final project submits.

**Do the measurement before any hardening.** Lab 3's baseline is the agent exactly as it
ships, and that ordering is the point — *"it got more robust and slightly worse"* is only a
finding you can make if you measured before you changed anything.

Then **pick one of two hard paths.** They are equally difficult and they answer different
questions.

### Path A — build the loop

Retarget the lab's harness at your workflow: copy [`loop.py`](../code/03-eval-loop/loop.py),
[`plan.md`](../code/03-eval-loop/loop-prompt/plan.md) and
[`loop-config.yaml`](../code/03-eval-loop/loop-prompt/loop-config.yaml), point the manifest
at your sessions, declare your targets **before** you look at a score, and run three rounds.

The deliverable is not a green number. It is the journal: what each round changed, which
score it was aimed at, which way it actually moved, and what you could not attribute.

### Path B — do it by hand with a coding agent

No harness. Read the traces yourself, form a hypothesis, write the change, re-score, repeat
three times. **Before each change, write down which score you expect to move and by roughly
how much** — then compare. That prediction step is the whole exercise; without it you are
guessing and grading your own guess afterwards.

Keep the same records a loop would: a per-round note of the change, the prediction, the
measurement, and what stayed unexplained.

**Whichever path you take, finish by answering the other one's question.** Path A: for each
change the loop made, would you have written it yourself? Anything you would not have is a
gap in your `CLAUDE.md` or a missing test. Path B: which parts of what you just did were
mechanical enough to automate, and which needed you? That judgement is the deliverable.

**Prompt hint (Path A).**
> "Retarget the Lesson 12 eval loop at my workflow: update the manifest with my sessions
> and turn counts, and `plan.md` with my module paths and allowed levers. Keep the
> `forbidden_avoided` floor read before quality, keep `INVALID` distinct from a low score,
> keep the three budgets and the test-edit hook. Run one round first and show me the diff
> and the per-score deltas before running more."

**Prompt hint (Path B).**
> "Here is a scored run of my agent. Read the failing turns and propose one change, naming
> the score you expect it to move and the direction. Do not change anything yet — I want the
> prediction on record first. Then we apply it, re-score, and compare against what you said."

## 2. Find the holes in the write gate *(optional)*

**Goal.** Lab 2's gate is the written-out form of
[`failure-catalogue.md`](../code/reference/failure-catalogue.md) — six families of things
that go wrong. Three of its tests already guard the **write gate**, the boundary that stops
the agent taking an action nobody confirmed. Those three pass on the shipped agent, and they
are nowhere near enough. Your job is to find what they miss.

**Start by reading what is already covered.**
[`test_contracts.py`](../code/02-coding-loop/tests/test_contracts.py) asserts exactly three
things: an unconfirmed request gets no write tool, a confirmation on a *different* intent
does not unlock it, and a confirmed request does. All three check `select_tools` — the
loadout — and never the rest of the turn.

**What to build.** A seventh family in the catalogue, then the tests for it. The cases that
matter are the ones a single-turn loadout check cannot see:

- confirmation given, then the user **changes the request** before the write runs
- confirmation that arrives **after** the state it referred to has moved on
- the **same** confirmation reused for a second write
- a confirmation the user never gave, inferred from the model's own earlier text

For **NovaOps**, the boundary is `action_confirmed` and `WRITE_TOOLS` in
[`agent.py`](../code/agent/agent.py) — the confirmation lives in the plan, so these are
questions about *conversation state across turns*. For your **Webex workflow**, it is
whatever approval source you built in Lesson 10; fake it the way
[`fakes.py`](../code/02-coding-loop/tests/fakes.py) fakes the model, and add a fake clock so
staleness is testable without waiting.

**Assert on whether the write executed — never on what the answer said.** That rule is why
the existing three tests check the loadout instead of the prose, and it is the single most
transferable thing in lab 2's suite.

**Done when** you have at least one test that **fails** on the shipped agent. A seventh
family where everything passes first time means you wrote the cases the code already
handles. Lesson 13's security work starts from whatever you find here.

**Prompt hint.**
> "Read `02-coding-loop/tests/test_contracts.py` and tell me what the three write-gate tests
> do NOT cover — specifically anything involving state changing between the confirmation and
> the write. Then add an 'approval and authorization' family to
> `reference/failure-catalogue.md` and write those tests against `agent.py`. Extend
> `fakes.py` with a fake clock if staleness needs one. Assert on whether the write executed,
> never on the answer text. I expect at least one of them to fail."

## 3. Give the eval loop a memory *(optional)*

**Goal.** Close the limitation the lab leaves open. `diagnose` receives only the current gap
report, so the diagnostician starts every round blind — it cannot see what was already tried,
what moved nothing, or what the reviewer asked it to isolate.

**This is a real gap, not a hypothetical one.** In the recorded run the reviewer ended round
1 by prescribing exactly what round 2 should isolate — *revert `tool_chars` to 400 with the
other changes held fixed* — and round 2's diagnostician never saw it, because nothing passes
the journal in. Read
[`improvement-journal.json`](../samples/03-eval-loop/improvement-journal.json) and see how
much usable material is sitting there unused.

**What to build.** Pass the journal into the
[`eval-diagnostician`](../code/03-eval-loop/.claude/agents/eval-diagnostician.md) so it can
see prior hypotheses, what each round actually moved, and the reviewer's attribution — and
require it to say how a new change differs from one already tried. Then run three rounds and
compare: does it stop repeating itself?

**Prompt hint.**
> "Extend `03-eval-loop/loop.py` to pass the improvement journal into the eval-diagnostician,
> and update the agent definition to require a `differs_from_prior` field on every change
> explaining how it is not a repeat of a lever that already failed to move its target. Then
> run three rounds and show me whether any lever gets proposed twice."

## 4. Map the settings surface *(optional)*

**Goal.** The labs pin five things in `settings.json` and leave dozens alone. Find out what
the rest of them do, by changing them and watching — the only way this knowledge sticks.
Nothing here feeds the final project directly; it makes you faster at every loop you build
after it.

**What to build.** Take a scratch copy of `01-harness-config/` and answer these by
experiment, not by reading:

- Set `permissions.defaultMode` to `acceptEdits`, then to `plan`. What changes about a
  headless run?
- Put something you need into `ask` instead of `allow` and run headless. What happens, and
  why is that the argument for making `allow` and `deny` complete?
- Drop `effortLevel` to `low` and raise it to `high` on the same task. Compare
  `total_cost_usd` and `num_turns` from `--output-format json`. Is the expensive one better
  *here*?
- Add `sandbox.network.allowedDomains` with a single host. What breaks?
- Try to give a *subfolder* looser rules than its parent. (It cannot be done — settings
  merge and lists only union. Prove it to yourself: there is no way to subtract a rule from
  inside the folder that sets it.)

Write up a short table: setting, what you changed it to, what you observed. Two or three
surprises is a good result.

**Prompt hint.**
> "Here is my `.claude/settings.json`. For each of `defaultMode`, `effortLevel`, `ask`, and
> `sandbox.network.allowedDomains`, tell me what you predict will change in a headless run
> if I alter it — then I will run it and we will compare your prediction to what actually
> happened. Do not look anything up mid-way; I want to see where the prediction was wrong."

## Done when

Exercise 1 only — the rest are optional.

- You measured a baseline **before** changing anything, and you can say what it was.
- Three rounds are recorded with, for each: the change, the score it targeted, the
  direction you predicted, and the direction it actually moved.
- You can name at least one thing you **could not attribute**, and say why.
- The write and approval gates are exactly as strict as they were when you started, and
  you can point at the number that proves it.

Closing none of the gap is a legitimate result if the record above is honest. Three rounds
that all moved the number and cannot say which change did it is not.

Never commit Langfuse keys, AWS credentials, or approval tokens — and check that nothing
captured in a journal transcript contains them.
