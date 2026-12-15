# Launch

Everything the loop needs is in this folder. The loop reads three things:

| File                                   | What it is                                        |
| -------------------------------------- | ------------------------------------------------- |
| [`loop-config.yaml`](loop-config.yaml) | the dials — targets, sessions, rounds, agent caps |
| [`plan.md`](plan.md)                   | the brief handed to the coding agent each round   |
| `../manifest.example.json`             | the measurement wiring — sessions, scores, scorer |

Run it, bounded three ways:

```bash
python loop.py --max-iterations 3 --max-turns 40 --max-seconds 10800
```
