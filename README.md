<div align="center">

# BenchCAD 2.0

**Can a model build real CAD from drawings, photos and parts?**

[![Website](https://img.shields.io/badge/🌐%20Website-benchcad.com-2ea44f.svg)](https://benchcad.com)
[![Leaderboard](https://img.shields.io/badge/🏆%20Leaderboard-view-orange.svg)](https://benchcad.com/leaderboard.html)
[![Dataset](https://img.shields.io/badge/🤗%20HuggingFace-benchcad--2.0--core-yellow.svg)](https://huggingface.co/datasets/BenchCAD/benchcad-2.0-core)
[![Access](https://img.shields.io/badge/Core%20access-request-blue.svg)](https://benchcad.com/access.html)

</div>

---

Six CAD tasks, 100 Core cases. The model works in a sandbox, writes one Python
program per round, and hands in geometry or a schematic. Scoring is executed
geometry against the reference, deterministic, with no LLM judge.

| Task | Input → Output | Metric |
|---|---|---|
| **T1** | a part drawing → the part (CadQuery) | `part_v1` |
| **T2** | parts (STEP) + assembly drawing → the assembly | `asm_v1` |
| **T3** | four rendered views → the part | `part_v1` |
| **T4** | views of a mechanism → every part + the assembly | `avg_part × asm_v1` |
| **T5** | part drawings + parts + assembly drawing → the assembly | `avg_part × asm_v1` |
| **T6** | photos of a PCB → its schematic | `ecad_v2` |

## Quick start

Needs Docker, `libgl1`, and a Hugging Face account with
[Core access](https://benchcad.com/access.html).

```bash
git clone https://github.com/BenchCAD-org/benchcad-2-main && cd benchcad-2-main
export HF_TOKEN=...  GEMINI_API_KEY=...      # or ANTHROPIC_API_KEY / OPENAI_API_KEY
tools/run_core.sh --model gemini/<model-id> --effort low,medium,high
```

One command installs the environment, builds the sandbox, downloads and verifies the
dataset, runs all 100 cases and scores them. Run it again to resume. The summary is
`results/core/<model>/core_summary.json`; send that file to report a score.

| Flag | Meaning |
|---|---|
| `--model` | `anthropic/<id>`, `openai/<id>`, `gemini/<id>`, `xai/<id>`, `openrouter/<id>` |
| `--effort` | comma-separated levels, one run each (default: the provider's full ladder) |
| `--rounds` | default `60`, the published setting; anything else is a smoke run |
| `--token-budget` | output tokens per case, thinking included; default `500000`, the published setting (`0` = none); anything else is a smoke run |
| `--cases` | a task or case directory, for a subset |
| `--set public` | run the Public set instead of Core |
| `--dry-run` | check keys, dataset access and scorers; no API calls |

How each provider's effort level is sent, auth options and the other flags:
[`docs/RUNNING.md`](docs/RUNNING.md).

## Versions

| Version | Tag | Use |
|---|---|---|
| **2.1** | [`v2.1`](https://github.com/BenchCAD-org/benchcad-2-main/releases/tag/v2.1) | Recommended. Reasoning carried across rounds; 60 rounds and 500k output tokens per case, both stated to the model, provisional. Task-6 scorer rule B; case files unchanged. |
| 2.1-beta | [`v2.1-beta`](https://github.com/BenchCAD-org/benchcad-2-main/releases/tag/v2.1-beta) | Superseded: reasoning carried; 40 rounds and 500k output tokens per case. |
| 2.0 | [`v2.0-core1`](https://github.com/BenchCAD-org/benchcad-2-main/releases/tag/v2.0-core1) | Only to reproduce the published reference lines (30 rounds, thinking not carried). |

What each version pins (code commit, dataset revisions, scorer digest, limits):
[`releases/`](releases/README.md).

Don't mix versions or run from `main` for a reported score; check out a tag
(`git checkout v2.1`). Every record and `core_summary.json` carry `harness_version`;
scores from different versions are not comparable.

Three changes were made after `v2.1` was first cut, and the tag was moved onto them. The harness
version is still 2.1, and the prompts, the limits, the metrics and the T6 scorer digest are
unchanged by all three.

**Tooling only (2026-11-04): cost and token accounting.**
`tools/prices.json` now holds the providers' long-context tiers (Claude Haiku 5.5 over 100,000 prompt
tokens, `gpt-6-astra` over 272K; sources cited in the file), and `tools/core_score.py` prices each
request at its own tier. Records now carry each call's sizes (`tokens.per_call`); older records are
priced as an estimate and labelled so. The token means leave out replies the harness discarded and
asked again for, reported apart as `discarded_*`. Nothing it touches decides a score, and
`results/core_reference.json` is untouched.

**Scoring (2026-11-05): two rules now hold where the code let them slip.** What changed is what
counts as an answer and when a headline prints; no metric changed.
- An episode that ends without a `submit` has no answer, Task 6 included. `harness/run.py` used to
  take a `pred_graph.json` it found in the working directory as the answer whenever the episode
  reported none, which scored an episode that exported the graph in a round and then never submitted,
  and one whose submitted program wrote the file and then failed.
- Every rep of a case must resolve before `tools/core_score.py` prints a headline. A rep whose record
  did not resolve (a scorer timeout, an infrastructure failure) used to be dropped when another rep
  of the same case had, so a line could be a mean over 3 reps of one case and 2 of another with
  nothing saying so. Such a case is now pending, named by rep, and `--provisional` says over what.

Records already written keep their scores: these rules apply to runs made from here on.
`results/core_reference.json` keeps the published 2.0 lines as they were measured, under the harness
that ran them -- one of them, `openai/gpt-6-astra` at `max`, has one Task-6 cell (0.5008) that the
old fallback scored; under the rule above its T6 column would read 0.4222 and its line 0.5893.

**Customized-harness verifier (2026-12-12): the score record is read whole.**
`own_agent/template/tests/run/score.py` parsed the score from the last 64 KiB of the scorer's output.
The scorer prints its record as one line, and on a large assembly that line is longer, so a case the
scorer had scored was left pending (#24). It now reads the whole output, as `harness/run.py` does
(#26). Only those pending cases change; every other case gets the same verifier files, byte for byte.
A task built before this keeps the old file until it is built again. The standard harness
(`tools/run_core.sh`) was not affected.

## Public set

[`BenchCAD/benchcad-2.0-public`](https://huggingface.co/datasets/BenchCAD/benchcad-2.0-public):
100 more cases, same tasks and scorers, no overlap with Core. Accept its terms once
(one click, no review), then add `--set public`. Its scores are for trying the harness,
not for reporting. Nine samples also ship in `examples/`, no download needed.

## Rounds

60 rounds and 500k output tokens per case, thinking included: the case ends at a `submit` or at
whichever limit runs out first, checked between calls. The prompt states both limits, and that a
case that ends without a `submit` scores 0. (Since 2026-10-18, 2.1; 2.1-beta: 40 rounds and
500k; 2.0, before 2026-10-16: 30 rounds, no token budget.) Each observation starts
`Round N/60 · output tokens spent / 500,000`. A reply the harness throws away and asks again for
(no executable block, a broken stream) does not count against the budget. A case that ends without a `submit` has no answer. A call that fails for infrastructure reasons (network, server error,
stalled stream) is retried and does not count as a round. (Changed 2026-10-12.)

Each round the model gets its earlier reasoning back, as its provider returned it:
Anthropic's thinking blocks with their signatures, OpenAI's encrypted reasoning items,
Gemini's thought signatures, OpenRouter's `reasoning_details`. (Changed 2026-10-15; before,
only the text went back.)

## Reproducing the published lines

`results/core_reference.json` holds the published lines: harness 2.0, 30 rounds, all 100 Core cases,
run before the 2026-10-15 change above -- a different setting from today's 60 rounds and 500k tokens.
Claude lines are one rep; `openai/gpt-6-astra` is the mean of 3 reps (T6: 1 rep), with
the spread in `noise_note`. `run_core` prints the published line beside yours. To rerun
them in their own setting, check out `v2.0-core1` first:

```bash
git checkout v2.0-core1
tools/run_core.sh --model anthropic/claude-opus-5-5     # ANTHROPIC_API_KEY
tools/run_core.sh --model openai/gpt-6-astra            # OPENAI_API_KEY
```

## More

- `docs/RUNNING.md`: providers, flags, clocks, running your own agent.
- `own_agent/`: **Customized harness** -- Core 2.1 as Harbor tasks for an agent of your choice (Claude
  Code, Codex, Gemini CLI, ...), with 500k output tokens per case metered at the model API. Its scores are
  reported apart from `run_core`'s.
- `docs/METRICS.md`: every metric. `docs/CASE_FORMAT.md`: a case and a submission.
- `envs/<task>/TASK.md`: the prompt each task gives the model.

Contact: benchcad.team@gmail.com
