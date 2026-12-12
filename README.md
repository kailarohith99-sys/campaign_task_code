# Campaign budget agent

An LLM agent that reads each client request, pulls evidence from the campaign archive with tools, inspects creatives, and submits a cited budget plan. A deterministic validator must accept the plan before it is written.

## Setup

```bash
cd code
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env        # then put your key in .env (never commit it)
```

Requires `ffmpeg`/`ffprobe` on PATH for video frames. Backend selection:

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | — | Gemini key; if set, the Gemini backend is used |
| `LLM_BACKEND` | `gemini` if a Gemini key is present, else `anthropic` | `gemini` or `anthropic` (Claude, via `ANTHROPIC_API_KEY` or an `ant auth login` profile) |
| `AGENT_MODEL` | `gemini-3.5-flash-lite` / `claude-opus-5-5` | agent model id |
| `JUDGE_MODEL` | `gemini-3.1-flash-lite` / `claude-sonnet-5-5` | evaluator judge (a different model, so it has its own quota and doesn't grade its own output) |
| `AGENT_EFFORT` | `medium` | Claude effort (ignored by Gemini) |

## Reproduce

From the repository root:

```bash
code/.venv/bin/python code/main.py --fresh                 # 500 requests -> ./output.csv, traces -> code/traces/
code/.venv/bin/python code/evaluation/main.py              # -> code/evaluation/evaluation.md
code/.venv/bin/python code/evaluation/usage_report.py      # -> code/evaluation/usage_report.md
```

Sample check against the worked plans:

```bash
code/.venv/bin/python code/main.py --input sample_marketing_requests.csv --output code/runs/sample_output.csv
code/.venv/bin/python code/evaluation/main.py --input sample_marketing_requests.csv \
  --output code/runs/sample_output.csv --expected sample_output.csv --report code/runs/sample_evaluation.md
```

`main.py` caches each finished case in `code/runs/rows/`, so an interrupted run resumes. `--fresh` recomputes everything. If the daily API quota runs out (common on the free tier), the run stops cleanly and the same command resumes it later.

## How it works

`main.py` runs `agent.run_case` per request in parallel threads. The harness first runs the four core evidence tools (`get_case_context`, `get_performance`, `get_ab_tests`, `get_video_segments`) and puts their results in the first message, which saves about six round trips per case. The model then calls any further tools it needs:

| Tool | What it returns |
|---|---|
| `get_case_context` | request, campaign brief, all scopes (eligibility, caps, market, audience, language), ad catalog |
| `get_performance` | per scope × ad: visible deliveries, latest outcome/funnel reports, secondary counts, pending status, ad limits, summary metrics |
| `get_ab_tests` | completed comparisons in the case's scopes with per-arm metrics |
| `get_video_segments` | playback / CTA counts per timestamp window |
| `get_peer_evidence` | competitor ads and their reports (benchmarks only) |
| `lookup_record` | any record by ID, e.g. a "reference extract" outside the case |
| `inspect_creative` | copy, CTA, a cached VLM description of the image or video timeline, and actual frames for a requested window |
| `compute_allocation` | deterministic budget filler under the policy the model chooses (objective, per-ad values from the request text, minimum outcomes, exclusions) |
| `submit_plan` | validator: eligibility, caps, ad limits, budget, secondary limit, citations exist and were published by `as_of`; rejects with reasons up to twice |

Every evidence tool applies the `as_of` cutoff: deliveries after it are hidden, and reports are taken as the latest one published on or before it. A report with `settles_on` set and no count is pending. The LLM makes the judgment calls: interpreting request-specific terms, exclusions, creative and A/B analysis, test design with cost and timing, citations and the rationale. Code handles the arithmetic and computes `decision_metrics_json` from the same evidence, so the numbers can't drift.

**Comparisons.** For completed A/B tests visible by `as_of`, the agent reports both arms' primary and secondary results and what changed or stayed fixed. It credits a single element only when the test isolates it. Proposed tests name the arms, the varied element, what is held fixed and a switch rule. When the request gives prices, they also include estimated cost, the budget available after rollout and whether the test fits the budget or deadline. Test costs never reduce `unallocated_budget_usd`.

**Creatives.** Each media file gets one cached VLM description (`code/cache/creatives/`), shared across every case that uses it. Videos are sampled into up to 20 timestamped frames; images are sent as-is. When a timestamp matters, the agent can request frames for a specific window. Audio is not transcribed.

## Evaluator

`evaluation/main.py` gives one verdict per case:

1. **Evidence** (deterministic): the trace shows the brief and performance were retrieved; A/B tests, segments and creatives were retrieved when the question needs them; every cited ID exists and was published by `as_of`.
2. **Decision** (deterministic): the same validator re-run on the written row. It also checks that the budget reconciles, that priced test proposals include cost and fit fields, and how the plan compares with an independent reference allocation. A difference is a note, since request terms can justify it.
3. **Reasoning** (LLM judge): grades evidence, reasoning and decision as pass, partial or fail, and lists concrete issues.

Verdicts: `FAIL` (any hard check or judge fail), `PASS WITH ISSUES`, or `PASS`. With `--expected`, allocations are also scored exactly against the worked plans. The default reference allocator alone matches all 37 sample allocations.

## Reproducibility and cost

- LLM output is nondeterministic: rationale wording, creative ideas and occasionally a judgment call can differ between runs. Allocation arithmetic, decision metrics and validation are deterministic.
- Creative descriptions are cached on disk, so later runs reuse them.
- Token counts and estimated costs for the submitted run are in `evaluation/usage_report.md`. The run used a free-tier Gemini key (billed $0); the estimates use paid list prices.
- Free-tier rate limits make the full run slow. Requests back off and retry on 429 and 5xx errors.
