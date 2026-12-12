"""Token and cost report for the run that produced output.csv.

    python3 code/evaluation/usage_report.py [--usage code/runs/usage.jsonl] [--requests 500]

Reads every model call logged by agent._log_usage. Tags: <case_id> = agent loop turn,
creative:<path> = one-time cached creative description, judge:<case_id> = evaluator judge.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
# USD per 1M tokens: (input, output incl. thinking). Cached input is priced as normal input (conservative).
PRICES = {
    "gemini-3.6-flash": (1.50, 7.50),   # Gemini API standard paid rate, ai.google.dev/gemini-api/docs/pricing
    "gemini-3.5-flash-lite": (0.30, 2.50),  # standard paid rate, ai.google.dev/gemini-api/docs/pricing
    "gemini-3.1-flash-lite": (0.25, 1.50),  # standard paid rate (text/image/video input)
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usage", default=str(HERE.parent / "runs" / "usage.jsonl"))
    ap.add_argument("--requests", type=int, default=500)
    ap.add_argument("--report", default=str(HERE / "usage_report.md"))
    a = ap.parse_args()

    recs = [json.loads(l) for l in open(a.usage)]
    groups = defaultdict(lambda: defaultdict(lambda: {"calls": 0, "in": 0, "out": 0, "think": 0, "cached": 0}))
    for r in recs:
        stage = "evaluator judge" if r["tag"].startswith("judge:") else "creative description" if r["tag"].startswith("creative:") else "agent loop"
        g = groups[r["model"]][stage]
        g["calls"] += 1
        g["in"] += r["input_tokens"]
        g["out"] += r["output_tokens"]
        g["think"] += r.get("thinking_tokens", 0)
        g["cached"] += r.get("cache_read_input_tokens", 0)

    def cost(model, g):
        pin, pout = PRICES.get(model, (0, 0))
        return (g["in"] * pin + g["out"] * pout) / 1e6

    n = a.requests
    lines = ["# Token usage and cost", "",
             f"Source: `{Path(a.usage).name}` ({len(recs)} model calls) from the full run over {n} requests.", "",
             "Billing note: the run used a Gemini API free-tier key, so the amount actually billed was $0. "
             "Costs below are estimates at the standard paid list price, so the figure reflects what the run would cost on a paid key.", "",
             "| Model | Stage | Calls | Input tokens | of which cached | Output tokens | of which thinking | Total tokens | Est. cost (USD) |",
             "|---|---|---|---|---|---|---|---|---|"]
    tot = {"calls": 0, "in": 0, "out": 0, "think": 0, "cached": 0, "cost": 0.0}
    agent_tot = {"in": 0, "out": 0, "cost": 0.0}
    for model, stages in groups.items():
        for stage, g in stages.items():
            c = cost(model, g)
            lines.append(f"| {model} | {stage} | {g['calls']:,} | {g['in']:,} | {g['cached']:,} | {g['out']:,} | {g['think']:,} | {g['in'] + g['out']:,} | {c:,.2f} |")
            for k in ("calls", "in", "out", "think", "cached"):
                tot[k] += g[k]
            tot["cost"] += c
            if stage != "evaluator judge":
                agent_tot["in"] += g["in"]; agent_tot["out"] += g["out"]; agent_tot["cost"] += c
    lines.append(f"| **All** | | **{tot['calls']:,}** | **{tot['in']:,}** | {tot['cached']:,} | **{tot['out']:,}** | {tot['think']:,} | **{tot['in'] + tot['out']:,}** | **{tot['cost']:,.2f}** |")
    at = agent_tot["in"] + agent_tot["out"]
    lines += ["", "## Per request", "",
              "| | Total | Per request |", "|---|---|---|",
              f"| Agent tokens (loop + creative descriptions) | {at:,} | {at / n:,.0f} |",
              f"| Agent estimated cost | ${agent_tot['cost']:,.2f} | ${agent_tot['cost'] / n:,.4f} |",
              f"| All tokens incl. evaluator | {tot['in'] + tot['out']:,} | {(tot['in'] + tot['out']) / n:,.0f} |",
              f"| All estimated cost incl. evaluator | ${tot['cost']:,.2f} | ${tot['cost'] / n:,.4f} |", "",
              "Prices used (USD per 1M tokens, input / output incl. thinking): "
              + "; ".join(f"{m}: {p[0]:.2f} / {p[1]:.2f}" for m, p in PRICES.items() if m in groups) + ". "
              "Cached input is counted at the full input rate, so the estimate is an upper bound. "
              "Creative descriptions are cached per media file and shared across cases."]
    Path(a.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
