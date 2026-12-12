"""Evaluator for the campaign agent: one verdict per case, from evidence retrieval to the final decision.

    python3 code/evaluation/main.py                                   # scored run: ./output.csv
    python3 code/evaluation/main.py --input sample_marketing_requests.csv \
        --output code/runs/sample_output.csv --expected sample_output.csv --report code/runs/sample_evaluation.md

Three layers per case:
  1. Evidence  (deterministic, from the trace and citations): did the agent pull the brief and performance,
     the A/B tests / segments / creatives the question needs, and cite only real records published by as_of?
  2. Decision  (deterministic): eligibility, scope caps, ad limits, budget reconciliation, secondary limit,
     agreement with an independent reference allocation built from the same evidence.
  3. Reasoning (LLM judge): do the rationale, findings and test designs follow from the evidence, answer the
     client's question, and address cost and timing when the request specifies them?
With --expected, allocations are also scored against worked plans.
"""
import argparse
import hashlib
import os
import csv
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))
import agent  # noqa: E402
import tools  # noqa: E402

JUDGE_PROMPT = """You are auditing a marketing analyst's campaign plan. Judge it only against the evidence given.

REQUEST:
{request}

EVIDENCE (computed from the archive as of the cutoff; decision metrics per eligible scope/ad, A/B tests, reference allocation):
{evidence}

PLAN SUBMITTED:
{plan}

Notes for you: the allocation's arithmetic (eligibility, scope caps, ad limits, budget, secondary limit, citations published by the cutoff) has already been verified by deterministic code, and every record ID in the evidence is real. Rates are numerator/denominator from the secondary report (the reviewed cohort), not outcome counts. Before calling a number wrong, recompute it from the evidence. Grade "fail" only for a concrete error you can show; use "partial" when the plan is correct but misses part of what the request asked.

Score each dimension pass / partial / fail:
- evidence: does the plan rely on the right scopes and records, and avoid evidence published after as_of?
- reasoning: are stated numbers consistent with the evidence; do creative claims and A/B findings follow from it (crediting an element only when the test isolates it); if a test is proposed, does it answer the question and handle cost/timing when the request gives prices or dates?
- decision: does the allocation follow the client's objective, eligibility, budget and secondary limit, and does the rationale answer what the client actually asked?
Return JSON: {{"evidence": "...", "reasoning": "...", "decision": "...", "issues": ["short concrete issue", ...], "summary": "one sentence"}}"""


def load_rows(path):
    return {r["case_id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}


def det_checks(cid, row, trace):
    """Deterministic checks. Returns dict of lists of failures/warnings per layer."""
    r = tools.get_request(cid)
    out = {"format": [], "evidence": [], "decision": [], "notes": []}
    parsed = {}
    for k in ("allocations_json", "decision_metrics_json", "creative_recommendations_json", "comparisons_json", "evidence_refs_json"):
        try:
            v = json.loads(row[k])
            if not isinstance(v, list) or not all(isinstance(x, dict) for x in v):
                out["format"].append(f"{k} is not an array of objects")
            parsed[k] = v if isinstance(v, list) else []
        except Exception:
            out["format"].append(f"{k} is not valid JSON")
            parsed[k] = []
    if not row.get("rationale", "").strip():
        out["format"].append("empty rationale")

    # evidence retrieval from the trace
    calls = [s["tool_call"] for s in (trace or {}).get("steps", []) if "tool_call" in s]
    for need in ("get_case_context", "get_performance"):
        if need not in calls:
            out["evidence"].append(f"never called {need}")
    qtext = r["question"].lower()
    if ab := tools.ab_tests_for_case(cid):
        if any(t["completed_by_as_of"] for t in ab) and "get_ab_tests" not in calls:
            out["evidence"].append("a completed A/B test exists but the agent never retrieved it")
    if re.search(r"timestamp|opening|segment|video", qtext) and "get_video_segments" not in calls and "inspect_creative" not in calls:
        out["evidence"].append("question is about video/opening but no segments or creative were inspected")
    if re.search(r"image|copy|creative|still|peer|wording", qtext) and "inspect_creative" not in calls:
        out["notes"].append("question mentions creative but inspect_creative was not called")
    for ref in parsed["evidence_refs_json"]:
        ok, why = tools.source_exists(str(ref.get("source_id", "")), cid)
        if not ok:
            out["evidence"].append(f"cited {ref.get('source_id')}: {why}")

    # decision checks (the same validator the agent faces, re-run on the written row)
    plan = {"allocations": [{"ad_variant_id": a.get("ad_variant_id"), "scope_id": a.get("scope", {}).get("scope_id"),
                             "allocation_usd": a.get("allocation_usd", 0)} for a in parsed["allocations_json"]],
            "evidence_refs": [], "comparisons": parsed["comparisons_json"], "creative_recommendations": parsed["creative_recommendations_json"]}
    try:
        out["decision"] += agent.validate(cid, plan)
    except Exception as e:
        out["decision"].append(f"validator crashed: {e!r}")
    total = sum(float(a["allocation_usd"]) for a in plan["allocations"])
    try:
        unalloc = float(row["unallocated_budget_usd"])
        if abs(r["budget_usd"] - total - unalloc) > 0.01:
            out["decision"].append(f"budget does not reconcile: {r['budget_usd']} - {total} != {unalloc}")
    except ValueError:
        out["format"].append("unallocated_budget_usd is not a number")
    ref = tools.allocate(cid)
    mine = sorted((a["ad_variant_id"], a["scope_id"], round(float(a["allocation_usd"]), 2)) for a in plan["allocations"])
    theirs = sorted((a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2)) for a in ref["allocations"])
    if mine != theirs:
        out["notes"].append(f"differs from default reference allocation {theirs} (may be justified by request-specific terms)")
    return out, ref


def judge_model_for(trace):
    """Never let a model grade its own plan: pick the judge model that differs from the agent model."""
    agent_model = (trace or {}).get("model", agent.MODEL)
    if agent_model != agent.JUDGE_MODEL:
        return agent.JUDGE_MODEL
    return os.environ.get("JUDGE_MODEL_ALT") or {"gemini": "gemini-3.5-flash-lite", "anthropic": "claude-opus-5-5"}[agent.BACKEND]


def judge(cid, row, ref, model):
    r = tools.get_request(cid)
    perf = tools.scope_performance(cid)
    scopes = [{**{k: sp["scope"][k] for k in ("scope_id", "country", "region", "audience", "platform", "language", "eligible", "max_spend_usd")},
               "ads": [{"ad_id": a["ad_id"], "ad_limit": a.get("ad_limit") and {k: a["ad_limit"][k] for k in ("limit_id", "max_spend_usd", "reason")},
                        "deliveries": [{"delivery_id": d["delivery_id"], "date": d["delivery_date"], "spend": d["spend_usd"],
                                        "impressions": d["impressions"], "clicks": d["clicks"],
                                        "reports": [(x["report_id"], x["event"], x["count"], x["reported_on"], x["settles_on"]) for x in d["funnel_and_outcomes"]],
                                        "secondary": d["secondary_report"]} for d in a["deliveries"]],
                        "summary": a.get("summary")} for a in sp["ads"]]} for sp in perf]
    evidence = {"scopes_and_reports": scopes,
                "video_segments": tools.video_segments_for_case(cid),
                "ab_tests": [{"comparison_id": t["comparison_id"], "completed_by_as_of": t["completed_by_as_of"],
                              "arms": [{"arm_id": a["arm_id"], "changed_element": a["changed_element"], "held_fixed": a["held_fixed"],
                                        "metrics": [d["summary"] for d in a["deliveries"]]} for a in t["arms"]]}
                             for t in tools.ab_tests_for_case(cid)],
                "reference_allocation": ref["allocations"], "rejected_pairs": ref["rejected"]}
    plan = {k: row[k] for k in row if k != "decision_metrics_json"}
    prompt = JUDGE_PROMPT.format(request=json.dumps(r, ensure_ascii=False), evidence=json.dumps(evidence, default=str, separators=(",", ":"))[:60000],
                                 plan=json.dumps(plan, ensure_ascii=False))
    text = agent.judge_call(f"judge:{cid}", prompt, model)
    try:
        return {**json.loads(text[text.index("{"): text.rindex("}") + 1]), "model": model}
    except Exception:
        return {"evidence": "unknown", "reasoning": "unknown", "decision": "unknown", "issues": ["judge output unparseable"],
                "summary": text[:200], "model": model}


def verdict(det, j):
    hard = det["format"] + det["evidence"] + det["decision"]
    grades = [j.get("evidence"), j.get("reasoning"), j.get("decision")]
    if hard or "fail" in grades:
        return "FAIL"
    if "partial" in grades or det["notes"]:
        return "PASS WITH ISSUES"
    return "PASS"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="marketing_requests.csv")
    ap.add_argument("--output", default=str(CODE.parent / "output.csv"))
    ap.add_argument("--expected", default="")
    ap.add_argument("--report", default=str(HERE / "evaluation.md"))
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--workers", type=int, default=1)  # the Gemini client is not reliable across many threads
    a = ap.parse_args()

    ids = [r["case_id"] for r in csv.DictReader(open(tools.DATA / a.input, encoding="utf-8"))]
    rows = load_rows(a.output)
    expected = load_rows(tools.DATA / a.expected) if a.expected else {}

    judge_dir = CODE / "runs" / "judge"
    judge_dir.mkdir(parents=True, exist_ok=True)
    stop = []

    def one(cid):
        row = rows.get(cid)
        if not row:
            return cid, {"verdict": "FAIL", "det": {"format": ["no output row"], "evidence": [], "decision": [], "notes": []}, "judge": {}}
        tf = CODE / "traces" / f"{cid}.json"
        trace = json.loads(tf.read_text()) if tf.exists() else None
        det, ref = det_checks(cid, row, trace)
        j = {}
        if not a.no_judge:
            # judge results are cached per case and per row content, so a quota stop can resume later
            key = hashlib.sha1(json.dumps(row, sort_keys=True).encode()).hexdigest()[:12]
            cf = judge_dir / f"{cid}.{key}.json"
            if cf.exists():
                j = json.loads(cf.read_text())
            elif not stop:
                try:
                    j = judge(cid, row, ref, judge_model_for(trace))
                    cf.write_text(json.dumps(j, ensure_ascii=False))
                except agent.QuotaExhausted as ex:
                    stop.append(str(ex))
        hard = det["format"] + det["evidence"] + det["decision"]
        if j:
            v = verdict(det, j)
        elif a.no_judge:
            v = "FAIL" if hard else "PASS (deterministic only)"
        else:
            v = "FAIL" if hard else "JUDGE PENDING (daily quota)"
        res = {"det": det, "judge": j, "verdict": v,
               "calls": [s["tool_call"] for s in (trace or {}).get("steps", []) if "tool_call" in s]}
        if cid in expected:
            exp = sorted((x["ad_variant_id"], x["scope"]["scope_id"], round(float(x["allocation_usd"]), 2)) for x in json.loads(expected[cid]["allocations_json"]))
            got = sorted((x["ad_variant_id"], x["scope"]["scope_id"], round(float(x["allocation_usd"]), 2)) for x in json.loads(row["allocations_json"]))
            res["expected_match"] = exp == got
            res["expected_unallocated_match"] = abs(float(expected[cid]["unallocated_budget_usd"]) - float(row["unallocated_budget_usd"])) < 0.01
            if not res["expected_match"]:
                res["det"]["notes"].append(f"worked plan allocates {exp}; agent allocated {got}")
        return cid, res

    with ThreadPoolExecutor(a.workers) as ex:
        results = dict(ex.map(one, ids))
    write_report(a, ids, results, rows)
    print(Path(a.report).read_text().split("\n## Per-case")[0])
    if stop:
        print("Judge stopped on the daily API quota; rerun later to judge the remaining cases (cached verdicts are reused).")


def write_report(a, ids, results, rows):
    from collections import Counter
    v = Counter(res["verdict"] for res in results.values())
    lines = ["# Evaluation report", "",
             f"Run evaluated: `{Path(a.output).name}` against `{a.input}` ({len(ids)} requests, {len(rows)} rows).",
             f"Backend: {agent.BACKEND}. Each case is judged by a different model from the one that wrote its plan (listed per case).", "",
             "## Summary", "", "| Verdict | Cases |", "|---|---|"] + [f"| {k} | {n} |" for k, n in sorted(v.items())]
    agg = Counter()
    for res in results.values():
        for layer in ("format", "evidence", "decision"):
            if res["det"][layer]:
                agg[f"deterministic {layer} failure"] += 1
        for layer in ("evidence", "reasoning", "decision"):
            g = res["judge"].get(layer)
            if g:
                agg[f"judge {layer}: {g}"] += 1
        if any("reference allocation" in n for n in res["det"]["notes"]):
            agg["differs from default reference allocation"] += 1
    lines += ["", "| Check | Cases |", "|---|---|"] + [f"| {k} | {n} |" for k, n in sorted(agg.items())]
    if any("expected_match" in r for r in results.values()):
        m = [r for r in results.values() if "expected_match" in r]
        lines += ["", f"Worked-plan agreement: allocations match exactly in {sum(r['expected_match'] for r in m)}/{len(m)} cases; "
                      f"unallocated budget matches in {sum(r['expected_unallocated_match'] for r in m)}/{len(m)}."]
    lines += ["", "## Per-case verdicts", ""]
    for cid in ids:
        res = results[cid]
        d, j = res["det"], res["judge"]
        lines.append(f"### {cid}: {res['verdict']}")
        if res.get("calls"):
            lines.append(f"- Steps: {' → '.join(res['calls'])}")
        if j:
            lines.append(f"- Judge ({j.get('model', '?')}): evidence={j.get('evidence')}, reasoning={j.get('reasoning')}, decision={j.get('decision')}. {j.get('summary', '')}")
        for layer in ("format", "evidence", "decision"):
            for e in d[layer]:
                lines.append(f"- {layer} check failed: {e}")
        for n in d["notes"]:
            lines.append(f"- note: {n}")
        for i in (j.get("issues") or [])[:4]:
            lines.append(f"- judge issue: {i}")
        if not (d["format"] or d["evidence"] or d["decision"]):
            lines.append("- Deterministic checks passed: real citations published by as_of, eligible scopes only, caps/ad limits/budget respected, secondary limit met for every funded pair.")
        lines.append("")
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
