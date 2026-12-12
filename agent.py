"""Campaign-plan agent: an LLM (Gemini or Claude) drives a tool loop over the archive and submits a
plan that a deterministic validator must accept before it is written."""
import base64
import functools
import json
import re
import os
import threading
import time
from pathlib import Path

from dotenv import load_dotenv

import tools

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")
BACKEND = os.environ.get("LLM_BACKEND") or ("gemini" if os.environ.get("GEMINI_API_KEY") else "anthropic")
MODEL = os.environ.get("AGENT_MODEL") or {"gemini": "gemini-3.5-flash-lite", "anthropic": "claude-opus-5-5"}[BACKEND]
EFFORT = os.environ.get("AGENT_EFFORT", "medium")
# Judge runs on a different model so it has its own free-tier quota and is not grading itself.
JUDGE_MODEL = os.environ.get("JUDGE_MODEL") or {"gemini": "gemini-3.1-flash-lite", "anthropic": "claude-sonnet-5-5"}[BACKEND]
MAX_TURNS = 14
TRACES = HERE / "traces"
USAGE_LOG = HERE / "runs" / "usage.jsonl"
CREATIVE_CACHE = HERE / "cache" / "creatives"
_lock = threading.Lock()


@functools.lru_cache(maxsize=None)
def _client():
    if BACKEND == "gemini":
        from google import genai
        from google.genai import types
        return genai.Client(http_options=types.HttpOptions(
            timeout=300_000, retry_options=types.HttpRetryOptions(attempts=8, initial_delay=4, max_delay=90)))
    import anthropic
    return anthropic.Anthropic(max_retries=6)

SYSTEM = (HERE / "prompts" / "system.md").read_text(encoding="utf-8")

TOOLS = [
    {"name": "get_case_context",
     "description": "Request fields, the campaign brief, every scope for the case (eligibility, caps, market, audience, language, placement) and the campaign's ad catalog (client and peer copy, CTA, media path). Call this first.",
     "input_schema": {"type": "object", "properties": {"case_id": {"type": "string"}}, "required": ["case_id"]}},
    {"name": "get_performance",
     "description": "Per scope and ad: deliveries visible by as_of, funnel/outcome reports (latest per event), secondary report counts, pending/unavailable status, ad limits, and summary metrics (spend, qualifying outcomes, cost per outcome, outcomes per $100, secondary rate, meets_limit). Records published after as_of are hidden.",
     "input_schema": {"type": "object", "properties": {"case_id": {"type": "string"}}, "required": ["case_id"]}},
    {"name": "get_ab_tests",
     "description": "Completed A/B comparisons whose arms ran in this case's scopes, with assignment, what changed, what was held fixed, and per-arm delivery metrics.",
     "input_schema": {"type": "object", "properties": {"case_id": {"type": "string"}}, "required": ["case_id"]}},
    {"name": "get_video_segments",
     "description": "Video segment playback and CTA-click counts (timestamps in ms from the start of the linked original video) for the case's deliveries, as of the cutoff.",
     "input_schema": {"type": "object", "properties": {"case_id": {"type": "string"}}, "required": ["case_id"]}},
    {"name": "get_peer_evidence",
     "description": "Peer (competitor) ads linked to the campaign with their deliveries, scopes and reports. Benchmarks only: comparable only when goal, audience and measurement window match.",
     "input_schema": {"type": "object", "properties": {"case_id": {"type": "string"}}, "required": ["case_id"]}},
    {"name": "lookup_record",
     "description": "Fetch any archive record by ID (delivery_*, outcome-report_*, secondary-report_*, ad-limit_*, ab-test_*, video-segment_*, scope_*, ad_*), including records outside the case scopes such as a 'reference extract'. Returns related reports for a delivery.",
     "input_schema": {"type": "object", "properties": {"case_id": {"type": "string"}, "record_id": {"type": "string"}}, "required": ["case_id", "record_id"]}},
    {"name": "inspect_creative",
     "description": "Look at an ad's creative. Returns copy, CTA, a cached timestamped description of the media, and (for videos with a window, or images) the actual frames so you can cite exact details. Use when a creative detail could change what you fund or test.",
     "input_schema": {"type": "object", "properties": {
         "ad_id": {"type": "string"},
         "start_s": {"type": "number", "description": "video window start (seconds), optional"},
         "end_s": {"type": "number", "description": "video window end (seconds), optional"}},
         "required": ["ad_id"]}},
    {"name": "compute_allocation",
     "description": "Deterministic budget filler. You choose the policy; it ranks fundable (scope, ad) pairs by the objective and fills them under scope caps, ad limits and the budget, and lists every rejected pair with its reason. Rejects ineligible scopes, $0 caps, pending/unavailable primary or secondary, failed secondary limits and zero-outcome cohorts automatically.",
     "input_schema": {"type": "object", "properties": {
         "case_id": {"type": "string"},
         "objective": {"type": "string", "enum": ["cost_per_outcome", "net_value", "max_confirmed_outcomes"]},
         "value_per_outcome_by_ad": {"type": "object", "additionalProperties": {"type": "number"},
                                     "description": "Per-ad net value per qualifying outcome when the request states ad-specific terms (already net of incentives)."},
         "min_outcomes": {"type": "integer", "description": "Minimum confirmed outcomes required to fund a pair, when the request sets one."},
         "exclude": {"type": "array", "items": {"type": "object", "properties": {
             "ad_id": {"type": "string"}, "scope_id": {"type": "string"}, "reason": {"type": "string"}}, "required": ["reason"]},
             "description": "Pairs, ads (omit scope_id) or scopes (omit ad_id) the request or evidence rules out."},
         "only_scopes": {"type": "array", "items": {"type": "string"}},
         "only_ads": {"type": "array", "items": {"type": "string"}}},
         "required": ["case_id"]}},
    {"name": "submit_plan",
     "description": "Submit the final plan. A validator checks eligibility, caps, budget reconciliation, the secondary limit and that every cited source exists and was published by as_of. Fix any reported errors and resubmit. decision_metrics are generated from the evidence for you.",
     "input_schema": {"type": "object", "properties": {
         "allocations": {"type": "array", "items": {"type": "object", "properties": {
             "ad_variant_id": {"type": "string"}, "scope_id": {"type": "string"}, "allocation_usd": {"type": "number"}},
             "required": ["ad_variant_id", "scope_id", "allocation_usd"]}},
         "value_per_outcome_by_ad": {"type": "object", "additionalProperties": {"type": "number"},
                                     "description": "Same per-ad values you used in compute_allocation, if any."},
         "creative_recommendations": {"type": "array", "items": {"type": "object"}},
         "comparisons": {"type": "array", "items": {"type": "object"}},
         "evidence_refs": {"type": "array", "items": {"type": "object", "properties": {
             "source_id": {"type": "string"}, "detail": {"type": "string"}}, "required": ["source_id", "detail"]}},
         "rationale": {"type": "string"}},
         "required": ["allocations", "creative_recommendations", "comparisons", "evidence_refs", "rationale"]}},
]
TOOLS[-1]["cache_control"] = {"type": "ephemeral"}


# ---------------------------------------------------------------- tool implementations

def _case_context(case_id):
    r = tools.get_request(case_id)
    return {"request": r, "brief": tools.get_brief(r["campaign_id"]),
            "scopes": tools.q("select * from case_scopes where case_id=? order by scope_id", case_id),
            "ads": tools.campaign_ads(r["campaign_id"])}


def _lookup(case_id, rid):
    as_of = tools.get_request(case_id)["as_of"]
    table = {"delivery_": ("delivery_report", "delivery_id"), "outcome-report_": ("outcome_reports", "report_id"),
             "secondary-report_": ("secondary_reports", "report_id"), "ad-limit_": ("ad_limits", "limit_id"),
             "ab-test_": ("ab_tests", "comparison_id"), "video-segment_": ("video_segment_metrics", "segment_report_id"),
             "scope_": ("case_scopes", "scope_id"), "ad_": ("ads", "ad_id")}
    for p, (t, k) in table.items():
        if rid.startswith(p):
            rows = tools.q(f"select * from {t} where {k}=?", rid)
            out = {"records": rows}
            if p == "delivery_" and rows:
                d = rows[0]
                out["scope"] = tools.q("select * from case_scopes where scope_id=?", d["scope_id"])
                out["ad"] = tools.get_ad(d["ad_id"])
                out["outcome_reports"] = tools.q("select * from outcome_reports where delivery_id=? and reported_on<=?", rid, as_of)
                out["secondary_reports"] = tools.q("select * from secondary_reports where delivery_id=? and reported_on<=?", rid, as_of)
                out["video_segments"] = tools.video_segments(rid, as_of)
            if p in ("outcome-report_", "secondary-report_", "ad-limit_", "video-segment_") and rows and rows[0]["reported_on"] > as_of:
                out = {"records": [], "note": f"{rid} is published after as_of {as_of}; not usable."}
            return out
    return {"error": f"unrecognized id {rid}"}


def _describe_media(media_path):
    """One cached VLM description per media file, shared by every case that uses it."""
    CREATIVE_CACHE.mkdir(parents=True, exist_ok=True)
    f = CREATIVE_CACHE / (media_path.replace("/", "__") + ".json")
    if f.exists():
        return json.loads(f.read_text())["description"]
    dur = tools.media_duration(media_path)
    frames = tools.media_frames(media_path, max_frames=20 if dur else 1)
    images = [(f"Frame at {t:.2f}s" if t is not None else None, b) for t, b in frames]
    prompt = (
        f"This is an ad creative ({'video, ' + format(dur, '.1f') + 's' if dur else 'still image'}). "
        "Describe it for a media buyer: for a video, a timeline with mm:ss ranges of each scene, the product, people, "
        "setting and any on-screen text quoted exactly, and when the product demo / offer / CTA first appears. "
        "For an image, the subject, product presentation, background, every visible line of text quoted exactly, "
        "and offers or badges. Be factual and concise; no recommendations.")
    text = _vlm(f"creative:{media_path}", images, prompt)
    f.write_text(json.dumps({"media_path": media_path, "duration_s": dur, "model": MODEL, "description": text}))
    return text


def _vlm(tag, images, prompt, model=None):
    """Single multimodal call (no tools) on the configured backend."""
    if BACKEND == "gemini":
        from google.genai import types
        parts = []
        for label, b in images:
            if label:
                parts.append(types.Part(text=label))
            parts.append(types.Part.from_bytes(data=b, mime_type="image/jpeg"))
        parts.append(types.Part(text=prompt))
        resp = _gemini_call([types.Content(role="user", parts=parts)], None, model)
        _log_usage(tag, resp, model)
        return resp.text or ""
    content = []
    for label, b in images:
        if label:
            content.append({"type": "text", "text": label})
        content.append(_claude_image(b))
    content.append({"type": "text", "text": prompt})
    resp = _client().messages.create(model=model or MODEL, max_tokens=4000, output_config={"effort": "low"},
                                     messages=[{"role": "user", "content": content}])
    _log_usage(tag, resp)
    return "".join(b.text for b in resp.content if b.type == "text")


def judge_call(tag, prompt, model=None):
    """Text-only model call used by the evaluator's LLM judge."""
    return _vlm(tag, [], prompt, model or JUDGE_MODEL)


def _claude_image(b):
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(b).decode()}}


def _inspect_creative(ad_id, start_s=None, end_s=None):
    """Returns (info dict, [(label, jpeg bytes)]) so each backend can attach the frames its own way."""
    ad = tools.get_ad(ad_id)
    if "error" in ad:
        return ad, []
    info = {k: ad[k] for k in ("ad_id", "brand", "ad_source", "ad_copy", "cta", "media_path")}
    if not ad["media_path"]:
        info["media"] = "none (text-only ad)"
        return info, []
    info["duration_s"] = tools.media_duration(ad["media_path"])
    info["media_description"] = _describe_media(ad["media_path"])
    images = []
    if info["duration_s"] is None or start_s is not None or end_s is not None:
        for t, b in tools.media_frames(ad["media_path"], start_s, end_s, max_frames=6):
            images.append((f"{ad_id} frame at {t:.2f}s" if t is not None else f"{ad_id} image", b))
    return info, images


def decision_metrics(case_id, values=None):
    """Primary and secondary metrics for every ad that spent in an eligible scope (computed, not written by the LLM)."""
    r = tools.get_request(case_id)
    values = values or {}
    default_val = (r["outcome_value_usd"] or 0) - (r["incentive_cost_usd"] or 0)
    out = []
    for sp in tools.scope_performance(case_id):
        if not sp["scope"]["eligible"]:
            continue
        for a in sp["ads"]:
            m = a.get("summary")
            if not m or not m["spend_usd"]:
                continue
            if r["objective"] == "net_value":
                v = values.get(a["ad_id"], default_val)
                pv = round(m["qualifying_outcomes"] * v - m["spend_usd"], 2) if m["qualifying_outcomes"] is not None else None
                prim = {"name": "net_value", "unit": "USD", "value": pv}
            elif r["objective"] == "max_confirmed_outcomes":
                prim = {"name": "confirmed_outcomes", "unit": "count", "value": m["qualifying_outcomes"]}
            else:
                prim = {"name": "cost_per_outcome", "unit": "USD", "value": m["cost_per_outcome"]}
            pstat = m["primary_status"]
            if pstat == "confirmed" and prim["value"] is None:
                pstat = "unavailable"
            prim["status"] = pstat
            out.append({"ad_variant_id": a["ad_id"], "scope": {"scope_id": sp["scope"]["scope_id"]},
                        "spend_usd": m["spend_usd"], "qualifying_outcomes": m["qualifying_outcomes"],
                        "primary": prim,
                        "secondary": {"name": r["secondary_metric"], "unit": "percent", "value": m["secondary_rate_pct"],
                                      "status": m["secondary_status"], "operator": r["secondary_operator"],
                                      "limit": r["secondary_limit_pct"], "meets_limit": m["meets_limit"]}})
    return out


PRICED_TEST = re.compile(r"\$\s?\d+[^.]*\b(arm|arms|fee|fees)\b", re.I)


def validate(case_id, plan):
    """Deterministic checks on a submitted plan. Returns a list of error strings (empty = accepted)."""
    r = tools.get_request(case_id)
    errs = []
    perf = {sp["scope"]["scope_id"]: sp for sp in tools.scope_performance(case_id)}
    per_scope, total = {}, 0.0
    for a in plan["allocations"]:
        sid, ad, amt = a["scope_id"], a["ad_variant_id"], a["allocation_usd"]
        if amt <= 0:
            errs.append(f"{ad}/{sid}: allocation must be positive; drop zero rows")
            continue
        sp = perf.get(sid)
        if not sp:
            errs.append(f"{sid} is not a scope of {case_id}")
            continue
        if not sp["scope"]["eligible"]:
            errs.append(f"{sid} is not eligible")
        rec = next((x for x in sp["ads"] if x["ad_id"] == ad), None)
        m = rec and rec.get("summary")
        if not m:
            errs.append(f"{ad} has no visible delivery in {sid}")
        elif m["meets_limit"] is not True:
            errs.append(f"{ad}/{sid}: secondary limit not confirmed as met ({m['secondary_status']}, {m['secondary_rate_pct']})")
        lim = rec and rec.get("ad_limit")
        if lim and lim["max_spend_usd"] is not None and amt > lim["max_spend_usd"] + 1e-6:
            errs.append(f"{ad}/{sid}: ${amt} exceeds ad limit {lim['limit_id']} ${lim['max_spend_usd']}")
        per_scope[sid] = per_scope.get(sid, 0) + amt
        total += amt
    for sid, amt in per_scope.items():
        cap = perf[sid]["scope"]["max_spend_usd"]
        if cap is not None and amt > cap + 1e-6:
            errs.append(f"{sid}: ${amt} exceeds scope cap ${cap}")
    if total > r["budget_usd"] + 1e-6:
        errs.append(f"allocations total ${total} exceed budget ${r['budget_usd']}")
    for ref in plan["evidence_refs"]:
        ok, why = tools.source_exists(ref["source_id"], case_id)
        if not ok:
            errs.append(f"evidence_ref {ref['source_id']}: {why} (cutoff {r['as_of']})")
    for c in plan["comparisons"]:
        st = c.get("status")
        if st not in ("analyzed", "proposed"):
            errs.append("comparison status must be 'analyzed' or 'proposed'")
        if st == "analyzed" and not tools.q("select 1 from ab_tests where comparison_id=? and reported_on<=?", c.get("comparison_id"), r["as_of"]):
            errs.append(f"analyzed comparison {c.get('comparison_id')} is not a completed test visible by as_of")
        if st == "proposed" and (c.get("comparison_id") is not None or not c.get("decision_rule")):
            errs.append("proposed comparison needs comparison_id null and a decision_rule")
        for k in ("arms", "varied", "held_fixed"):
            if not isinstance(c.get(k), list) or not all(isinstance(x, str) for x in c.get(k, [])):
                errs.append(f"comparison {k} must be a list of strings")
    if PRICED_TEST.search(r["question"]):
        for c in plan["comparisons"]:
            if c.get("status") == "proposed":
                for k in ("estimated_cost_usd", "available_for_test_usd", "fits_budget"):
                    if k not in c:
                        errs.append(f"the request prices the test: proposed comparison needs {k}")
    for cr in plan["creative_recommendations"]:
        if not {"ad_variant_id", "element", "proposed_change"} <= cr.keys():
            errs.append("creative recommendation needs ad_variant_id (or null), element and proposed_change")
    return errs


def _run_tool(case_id, name, args):
    args = dict(args)
    if name == "get_case_context":
        return _case_context(case_id)
    if name == "get_performance":
        return tools.scope_performance(case_id)
    if name == "get_ab_tests":
        return tools.ab_tests_for_case(case_id)
    if name == "get_video_segments":
        return tools.video_segments_for_case(case_id)
    if name == "get_peer_evidence":
        r = tools.get_request(case_id)
        return tools.peer_evidence(r["campaign_id"], r["as_of"])
    if name == "lookup_record":
        return _lookup(case_id, args["record_id"])
    if name == "compute_allocation":
        args.pop("case_id", None)
        return tools.allocate(case_id, **args)
    raise ValueError(f"unknown tool {name}")


class _Session:
    """Backend-neutral handling of one tool call: returns (text result, [(label, image bytes)])."""

    def __init__(self, case_id):
        self.case_id, self.row, self.attempts = case_id, None, 0
        self.trace = {"case_id": case_id, "backend": BACKEND, "model": MODEL, "effort": EFFORT, "steps": []}

    def call(self, name, args):
        args = json.loads(json.dumps(args or {}, default=str))
        self.trace["steps"].append({"tool_call": name, "args": args})
        if name == "submit_plan":
            self.attempts += 1
            plan = {"allocations": [], "creative_recommendations": [], "comparisons": [], "evidence_refs": [],
                    "rationale": "", **args}
            try:
                errs = validate(self.case_id, plan)
            except Exception as e:  # malformed plan shape
                errs = [f"plan could not be read: {e!r}"]
            if errs and self.attempts < 3:
                text = "REJECTED. Fix and resubmit:\n- " + "\n- ".join(errs)
            else:
                self.row = _to_row(self.case_id, plan, errs)
                text = "ACCEPTED" if not errs else "ACCEPTED WITH UNRESOLVED ERRORS: " + "; ".join(errs)
            self.trace["steps"].append({"submit": plan, "validator_errors": errs})
            return text, []
        try:
            if name == "inspect_creative":
                out, images = _inspect_creative(args["ad_id"], args.get("start_s"), args.get("end_s"))
            else:
                out, images = _run_tool(self.case_id, name, args), []
            text = json.dumps(out, default=str, ensure_ascii=False, separators=(",", ":"))
        except Exception as e:  # tool errors go back to the model, not up the stack
            text, images = f"error: {e!r}", []
        self.trace["steps"].append({"tool_result": name, "chars": len(text), "images": [l for l, _ in images],
                                    "content": text[:4000]})
        return text, images

    def finish(self):
        self.trace["final_row"] = self.row
        TRACES.mkdir(exist_ok=True)
        (TRACES / f"{self.case_id}.json").write_text(json.dumps(self.trace, default=str, ensure_ascii=False, indent=1))
        return self.row


# ---------------------------------------------------------------- loops

def _log_usage(tag, resp, model=None):
    if BACKEND == "gemini":
        u = resp.usage_metadata
        rec = {"tag": tag, "model": model or MODEL, "input_tokens": u.prompt_token_count or 0,
               "output_tokens": (u.candidates_token_count or 0) + (u.thoughts_token_count or 0),
               "thinking_tokens": u.thoughts_token_count or 0,
               "cache_read_input_tokens": u.cached_content_token_count or 0, "cache_creation_input_tokens": 0}
    else:
        u = resp.usage
        rec = {"tag": tag, "model": resp.model, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
               "cache_read_input_tokens": u.cache_read_input_tokens or 0,
               "cache_creation_input_tokens": u.cache_creation_input_tokens or 0}
    rec["ts"] = time.time()
    USAGE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with _lock, open(USAGE_LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")


class QuotaExhausted(RuntimeError):
    """Daily API quota is used up; stop the run and resume later."""


PREFETCH = ["get_case_context", "get_performance", "get_ab_tests", "get_video_segments"]


def kickoff(s):
    """First message: the core evidence, retrieved by the harness through the same tools the model can call.
    Saves ~6 model round trips per case; the model still calls tools for creatives, peers, records and the allocation."""
    parts = [f"Plan case_id {s.case_id}. The core evidence tools were already run for you; their results follow. "
             "Use further tools as needed (inspect_creative, get_peer_evidence, lookup_record), then compute_allocation, then submit_plan."]
    for name in PREFETCH:
        text, _ = s.call(name, {"case_id": s.case_id})
        parts.append(f"<{name}>\n{text}\n</{name}>")
    return "\n\n".join(parts)


def run_case(case_id):
    """Run the agent on one request. Returns the output row dict and writes a trace."""
    s = _Session(case_id)
    (_loop_gemini if BACKEND == "gemini" else _loop_anthropic)(s)
    return s.finish()


def _loop_anthropic(s):
    messages = [{"role": "user", "content": kickoff(s)}]
    for _ in range(MAX_TURNS):
        resp = _client().messages.create(
            model=MODEL, max_tokens=16000, system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
            tools=TOOLS, messages=messages, output_config={"effort": EFFORT}, cache_control={"type": "ephemeral"})
        _log_usage(s.case_id, resp)
        if resp.stop_reason == "refusal":
            s.trace["steps"].append({"refusal": str(resp.stop_details)})
            return
        messages.append({"role": "assistant", "content": resp.content})
        s.trace["steps"].append({"assistant_text": [b.text for b in resp.content if b.type == "text"]})
        uses = [b for b in resp.content if b.type == "tool_use"]
        if not uses:
            messages.append({"role": "user", "content": "Call submit_plan with your final plan."})
            continue
        results = []
        for u in uses:
            text, images = s.call(u.name, u.input)
            content = [{"type": "text", "text": text}]
            for label, b in images:
                content += [{"type": "text", "text": label}, _claude_image(b)]
            results.append({"type": "tool_result", "tool_use_id": u.id, "content": content})
        messages.append({"role": "user", "content": results})
        if s.row:
            return


@functools.lru_cache(maxsize=None)
def _gemini_tools():
    from google.genai import types
    return [types.Tool(function_declarations=[
        types.FunctionDeclaration(name=t["name"], description=t["description"], parameters_json_schema=t["input_schema"])
        for t in TOOLS])]


def _gemini_call(contents, tools_, model=None):
    from google.genai import types
    cfg = types.GenerateContentConfig(system_instruction=SYSTEM if tools_ else None, tools=tools_,
                                      automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
    delay = 15
    for attempt in range(8):  # free-tier quota and overload errors are common; back off and retry
        try:
            return _client().models.generate_content(model=model or MODEL, contents=contents, config=cfg)
        except Exception as e:
            code = getattr(e, "code", None)
            if code == 429 and "per day" in str(e).lower():
                raise QuotaExhausted(str(e)[:300]) from e
            if code not in (429, 500, 503, 504) or attempt == 7:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 120)


def _loop_gemini(s):
    from google.genai import types
    contents = [types.Content(role="user", parts=[types.Part(text=kickoff(s))])]
    for _ in range(MAX_TURNS):
        resp = _gemini_call(contents, _gemini_tools())
        _log_usage(s.case_id, resp)
        cand = resp.candidates[0].content if resp.candidates and resp.candidates[0].content else None
        if cand is None:
            s.trace["steps"].append({"empty_response": str(resp.candidates[0].finish_reason if resp.candidates else resp.prompt_feedback)})
            contents.append(types.Content(role="user", parts=[types.Part(text="Continue. Call submit_plan with your final plan.")]))
            continue
        contents.append(cand)  # keeps thought signatures intact
        texts = [p.text for p in cand.parts or [] if p.text and not p.thought]
        if texts:
            s.trace["steps"].append({"assistant_text": texts})
        calls = [p.function_call for p in cand.parts or [] if p.function_call]
        if not calls:
            contents.append(types.Content(role="user", parts=[types.Part(text="Call submit_plan with your final plan.")]))
            continue
        parts, extra = [], []
        for fc in calls:
            text, images = s.call(fc.name, fc.args)
            parts.append(types.Part(function_response=types.FunctionResponse(id=fc.id, name=fc.name, response={"result": text})))
            for label, b in images:
                extra += [types.Part(text=label), types.Part.from_bytes(data=b, mime_type="image/jpeg")]
        contents.append(types.Content(role="user", parts=parts + extra))
        if s.row:
            return


def _to_row(case_id, plan, errs):
    r = tools.get_request(case_id)
    allocs = [{"ad_variant_id": a["ad_variant_id"], "scope": {"scope_id": a["scope_id"]},
               "allocation_usd": tools._num(round(a["allocation_usd"], 2))} for a in plan["allocations"] if a["allocation_usd"] > 0]
    unalloc = tools._num(round(r["budget_usd"] - sum(a["allocation_usd"] for a in allocs), 2))
    j = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":"))
    return {"case_id": case_id, "allocations_json": j(allocs), "unallocated_budget_usd": unalloc,
            "decision_metrics_json": j(decision_metrics(case_id, plan.get("value_per_outcome_by_ad"))),
            "creative_recommendations_json": j(plan["creative_recommendations"]),
            "comparisons_json": j(plan["comparisons"]), "evidence_refs_json": j(plan["evidence_refs"]),
            "rationale": " ".join(plan["rationale"].split())}
