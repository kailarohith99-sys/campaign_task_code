"""Evidence tools: read-only access to the campaign archive with the as_of cutoff applied.

Every function returns plain JSON-able dicts that carry source IDs, so the agent can cite them.
"""
import csv
import json
import sqlite3
import threading
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "dataset"
DBS = ["ab_tests", "ad_limits", "ads", "case_scopes", "delivery_report",
       "outcome_reports", "secondary_reports", "video_segment_metrics"]


_local = threading.local()


def _conn():
    """One connection per thread: sqlite connections are not safe to share across worker threads."""
    if getattr(_local, "c", None):
        return _local.c
    c = sqlite3.connect("file::memory:", uri=True)
    for n in DBS:
        c.execute(f"attach database 'file:{DATA / (n + '.sqlite')}?mode=ro' as {n}")
    c.row_factory = sqlite3.Row
    _local.c = c
    return c


def q(sql, *args):
    return [dict(r) for r in _conn().execute(sql, args)]


@lru_cache(maxsize=None)
def requests(path=None):
    rows = {}
    for f in ([path] if path else ["marketing_requests.csv", "sample_marketing_requests.csv"]):
        for r in csv.DictReader(open(DATA / f, encoding="utf-8")):
            rows[r["case_id"]] = r
    return rows


def get_request(case_id):
    r = dict(requests()[case_id])
    for k in ("budget_usd", "outcome_value_usd", "incentive_cost_usd", "secondary_limit_pct"):
        r[k] = float(r[k]) if r.get(k) not in (None, "") else None
    return r


def get_brief(campaign_id):
    for p in (DATA / "campaign_briefs").glob("*.md"):
        t = p.read_text(encoding="utf-8")
        if f"`{campaign_id}`" in t:
            return {"source_id": f"brief:{p.stem}", "text": t}
    return {"error": f"no brief for {campaign_id}"}


def _latest(rows, key):
    """Keep the most recent report per key (rows already filtered to reported_on <= as_of)."""
    out = {}
    for r in sorted(rows, key=lambda r: r["reported_on"]):
        out[key(r)] = r
    return out


def _secondary_ok(rate, op, limit):
    if rate is None:
        return None
    return rate <= limit + 1e-9 if op == "<=" else rate >= limit - 1e-9


def scope_performance(case_id):
    """Per (scope, ad) evidence table for a case, as of the request cutoff.

    Includes every scope of the case (eligible or not) so the agent can explain exclusions.
    """
    r = get_request(case_id)
    as_of, ev, sm = r["as_of"], r["success_event"], r["secondary_metric"]
    scopes = q("select * from case_scopes where case_id=? order by scope_id", case_id)
    out = []
    for s in scopes:
        dels = q("select * from delivery_report where scope_id=? order by delivery_date, delivery_id", s["scope_id"])
        by_ad = {}
        for d in dels:
            by_ad.setdefault(d["ad_id"], []).append(d)
        limits = q("select * from ad_limits where scope_id=? and reported_on<=? order by reported_on",
                   s["scope_id"], as_of)
        lim_by_ad = _latest(limits, lambda x: x["ad_id"])
        ads = []
        for ad_id, ds in by_ad.items():
            ads.append(_ad_metrics(ad_id, ds, r, as_of, ev, sm, lim_by_ad.get(ad_id)))
        # ad limits for ads that never delivered in this scope still matter
        for ad_id, lim in lim_by_ad.items():
            if ad_id not in by_ad:
                ads.append({"ad_id": ad_id, "deliveries": [], "ad_limit": lim, "note": "no delivery in scope"})
        out.append({"scope": s, "ads": ads,
                    "future_limits": q("select * from ad_limits where scope_id=? and reported_on>?",
                                       s["scope_id"], as_of) and "some ad-limit records are published after as_of (hidden)"})
    return out


def _ad_metrics(ad_id, ds, r, as_of, ev, sm, lim):
    visible = [d for d in ds if d["delivery_date"] <= as_of]
    rec = {"ad_id": ad_id, "deliveries": [], "ad_limit": lim}
    tot = {"spend": 0.0, "outcomes": 0, "num": 0, "den": 0}
    status_o, status_s = "confirmed", "confirmed"
    for d in visible:
        orep = q("select * from outcome_reports where delivery_id=? and reported_on<=? order by reported_on",
                 d["delivery_id"], as_of)
        srep = q("select * from secondary_reports where delivery_id=? and reported_on<=? and metric=? order by reported_on",
                 d["delivery_id"], as_of, sm)
        latest = _latest(orep, lambda x: x["event"])
        o = latest.get(ev)
        s = srep[-1] if srep else None
        future_s = q("select report_id, reported_on, numerator, denominator from secondary_reports where delivery_id=? and metric=? and reported_on>?",
                     d["delivery_id"], sm, as_of)
        dd = {**d,
              "funnel_and_outcomes": [{k: x[k] for k in ("report_id", "event", "stage", "count", "reported_on", "settles_on", "measurement_definition")} for x in latest.values()],
              "primary_report": o and {k: o[k] for k in ("report_id", "count", "reported_on", "settles_on")},
              "secondary_report": s and {k: s[k] for k in ("report_id", "numerator", "denominator", "window_days", "reported_on", "settles_on")},
              "secondary_publishes_after_as_of": bool(future_s)}
        rec["deliveries"].append(dd)
        tot["spend"] += d["spend_usd"]
        if o is None:
            status_o = "unavailable"
        elif o["count"] is None:
            status_o = "pending" if status_o == "confirmed" else status_o
        else:
            tot["outcomes"] += o["count"]
        if s is None:
            status_s = "unavailable"
        elif s["numerator"] is None:
            status_s = "pending" if status_s == "confirmed" else status_s
        else:
            tot["num"] += s["numerator"]; tot["den"] += s["denominator"]
    hidden = [d["delivery_id"] for d in ds if d["delivery_date"] > as_of]
    if hidden:
        rec["deliveries_after_as_of"] = hidden
    spend, n = tot["spend"], tot["outcomes"]
    rate = round(100 * tot["num"] / tot["den"], 2) if status_s == "confirmed" and tot["den"] else None
    if status_s == "confirmed" and not tot["den"]:
        status_s = "unavailable"
    val = r.get("outcome_value_usd")
    inc = r.get("incentive_cost_usd") or 0
    rec["summary"] = {
        "spend_usd": round(spend, 2),
        "qualifying_outcomes": n if status_o == "confirmed" else None,
        "primary_status": status_o if visible else "unavailable",
        "cost_per_outcome": round(spend / n, 2) if status_o == "confirmed" and n else None,
        "outcomes_per_100usd": round(100 * n / spend, 2) if status_o == "confirmed" and spend else None,
        "net_value": round(n * (val - inc) - spend, 2) if val is not None and status_o == "confirmed" else None,
        "secondary_numerator": tot["num"] if status_s == "confirmed" else None,
        "secondary_denominator": tot["den"] if status_s != "unavailable" else None,
        "secondary_rate_pct": rate,
        "secondary_status": status_s if visible else "unavailable",
        "meets_limit": _secondary_ok(rate, r["secondary_operator"], r["secondary_limit_pct"]),
    }
    return rec


def get_ad(ad_id):
    rows = q("select * from ads where ad_id=?", ad_id)
    return rows[0] if rows else {"error": f"unknown ad {ad_id}"}


def campaign_ads(campaign_id):
    return q("select * from ads where campaign_id=? order by ad_id", campaign_id)


def ab_tests_for_case(case_id):
    """Completed A/B tests whose arms ran in this case's scopes (or on its ads), with arm metrics."""
    r = get_request(case_id)
    ids = [x["comparison_id"] for x in q(
        """select distinct a.comparison_id from ab_tests a join delivery_report d using(delivery_id)
           join case_scopes s using(scope_id) where s.case_id=?""", case_id)]
    return [ab_test(cid, r) for cid in ids]


def ab_test(comparison_id, r):
    rows = q("select * from ab_tests where comparison_id=? order by arm_id, delivery_id", comparison_id)
    arms = {}
    for x in rows:
        d = q("select * from delivery_report where delivery_id=?", x["delivery_id"])[0]
        a = arms.setdefault(x["arm_id"], {"arm_id": x["arm_id"], "assignment_method": x["assignment_method"],
                                          "changed_element": x["changed_element"], "held_fixed": x["held_fixed"],
                                          "reported_on": x["reported_on"], "deliveries": []})
        a["deliveries"].append(_ad_metrics(d["ad_id"], [d], r, r["as_of"], r["success_event"], r["secondary_metric"], None)
                               | {"scope_id": d["scope_id"]})
    visible = all(a["reported_on"] <= r["as_of"] for a in arms.values())
    return {"comparison_id": comparison_id, "completed_by_as_of": visible, "arms": list(arms.values())}


def video_segments(delivery_id, as_of):
    return q("select * from video_segment_metrics where delivery_id=? and reported_on<=? order by segment_start_ms",
             delivery_id, as_of)


def video_segments_for_case(case_id):
    r = get_request(case_id)
    return q("""select v.*, d.ad_id, d.scope_id from video_segment_metrics v join delivery_report d using(delivery_id)
                join case_scopes s using(scope_id) where s.case_id=? and v.reported_on<=?
                order by v.delivery_id, v.segment_start_ms""", case_id, r["as_of"])


def peer_evidence(campaign_id, as_of):
    """Peer ads for the campaign with their delivery and outcome records (benchmarks only)."""
    peers = q("select * from ads where campaign_id=? and ad_source='peer'", campaign_id)
    for p in peers:
        p["deliveries"] = q("""select d.*, s.country, s.region, s.audience, s.platform, s.channel from delivery_report d
                               join case_scopes s using(scope_id) where d.ad_id=? and d.delivery_date<=?""", p["ad_id"], as_of)
        for d in p["deliveries"]:
            d["reports"] = q("select * from outcome_reports where delivery_id=? and reported_on<=?", d["delivery_id"], as_of)
            d["secondary"] = q("select * from secondary_reports where delivery_id=? and reported_on<=?", d["delivery_id"], as_of)
    return peers


if __name__ == "__main__":
    import sys
    print(json.dumps(scope_performance(sys.argv[1] if len(sys.argv) > 1 else "case_01"), indent=1, default=str)[:6000])


# ---------------------------------------------------------------- allocation

def _efficiency(objective, m, value):
    """Sort key (lower is better) and a human-readable score for one (scope, ad) candidate."""
    if objective == "net_value":
        net = m["qualifying_outcomes"] * value - m["spend_usd"]
        return -net / m["spend_usd"], {"net_value": round(net, 2), "net_per_usd": round(net / m["spend_usd"], 2)}
    if objective == "max_confirmed_outcomes":
        return -m["outcomes_per_100usd"], {"outcomes_per_100usd": m["outcomes_per_100usd"]}
    return m["cost_per_outcome"], {"cost_per_outcome": m["cost_per_outcome"]}


def allocate(case_id, objective=None, value_per_outcome_by_ad=None, min_outcomes=0,
             exclude=None, only_scopes=None, only_ads=None, budget_usd=None):
    """Rank fundable (scope, ad) pairs and fill them greedily under scope caps, ad limits and budget.

    The agent decides the policy (objective, exclusions, minimum evidence, per-ad values);
    this function only does the arithmetic so caps and the budget always reconcile.
    """
    r = get_request(case_id)
    objective = objective or r["objective"]
    budget = r["budget_usd"] if budget_usd is None else budget_usd
    excl = {(e.get("ad_id"), e.get("scope_id")): e.get("reason", "") for e in (exclude or [])}
    vals = value_per_outcome_by_ad or {}
    default_val = (r["outcome_value_usd"] or 0) - (r["incentive_cost_usd"] or 0)
    cands, rejected = [], []
    for sp in scope_performance(case_id):
        s = sp["scope"]
        for a in sp["ads"]:
            m, sid, ad = a.get("summary"), s["scope_id"], a["ad_id"]
            why = None
            if not s["eligible"]:
                why = "scope not eligible"
            elif s["max_spend_usd"] == 0:
                why = "scope cap is $0"
            elif only_scopes and sid not in only_scopes:
                why = "scope not requested"
            elif only_ads and ad not in only_ads:
                why = "ad not requested"
            elif (ad, sid) in excl or (ad, None) in excl or (None, sid) in excl:
                why = "excluded by agent: " + (excl.get((ad, sid)) or excl.get((ad, None)) or excl.get((None, sid)))
            elif not m:
                why = "no delivery in scope"
            elif m["primary_status"] != "confirmed":
                why = f"primary {m['primary_status']}"
            elif not m["qualifying_outcomes"]:
                why = "zero confirmed outcomes"
            elif m["qualifying_outcomes"] < (min_outcomes or 0):
                why = f"only {m['qualifying_outcomes']} confirmed outcomes (< {min_outcomes})"
            elif m["secondary_status"] != "confirmed":
                why = f"secondary {m['secondary_status']}"
            elif not m["meets_limit"]:
                why = f"secondary {m['secondary_rate_pct']}% fails {r['secondary_operator']} {r['secondary_limit_pct']}"
            lim = a.get("ad_limit")
            if not why and lim and lim["max_spend_usd"] == 0:
                why = f"ad limit $0 ({lim['limit_id']}: {lim['reason']})"
            if why:
                rejected.append({"ad_id": ad, "scope_id": sid, "reason": why})
                continue
            key, score = _efficiency(objective, m, vals.get(ad, default_val))
            cands.append({"key": key, "ad_id": ad, "scope_id": sid, "scope_cap": s["max_spend_usd"],
                          "ad_limit_usd": lim["max_spend_usd"] if lim else None,
                          "ad_limit_id": lim["limit_id"] if lim else None, **score})
    cands.sort(key=lambda c: (c["key"], c["scope_id"], c["ad_id"]))
    left, used, allocs = budget, {}, []
    for c in cands:
        # shortcut: a scope without a published cap is treated as uncapped; the agent is told to check the brief
        room = (c["scope_cap"] if c["scope_cap"] is not None else float("inf")) - used.get(c["scope_id"], 0)
        amt = min(room, c["ad_limit_usd"] if c["ad_limit_usd"] is not None else float("inf"), left)
        amt = round(amt, 2)
        c["allocated_usd"] = max(amt, 0)
        if amt > 0:
            allocs.append({"ad_variant_id": c["ad_id"], "scope": {"scope_id": c["scope_id"]}, "allocation_usd": _num(amt)})
            used[c["scope_id"]] = used.get(c["scope_id"], 0) + amt
            left -= amt
    for c in cands:
        c.pop("key")
    return {"objective": objective, "budget_usd": budget, "ranked_candidates": cands, "rejected": rejected,
            "allocations": allocs, "unallocated_budget_usd": _num(round(left, 2))}


def _num(x):
    return int(x) if float(x).is_integer() else x


# ---------------------------------------------------------------- creatives

def media_frames(media_path, start_s=None, end_s=None, max_frames=12, width=448):
    """Return [(timestamp_s, jpeg_bytes)] for a video window, or [(None, bytes)] for an image."""
    import subprocess, tempfile
    p = DATA / media_path
    if p.suffix.lower() != ".mp4":
        return [(None, p.read_bytes())]
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                               capture_output=True, text=True, check=True).stdout.strip())
    a, b = max(0.0, start_s or 0.0), min(dur, end_s if end_s is not None else dur)
    n = max(1, min(max_frames, int((b - a) / 0.5) or 1))
    step = (b - a) / n
    out = []
    with tempfile.TemporaryDirectory() as td:
        for i in range(n):
            t = round(a + step * i + step / 2, 2)
            f = Path(td) / f"{i}.jpg"
            subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(p), "-frames:v", "1",
                            "-vf", f"scale={width}:-2", "-q:v", "4", str(f)], check=True)
            if f.exists():
                out.append((t, f.read_bytes()))
    return out


def media_duration(media_path):
    import subprocess
    p = DATA / media_path
    if p.suffix.lower() != ".mp4":
        return None
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                                capture_output=True, text=True, check=True).stdout.strip())


def source_exists(source_id, case_id):
    """True if a cited ID exists in the archive (and, for reports, was published by the cutoff)."""
    r = get_request(case_id)
    as_of = r["as_of"]
    sid = source_id.split(":")[0] if not source_id.startswith("brief:") else source_id
    checks = [
        ("outcome-report_", "select reported_on d from outcome_reports where report_id=?"),
        ("secondary-report_", "select reported_on d from secondary_reports where report_id=?"),
        ("video-segment_", "select reported_on d from video_segment_metrics where segment_report_id=?"),
        ("ab-test_", "select max(reported_on) d from ab_tests where comparison_id=? having count(*)>0"),
        ("ad-limit_", "select reported_on d from ad_limits where limit_id=?"),
        ("delivery_", "select delivery_date d from delivery_report where delivery_id=?"),
        ("scope_", "select '0000' d from case_scopes where scope_id=?"),
        ("ad_", "select '0000' d from ads where ad_id=?"),
    ]
    if sid.startswith("case_"):
        return sid == case_id, "case id"
    if sid.startswith("brief:") or sid.startswith("campaign_"):
        return True, "brief"
    if sid.startswith("media/"):
        return (DATA / sid).exists(), "media file"
    for prefix, sql in checks:
        if sid.startswith(prefix):
            rows = q(sql, sid)
            if not rows:
                return False, "unknown id"
            return rows[0]["d"] <= as_of, f"published {rows[0]['d']}"
    return False, "unrecognized id format"
