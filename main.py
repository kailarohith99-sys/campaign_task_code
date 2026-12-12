"""Run the campaign agent over a request file and write output.csv.

    python3 code/main.py                               # 500 scored requests -> ./output.csv
    python3 code/main.py --input sample_marketing_requests.csv --output code/runs/sample_output.csv
    python3 code/main.py --cases case_01,case_05       # subset
Finished cases are cached in code/runs/rows/ so an interrupted run resumes; pass --fresh to redo them.
"""
import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agent  # noqa: E402
import tools  # noqa: E402

HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="marketing_requests.csv")
    ap.add_argument("--output", default=str(HERE.parent / "output.csv"))
    ap.add_argument("--cases", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()

    ids = [r["case_id"] for r in csv.DictReader(open(tools.DATA / a.input, encoding="utf-8"))]
    if a.cases:
        want = set(a.cases.split(","))
        ids = [i for i in ids if i in want]
    rows_dir = HERE / "runs" / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)

    stop = []

    def one(cid):
        f = rows_dir / f"{cid}.json"
        if f.exists() and not a.fresh:
            return cid, json.loads(f.read_text())
        if stop:
            return cid, None
        try:
            row = agent.run_case(cid)
        except agent.QuotaExhausted as e:
            stop.append(str(e))
            return cid, None
        if row:
            f.write_text(json.dumps(row, ensure_ascii=False))
        return cid, row

    rows, failed = {}, []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(one, c) for c in ids]
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                cid, row = fu.result()
            except Exception as e:
                import traceback; traceback.print_exception(e, file=sys.stderr)
                continue
            if row:
                rows[cid] = row
            else:
                failed.append(cid)
            print(f"[{i}/{len(ids)}] {cid} {'ok' if row else 'NO PLAN'}", flush=True)

    with open(a.output, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER, lineterminator="\n")
        w.writeheader()
        for cid in ids:
            if cid in rows:
                w.writerow(rows[cid])
    print(f"wrote {len(rows)} rows to {a.output}; missing: {len(set(ids) - set(rows))}")
    if stop:
        print(f"STOPPED: daily API quota exhausted. Rerun the same command later to resume.\n{stop[0]}")
    return 0 if len(rows) == len(ids) else 1


if __name__ == "__main__":
    sys.exit(main())
