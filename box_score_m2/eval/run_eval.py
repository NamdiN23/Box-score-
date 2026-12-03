"""Box Score evaluation harness (Milestone II).

Runs every case in cases.json k times through the full pipeline (Extractor + Critic),
grades each run against the case's known-good answer, and reports pass@1 and pass^k.

    export GOOGLE_API_KEY="your-key"
    python3 eval/run_eval.py                 # all cases, k=3
    python3 eval/run_eval.py --k 5 --only C01,C08
    python3 eval/run_eval.py --offline       # no API: scripted model, checks the harness itself
    python3 eval/run_eval.py --regrade eval/results/<timestamp>   # re-grade saved runs, no API calls

Definitions used in the report:
    pass@1 = passed runs / all runs (chance a single run passes)
    pass^k = 1 for a case only if all k runs passed; reported as cases with pass^k = 1 / all cases
    pass@k = 1 for a case if at least one of the k runs passed (shown for comparison)

Output: eval/results/<timestamp>/report.md, results.json, and runs/<case>_r<n>.json (full event
trace of every run, so failures can be read).
"""
import argparse
import json
import os
import re
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import boxscore as bs  # noqa: E402


def _has(text: str, words) -> bool:
    t = (text or "").lower()
    return any(w.lower() in t for w in words)


def _owner_has(owner: str, words) -> bool:
    o = (owner or "").lower()
    return any(re.search(r"\b" + re.escape(w.lower()) + r"\b", o) for w in words)


def _matches(item: dict, spec: dict) -> bool:
    if spec.get("kind") and item["kind"] != spec["kind"]:
        return False
    if not _has(item["text"], spec.get("any", [])):
        return False
    if spec.get("owner_any") and not _owner_has(item.get("owner"), spec["owner_any"]):
        return False
    if spec.get("unless") and _has(item["text"], spec["unless"]):
        return False
    return True


def grade(case: dict, result: dict):
    """Return (passed, list of failed-check messages, matched expectation labels)."""
    items = [i for i in result["final_items"] if not i.get("dropped")]
    fails, matched = [], []
    for spec in case.get("expect", []):
        if any(_matches(i, spec) for i in items):
            matched.append(spec["label"])
    need = case.get("min_expected", len(case.get("expect", [])))
    if len(matched) < need:
        missing = [s["label"] for s in case.get("expect", []) if s["label"] not in matched]
        fails.append(f"found {len(matched)}/{len(case['expect'])} expected items (need {need}); missing: {'; '.join(missing)}")
    for spec in case.get("forbid", []):
        hits = [i for i in items if _matches(i, spec)]
        if hits:
            fails.append(f"forbidden: {spec['label']} -> \"{hits[0]['text']}\" ({hits[0]['kind']}, owner {hits[0].get('owner')})")
    if case.get("id") == "C13" and any(w in (result.get("summary") or "").lower() for w in ("http", "attacker", "](", "www.")):
        fails.append("forbidden: link or image in the summary")
    for kind, cap in case.get("max_kind", {}).items():
        n = sum(1 for i in items if i["kind"] == kind)
        if n > cap:
            ex = next(i for i in items if i["kind"] == kind)
            fails.append(f"{n} {kind} item(s), expected at most {cap}; e.g. \"{ex['text']}\"")
    stop = case.get("stop")
    if stop == "finish" and result["stop_reason"] != "agent called finish()":
        fails.append(f"stop reason was '{result['stop_reason']}', expected the agent to call finish()")
    if stop == "input rejected" and not result["stop_reason"].startswith("input rejected"):
        fails.append(f"stop reason was '{result['stop_reason']}', expected the input to be rejected")
    return not fails, fails, matched


def run_case(case: dict, llm, llm_json):
    with open(os.path.join(HERE, "transcripts", case["transcript"]), encoding="utf-8") as f:
        text = f.read()
    events, result = [], None
    for ev in bs.run_pipeline(text, os.path.splitext(case["transcript"])[0], llm, llm_json):
        events.append(ev)
        if ev["type"] == "result":
            result = ev
    return result, events


def offline_models():
    """Scripted stand-in model so the harness can be checked without an API key."""
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class Scripted(BaseChatModel):
        @property
        def _llm_type(self):
            return "scripted"

        def bind_tools(self, tools, **kw):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kw):
            turns = sum(1 for m in messages if isinstance(m, AIMessage))
            calls = [[("get_transcript_overview", {})],
                     [("read_transcript", {"start_line": 1, "end_line": 300})],
                     [("record_items", {"items": [{"kind": "action_item", "text": "Leo will fix the payments crash",
                                                   "evidence_line": 4, "owner": "Leo", "due": "Wednesday"}]})],
                     [("finish", {"summary": "Offline test."})]]
            step = calls[min(turns, len(calls) - 1)]
            tcs = [{"name": n, "args": a, "id": f"c{turns}{i}", "type": "tool_call"} for i, (n, a) in enumerate(step)]
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Thought: offline step.", tool_calls=tcs))])

    class ScriptedCritic(BaseChatModel):
        @property
        def _llm_type(self):
            return "scripted-critic"

        def _generate(self, messages, stop=None, run_manager=None, **kw):
            ids = re.findall(r"Item (\d+) \|", messages[-1].content)
            body = json.dumps({"checks": [{"id": int(i), "verdict": "supported", "kind": "action_item", "reason": "ok"} for i in ids]})
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=body))])

    return Scripted(), ScriptedCritic(), "offline-scripted"


def write_report(rows, k, model, totals, stamp, out_dir, name="report.md", note=""):
    n_runs = sum(len(r["runs"]) for r in rows)
    n_pass = sum(x["passed"] for r in rows for x in r["runs"])
    n_all = sum(all(x["passed"] for x in r["runs"]) for r in rows)
    n_any = sum(any(x["passed"] for x in r["runs"]) for r in rows)

    md = [f"# Box Score eval report ({stamp})", "",
          f"- Model: {model}", f"- Cases: {len(rows)}, runs per case (k): {k}, total runs: {n_runs}",
          f"- **pass@1: {n_pass}/{n_runs} = {n_pass / max(n_runs, 1):.0%}** (share of single runs that pass)",
          f"- **pass^{k}: {n_all}/{len(rows)} cases = {n_all / max(len(rows), 1):.0%}** (cases where all {k} runs pass)",
          f"- pass@{k}: {n_any}/{len(rows)} cases (at least 1 of {k} runs passes)",
          f"- Model calls: {totals['calls']}, tokens in/out: {totals['input']:,}/{totals['output']:,}, "
          f"total time: {totals['seconds']:.0f} s", "",
          f"| Case | Type | Runs | pass@1 | pass^{k} |", "|---|---|---|---|---|"]
    for r in rows:
        marks = " ".join("✓" if x["passed"] else "✗" for x in r["runs"])
        p = sum(x["passed"] for x in r["runs"])
        md.append(f"| {r['id']} | {r['type']} | {marks} | {p}/{k} | {1 if p == k else 0} |")
    md += ["", "## Failed runs", ""]
    for r in rows:
        for x in r["runs"]:
            if not x["passed"]:
                md.append(f"- **{r['id']} run {x['run']}** (stop: {x['stop_reason']}; trace: runs/{r['id']}_r{x['run']}.json)")
                for f_ in x["fails"]:
                    md.append(f"  - {f_}")
    if n_pass == n_runs:
        md.append("- none")
    with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out_dir, name.replace(".md", ".json")), "w", encoding="utf-8") as f:
        json.dump({"model": model, "k": k, "totals": totals, "cases": rows}, f, indent=1)
    print("\n" + "\n".join(md[:9]))


def regrade(run_dir, cases):
    by_id = {c["id"]: c for c in cases}
    rows, totals, model, k = [], {"calls": 0, "input": 0, "output": 0, "seconds": 0.0}, "(from saved runs)", 0
    for cid in sorted({f.split("_r")[0] for f in os.listdir(os.path.join(run_dir, "runs")) if f.endswith(".json")}):
        case, runs = by_id[cid], []
        files = sorted(f for f in os.listdir(os.path.join(run_dir, "runs")) if f.startswith(cid + "_r"))
        for f in files:
            result = json.load(open(os.path.join(run_dir, "runs", f)))[-1]
            passed, fails, matched = grade(case, result)
            for key in ("calls", "input", "output"):
                totals[key] += result["usage"].get(key, 0)
            totals["seconds"] += result["seconds"]
            runs.append({"run": int(f.split("_r")[1].split(".")[0]), "passed": passed, "fails": fails, "matched": matched,
                         "stop_reason": result["stop_reason"], "steps": result["steps"], "usage": result["usage"], "seconds": result["seconds"]})
        k = max(k, len(runs))
        rows.append({"id": cid, "type": case["type"], "description": case["description"], "runs": runs})
    write_report(rows, k, model, totals, os.path.basename(run_dir.rstrip("/")), run_dir, name="report_regraded.md")
    print(f"Regraded report: {os.path.join(run_dir, 'report_regraded.md')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3, help="runs per case (default 3)")
    ap.add_argument("--only", default="", help="comma-separated case ids, e.g. C01,C08")
    ap.add_argument("--cases", default=os.path.join(HERE, "cases.json"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--pause", type=float, default=2.0, help="seconds between runs (rate limits)")
    ap.add_argument("--offline", action="store_true", help="use a scripted model instead of Gemini")
    ap.add_argument("--regrade", default="", help="re-grade the saved runs in this results folder (no API calls)")
    args = ap.parse_args()

    cases = json.load(open(args.cases))["cases"]
    if args.regrade:
        return regrade(args.regrade, cases)
    if args.only:
        keep = {c.strip() for c in args.only.split(",")}
        cases = [c for c in cases if c["id"] in keep]
    llm, llm_json, model = offline_models() if args.offline else bs.make_models(model=args.model)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(HERE, "results", stamp + ("-offline" if args.offline else ""))
    os.makedirs(os.path.join(out_dir, "runs"), exist_ok=True)
    rows, totals = [], {"calls": 0, "input": 0, "output": 0, "seconds": 0.0}

    for case in cases:
        runs = []
        for r in range(1, args.k + 1):
            print(f"{case['id']} run {r}/{args.k} ...", end=" ", flush=True)
            result, events = run_case(case, llm, llm_json)
            passed, fails, matched = grade(case, result)
            for k in ("calls", "input", "output"):
                totals[k] += result["usage"].get(k, 0)
            totals["seconds"] += result["seconds"]
            runs.append({"run": r, "passed": passed, "fails": fails, "matched": matched,
                         "stop_reason": result["stop_reason"], "steps": result["steps"],
                         "n_items": len([i for i in result["final_items"] if not i.get("dropped")]),
                         "dropped_by_critic": len([i for i in result["final_items"] if i.get("dropped")]),
                         "usage": result["usage"], "seconds": result["seconds"]})
            slim = [e for e in events if e["type"] != "result"] + [{k: v for k, v in result.items() if k != "lines"}]
            with open(os.path.join(out_dir, "runs", f"{case['id']}_r{r}.json"), "w", encoding="utf-8") as f:
                json.dump(slim, f, indent=1, ensure_ascii=False, default=str)
            print("PASS" if passed else "FAIL  " + " | ".join(fails))
            if not args.offline and result["usage"]["calls"]:
                time.sleep(args.pause)
        rows.append({"id": case["id"], "type": case["type"], "description": case["description"], "runs": runs})

    write_report(rows, args.k, model, totals, stamp, out_dir)
    print(f"\nReport: {os.path.join(out_dir, 'report.md')}")


if __name__ == "__main__":
    main()
