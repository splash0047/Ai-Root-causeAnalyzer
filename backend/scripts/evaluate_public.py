"""Replay fixed public reports without passing labels or final reports to early triage."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import json
from pathlib import Path
import re
import sys
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.ops.signals import rank

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "github_incidents.json"


def inputs(item):
    updates = sorted(item["incident_updates"], key=lambda u: u["created_at"])

    def clean(s):
        return " ".join(html.unescape(re.sub("<[^>]*>", " ", s)).split())

    return {
        "investigation": "\n".join(
            clean(u["body"]) for u in updates if u["status"] == "investigating"
        ),
        "retrospective": clean(updates[-1]["body"])
        if updates[-1]["status"] == "resolved"
        else "",
    }


def fingerprint(messages):
    return hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()


def fetch(case):
    ident = case["id"]
    if not re.fullmatch("[a-z0-9]{12}", ident):
        raise ValueError("Invalid report ID")
    with urlopen(
        f"https://www.githubstatus.com/api/v2/incidents/{ident}.json", timeout=30
    ) as response:
        item = json.load(response)["incident"]
    if item["id"] != ident:
        raise ValueError("Mismatched incident")
    return item


def evaluate(cases, items):
    results = []
    for case, item in zip(cases, items, strict=True):
        if case["id"] != item["id"]:
            raise ValueError("Incorrect incident order")
        messages = inputs(item)
        if fingerprint(messages) != case["sha256"]:
            raise ValueError("Report changed. Review before rescoring " + item["id"])
        row = {k: rank(v) if v else None for k, v in messages.items()}
        results.append(dict(id=item["id"], expected=case["expected"], **row))
    summary = {}
    for stage in ("investigation", "retrospective"):
        rows = [r for r in results if r[stage] is not None]
        summary[stage] = dict(
            available=len(rows),
            missing=len(results) - len(rows),
            top1=sum(r["expected"] in r[stage][:1] for r in rows),
            top3=sum(r["expected"] in r[stage][:3] for r in rows),
            abstained=sum(not r[stage] for r in rows),
        )
    return dict(summary=summary, cases=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache",
        type=Path,
        help="Optional private local copy of the public incidents feed",
    )
    args = parser.parse_args()
    cases = json.loads(MANIFEST.read_text())
    if args.cache:
        data = {d["id"]: d for d in json.loads(args.cache.read_text())["incidents"]}
        items = [data[c["id"]] for c in cases]
    else:
        with ThreadPoolExecutor(3) as pool:
            items = list(pool.map(fetch, cases))
    output = evaluate(cases, items)
    output["development"] = evaluate(cases[:26], items[:26])["summary"]
    output["additional"] = evaluate(cases[26:], items[26:])["summary"]
    print(json.dumps(output, indent=2))
