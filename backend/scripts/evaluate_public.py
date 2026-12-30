"""Replay fixed public reports without passing labels or final reports to early triage."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import json
from pathlib import Path
import re
import sys
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.ops.signals import rank

ROOT = Path(__file__).resolve().parent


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
    for attempt in range(3):
        try:
            with urlopen(
                f"https://www.githubstatus.com/api/v2/incidents/{ident}.json",
                timeout=30,
            ) as response:
                item = json.load(response)["incident"]
            break
        except (URLError, TimeoutError) as exc:
            if attempt == 2 or (
                isinstance(exc, HTTPError) and exc.code != 429 and exc.code < 500
            ):
                raise
            sleep(2 ** (attempt + 1))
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
            incorrect=sum(
                bool(r[stage]) and r[stage][0] != r["expected"] for r in rows
            ),
        )
    return dict(summary=summary, cases=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache",
        type=Path,
        help="Optional private local copy of the public incidents feed",
    )
    parser.add_argument(
        "--cohort", choices=["incidents", "additional", "holdout"], default="incidents"
    )
    args = parser.parse_args()
    cases = json.loads((ROOT / f"github_{args.cohort}.json").read_text())
    if args.cache:
        data = {d["id"]: d for d in json.loads(args.cache.read_text())["incidents"]}
        items = [data[c["id"]] for c in cases]
    else:
        with ThreadPoolExecutor(3) as pool:
            items = list(pool.map(fetch, cases))
    output = evaluate(cases, items)
    output["cohort"] = args.cohort
    print(json.dumps(output, indent=2))
