"""Conservative dependency ranking over a bounded window of trace evidence."""

from collections import defaultdict, Counter


def dependency(observed, events):
    groups = defaultdict(list)
    for e in events:
        if e.trace and e.data["kind"] == "error":
            groups[e.trace].append(e)
    candidates = []
    for anchor in observed:
        if not anchor.trace or anchor.data["kind"] != "error":
            continue
        rows = groups[anchor.trace]
        earlier = [
            e
            for e in rows
            if e.service != anchor.service and 0 < anchor.at - e.at <= 300
        ]
        if not earlier:
            continue
        root = anchor.data.get("span")
        if not root or not any(e.data.get("parent") for e in rows):
            # Timing alone is useful only for a single possible dependency.
            if len({e.service for e in earlier}) == 1:
                candidates.append((0, anchor, max(earlier, key=lambda e: e.at), []))
            continue
        counts = Counter(e.data.get("span") for e in rows)
        nodes = {
            e.data["span"]: e
            for e in rows
            if e.data.get("span") and counts[e.data["span"]] == 1
        }
        if nodes.get(root) is not anchor:
            continue
        # Walk towards the caller, rejecting missing links, collisions and loops.
        for event in earlier:
            path = []
            seen = set()
            span = event.data.get("span")
            while span in nodes and span not in seen and len(path) < 32:
                seen.add(span)
                current = nodes[span]
                path.append(current)
                parent = current.data.get("parent")
                if span == root:
                    if parent not in seen:
                        candidates.append(
                            (len(path) - 1, anchor, event, list(reversed(path)))
                        )
                    break
                if parent in nodes and nodes[parent].at < current.at:
                    break
                span = parent
    if not candidates:
        return None, None, []
    # Prefer proven paths, then recent occurrences and deepest failing descendants.
    depth, anchor, event, path = max(
        candidates, key=lambda c: (bool(c[0]), c[1].at, c[0], -c[2].at, c[2].uid)
    )
    return event, anchor, path
