"""Rank independent observations without storing message contents.

Symptom-only and possible-provider signals should never displace explicit causes.
Do not treat the position of a rule in a regex list as a causal ordering.
"""

import re

CONTEXT = {
    "host": (
        "Host degradation",
        "Compare node health, eviction events and I/O errors against healthy peers.",
    ),
    "release": (
        "Deployment or change regression",
        "Compare the change window with an unaffected version before rolling back.",
    ),
}

# Each pattern requires an observed failure, change or constraint. No provider incident names,
# incident IDs or service-specific guesses. Match bounded, single-clause windows.
CUES = {
    "database": r"database (?:unreachable|overloaded|throttled)|high database load|database[- ]related (?:issue|cause|failure)|(?:elevated latency|outage|degradation|fault) (?:in|of|at) (?:an? |the )?(?:upstream |regional )?(?:database|db)\b|(?:database|cosmos db|mysql|postgres(?:ql)?)(?: regional)? (?:outage|degrad\w+|migration failure|write stall|failover)|\bORA-0(?:1034|3113)\b",
    "host": r"(?:degraded|unhealthy|unresponsive|failed) (?:host|node|instance)\b|\bNodeNotReady\b|hardware failure|machine check exception|kernel panic",
    "provider": r"\b(?:outage|disruption|degradation|failure|errors?) (?:with|at|from|of) (?:one of )?(?:(?:our|an?|the) )?(?:upstream|external|third.party) (?:[\w-]+ ){0,2}providers?\b|\b(?:upstream|external|third.party) (?:[\w-]+ ){0,2}provider.{0,36}(?:outage|degraded|unavailable)|\b(?:model|service) providers? (?:is|are) experiencing degraded (?:availability|performance)",
    "network": r"(?:network congestion|gateway saturation|saturat\w+ (?:of |the |their )?(?:network|gateway)|network (?:capacity|bandwidth) (?:limit|exhausted)|routing (?:change.{0,55}(?:disrupt|failed|triggered|led to)|loop)|BGP session down|\bECONNRESET\b.{0,40}gateway|\bnetwork gateway.{0,45}(?:overload|saturat))",
    "pool": r"(?:tied up|exhausted|consumed|ran out of) (?:all )?(?:available )?(?:database )?connections|(?:pool|connection slots?) (?:is |was )?(?:full|depleted)|\bSQLSTATE\W{0,3}53300\b|cannot acquire (?:a )?connection from (?:the )?pool",
    "io": r"\b(?:disk|storage) (?:I/O |read |write )?(?:latency|queue depth) (?:spiked|exceeded)|\biowait (?:exceeded|above)|\bEIO\b.{0,40}(?:disk|volume|device)",
    "saturation": r"(?:capacity constraints|infrastructure overload|overload (?:of|in) (?:the |our )?(?:shared )?(?:infrastructure|service|cluster)|resource exhaustion|under[ -]?provisioned|exhausted (?:shared )?(?:database |compute )?capacity|(?:traffic|request) (?:surge|spike|flood)|spike in (?:\w+ ){0,2}traffic|overloaded (?:the )?(?:\w+ ){0,2}servers|\bCPU throttling|CPU quota exceeded)",
    "config": r"(?:caused by|linked to|due to|following|after) (?:an? |the )?(?:[\w-]{1,24} ){0,2}configuration change|(?:invalid|incorrect|stale|bad) (?:configuration|config|feature flag)|misconfigur(?:ation|ed)",
    "access": r"\b(?:token|certificate|session|cookie) (?:has )?(?:expired|expiration|renewal failed)|\b(?:expired|invalid) (?:bearer |oauth |access )?token|\b(?:JWTExpired|ExpiredTokenException|invalid_grant)\b",
    "release": r"(?:failures?|errors?|outage|regression).{0,40}(?:followed|began after|started after) (?:an? |the )?(?:[\w-]+ ){0,3}(?:deploy\w*|release|change|upgrade)|(?:rolled back|rollback of) (?:the |a )?(?:change|deploy\w*|release|upgrade)|bad (?:rollout|deployment)|(?:redeploy|deployment).{0,55}(?:caused|slowed|broke)",
}
# Equivalent descriptions in incident narratives and runtime diagnostics.
NARRATIVE = {
    "network": (
        r"networking (?:failure|disruption|issue|outage)|(?:failed|unreachable) network path|"
        r"(?:overload\w*|saturat\w*) (?:a |the |our )?(?:shared )?network link|"
        r"routing (?:change|error).{0,70}(?:concentrated|redirected|misdirected|overloaded)|"
        r"(?:lost|disrupted) connectivity between|packet loss (?:on|across) (?:the |a )?network"
    ),
    "memory": r"(?:consum\w+|us\w+) (?:almost |nearly )?all (?:of )?(?:the )?(?:available )?memory|memory (?:leak|exhaustion)|heap space exhausted",
    "saturation": (
        r"(?:overload\w*|overwhelm\w*|saturat\w*) (?:a |the |our )?(?:[\w-]+ ){0,3}"
        r"(?:brokers|queues?|workers?|job queueing|cluster|servers|database infrastructure)\b|"
        r"(?:ran|running) out of (?:CPU|compute|capacity)|excessive (?:load|traffic)|"
        r"(?:unusually high|unexpected) (?:volume of )?(?:incoming )?(?:requests|traffic)|"
        r"(?:work|request|job) queue (?:full|overflow)|(?:cluster|service|worker pool) (?:is |was )?overloaded"
    ),
    "query": r"(?:expensive|long.running|long duration|slow) (?:database |SQL )?(?:quer(?:y|ies)|statement)\b",
    "pool": r"(?:used|occupied) all (?:available )?connections|(?:saturat\w*|deplet\w*|exhaust\w*) (?:an? |the )?(?:database )?connection pool",
    "io": r"storage (?:account|backend|dependency|service).{0,65}throttl\w*|storage throttling|disk (?:queue|latency) saturation",
    "cache": r"(?:cache|caching (?:layer|service)).{0,40}(?:overload|latency spike|unreachable)|(?:overloaded|lost access to) (?:the |our )?cache|(?:increased|high) latency (?:of|in) (?:an? |the )?(?:internal )?(?:caching service|cache)",
    "access": r"credential.{0,80}(?:became invalid|no longer valid|expired)|(?:permission|scope)s? (?:change|revoked|removed).{0,60}(?:prevent|block|denied)|authentication permissions.{0,45}prevented",
    "config": r"(?:stale|incorrect|invalid|outdated|wrong) (?:routing |proxy |database )?(?:records|configuration|settings|rules)|(?:bad|invalid) feature flag",
    "release": (
        r"(?:revert|reversion|rollback) of (?:the |a )?(?:impacted |recent |latest )?(?:change|version|deployment)|"
        r"(?:upgrade|update|rollout|deployment) (?:exposed|introduced|broke|caused|triggered)|"
        r"change (?:to|in) (?:an? |the )?(?:[\w-]+ ){0,3}(?:service|system|application|client) (?:that |which )?(?:stopped|broke|failed|prevented)"
    ),
    "application": r"(?:exposed|introduced|triggered|due to|caused by) (?:an? |the )?(?:latent )?(?:software )?(?:bug|logic error)\b",
}
# Never allow nested unbounded repetition in the hot path.
EXTRA = [
    (key, re.compile(expr, re.I)) for key, expr in (*CUES.items(), *NARRATIVE.items())
]
CAUSE = re.compile(
    r"\b(?:caused by|due to|because of|triggered by|resulted from|root cause(?: was)?|traced to|result of)\b\s*:?\s*",
    re.I,
)
CONSEQUENCE = re.compile(
    r"\b(?:caused|triggered|resulted in|led to|leading to|causing|resulting in)\b(?! by)",
    re.I,
)
NEGATIVE = re.compile(
    r"\b(?:no evidence of|no signs of|ruled out|did not (?:observe|detect)|not (?:caused by|due to)|no (?:sign of|indication of)|no (?=(?:DNS|network|database|upstream|memory|permission|disk|connection pool)\b)|never observed|without (?:any )?(?=(?:errors|failures|network|DNS|connection|database)\b))\s*",
    re.I,
)
SPLIT = re.compile(r"(?:[;!?]|\.\s+|\s+(?:but|however|instead)\s+)", re.I)
WEAK = {"timeout", "application", "container"}
RETRY = re.compile(r"will retry|retrying|##\[warning\]", re.I)
RESTORED = re.compile(
    r"connection restored|connected successfully|retry succeeded", re.I
)
PRESSURE = re.compile(
    r"\b(?:errors?|fail\w*|timeouts?|overload\w*|unavailable|degraded|5\d\d)\b", re.I
)


def classify(message, rules):
    text = str(message)[-200000:]
    scores = {}
    patterns = rules + EXTRA
    for raw in text.splitlines():
        if "##[error]Process completed" in raw:
            break
        if RETRY.search(raw):
            continue
        if RESTORED.search(raw):
            for key in ("dns", "connection", "timeout"):
                scores.pop(key, None)
            continue
        for part in SPLIT.split(raw[:4096]):
            if not part.strip():
                continue
            clause = NEGATIVE.split(part, 1)[0]
            if not clause.strip():
                continue
            # Proposed prevention steps are not observations of the failure.
            if re.match(
                r"\s*(?:to prevent|we (?:will|plan to|are (?:working|adding|improving)))\b",
                clause,
                re.I,
            ):
                continue
            causes = list(CAUSE.finditer(clause))
            consequence = CONSEQUENCE.search(clause)
            for key, pattern in patterns:
                hit = pattern.search(clause)
                if not hit:
                    continue
                if re.match(
                    r"\s+(?:(?:was|is|has been) )?(?:ruled out|excluded|not observed)\b",
                    part[hit.end() :],
                    re.I,
                ):
                    continue
                matched = hit[0].lower()
                if (
                    key == "saturation"
                    and "traffic" in matched
                    and not PRESSURE.search(raw[:4096])
                ):
                    continue
                weight = 1 if key in WEAK else 3
                # Only the nearest causal phrase can qualify this match.
                if any(
                    0 <= hit.start() - m.end() <= 85
                    and not CONSEQUENCE.search(clause, m.end(), hit.start())
                    for m in causes
                ):
                    weight += 4
                elif consequence and hit.end() <= consequence.start():
                    weight += 2
                elif consequence and hit.start() > consequence.end():
                    weight -= 1
                if "providers" in matched and "degraded" in matched:
                    weight = 1
                if key == "pool" and ("connections" in matched or "pool" in matched):
                    # Concrete exhausted resources are more specific than slow requests.
                    weight += 1
                scores[key] = max(weight, scores.get(key, 0))
    return sorted(scores, key=scores.get, reverse=True)[:3]
