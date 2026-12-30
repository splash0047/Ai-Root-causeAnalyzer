"""Additional infrastructure evidence shared by incident reports and event ingestion."""

INFRASTRUCTURE = [
    (
        "database",
        r"database (?:infrastructure failure|write stall|read failure|failover|corruption)|(?:degraded|slow) read performance.{0,75}database|database.{0,40}(?:failed over|replication lag|writes stalled)|SQLSTATE\[?08[0-9A-Z]{3}",
        "Database availability or latency",
        "Compare read and write latency by replica and region. Check failovers, locks and replication lag.",
    ),
    (
        "network",
        r"(?:network|routing) (?:disruption|outage|partition|unreachable|failure)|(?:failure|fault) in .{0,60}routing infrastructure|ENETUNREACH|no route to host|packet loss (?:above|exceeded)|BGP (?:withdrawal|flap)",
        "Network path disruption",
        "Compare affected routes, regions and gateways against a healthy path. Check recent routing changes.",
    ),
    (
        "provider",
        r"(?:upstream|external|third.party) (?:model )?provider (?:failure|outage|unavailable|degradation|errors?)|(?:failure|outage|issue|errors?) (?:with|at|from) (?:an? |the )?(?:upstream|external|third.party) (?:model )?provider",
        "Upstream provider degradation",
        "Check the provider status and compare error rates across providers before switching traffic.",
    ),
    (
        "io",
        r"disk (?:read|write|I/O) (?:bandwidth|throughput).{0,30}(?:limit|saturat)|(?:IOPS|disk throughput) throttled|I/O error, dev",
        "Storage throughput or device issue",
        "Check disk queue depth, bandwidth limits and device errors before increasing concurrency.",
    ),
    (
        "cache",
        r"(?:redis|memcached|cache node).{0,80}(?:unresponsive|unavailable|failed over|evicted|READONLY)|(?:redis|memcached) connection (?:lost|failed)",
        "Cache backend unhealthy",
        "Inspect cache node health, replication and eviction rate. Compare failures before and after failover.",
    ),
]
