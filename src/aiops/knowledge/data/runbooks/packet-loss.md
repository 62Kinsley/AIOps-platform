---
id: packet-loss
title: Network packet loss
applies_to: loss
keywords: packet loss, loss, dropped packets, retransmission, retransmit, timeout, reset, connection reset, unavailable, deadline exceeded, tail latency, p90, errors, flaky
summary: Requests to or from one service intermittently stall or fail; tail latency and error rates rise far more than median latency.
---

## Symptoms

- **Metrics.** The faulty service's `latency-90` rises much more than its `latency-50`: most
  requests are fine, the unlucky ones wait for TCP retransmissions. Error rates (`error`) of
  the service and its callers rise; throughput (`workload`) may drop. CPU and memory are
  unchanged or lower.
- **Traces.** Calls into and out of the service show a heavy tail (p90 grows far more than
  p50) and, where status codes exist, errors such as gRPC UNAVAILABLE (14) or DEADLINE_EXCEEDED
  (4). Some calls may disappear (`calls_stopped_after_alert`) when connections fail.
- **Logs.** Callers log timeouts, "connection reset", "upstream connect error",
  "Unavailable", or retries; the faulty service may log failed outgoing calls.

## Confirm

1. `detect_anomalies(service=<suspect>)`: compare the `change` of its `latency-50` and
   `latency-90`. A p90 factor about three or more times the p50 factor (p50 x1.5, p90 x40)
   suggests loss; similar factors suggest delay. Compare changes, not scores.
2. `query_traces(service=<suspect>)`: p90 ratio much larger than the p50 change, error rates up
   on the suspect's edges.
3. `search_logs(query="timeout|reset|unavailable|refused")`: which service the errors name.

## Distinguish from

- **Network delay** shifts the median as well as the tail and rarely causes errors.
- **Socket exhaustion** also causes connection errors, but the faulty service's `socket` metric
  rises (see socket-exhaustion).
- **A crashed service** stops responding entirely: its spans stop and its log volume drops to
  zero, rather than a fraction of requests failing.

## Typical causes

A faulty network interface or link, an overloaded node or proxy, a misconfigured MTU, an
injected loss.

## Remediation

1. **Contain.** Move the affected replicas to another node, or remove a traffic-control rule
   that drops packets (a `netem` loss qdisc) if one is set on the pod.
2. **Find the cause.** Check the interface's error and drop counters and TCP retransmissions on
   the pod and its node, the sidecar proxy, and recent changes to the network or the node.
3. **Fix.** Remove the rule, replace or repair the faulty node or link, and make callers retry
   idempotent requests with backoff, so that a lossy link doesn't turn into failed requests.
4. **Verify.** Retransmissions and timeouts on calls to the service fall back to their
   baseline, and its callers' error rates follow.
