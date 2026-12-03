---
id: socket-exhaustion
title: Socket and connection exhaustion
applies_to: socket
keywords: socket, sockets, connection, connections, file descriptors, too many open files, ephemeral ports, connection pool, refused, exhaustion, leak, keepalive
summary: One service holds far more sockets than usual; new connections to or from it fail or wait, so it and its callers see errors and latency.
---

## Symptoms

- **Metrics.** The faulty service's `socket` count jumps at the onset (about double to several
  times its baseline) and stays high. Its latency may rise and errors appear at it or at its
  callers. **CPU often rises too, by a larger factor than the sockets** (the process opening
  connections runs on the CPU), and memory a little. The socket count is what marks this
  fault: CPU and memory faults move it by x1.5 at most.
- **Traces.** Calls to the service slow down or fail (connection setup waits or is refused);
  if it cannot open outgoing connections, its own calls to dependencies fail.
- **Logs.** "Too many open files", "Cannot assign requested address", "connection refused",
  "connection pool exhausted", or timeouts, in the faulty service or in its callers.

## Confirm

1. `detect_anomalies(metric="socket")`: one service with a strong increase at the onset.
2. `query_metrics(service=<suspect>)`: socket count plateau, latency and errors from the same
   time.
3. `search_logs(query="open files|refused|pool|timeout")`: errors in the suspect or naming it.

## Distinguish from

- **CPU saturation.** A CPU hog's own sockets stay within x1.5 of their baseline. Compare
  `change`, not anomaly scores: a quiet CPU series scores far higher for the same change.
- **Callers that retry.** A caller of a failing service can open more connections as it
  retries. Its socket rise follows the callee's failure; check onsets and which service the
  errors name.
- **More load.** Socket counts rise across many services together when traffic grows.
- **Packet loss.** Errors without a socket increase point to the network (see packet-loss).
  Hanging connections under loss can raise sockets too, but then CPU stays flat or drops and
  tail latency rises sharply.

## Typical causes

A connection leak (connections opened and never closed), a missing connection pool, keepalive
misconfiguration, a file-descriptor limit set too low, an injected socket stress.

## Remediation

1. **Contain.** Restart the affected replicas to release the leaked connections or file
   descriptors, and raise the open-file limit or the connection pool size for now if the
   service is at its limit.
2. **Find the cause.** List the service's sockets by state and by peer: a pile of `ESTABLISHED`
   or `CLOSE_WAIT` connections to one peer points to a connection leak or a missing pool;
   `TIME_WAIT` storms point to connections opened per request.
3. **Fix.** Close connections on every path (including errors), use a bounded connection pool
   with keepalive, and set the file-descriptor limit to fit the workload. Roll back the change
   if the leak came with a deploy.
4. **Verify.** The open-socket count stays near its baseline under load, and the "too many open
   files" or "connection refused" errors stop.
