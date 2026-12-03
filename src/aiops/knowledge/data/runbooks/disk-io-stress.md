---
id: disk-io-stress
title: Disk I/O stress
applies_to: disk
keywords: disk, io, i/o, diskio, iops, storage, write, read, fsync, database, slow query, iowait, throughput
summary: One service's disk I/O jumps; disk-bound work (databases, file writes, logging) slows down and the slowdown spreads to its callers.
---

## Symptoms

- **Metrics.** The faulty service's `diskio` jumps at the onset, by orders of magnitude, and
  stays high. If the service did no disk I/O before, the series may not exist before the alert
  at all and only appears with the fault (`appeared_after_alert` in `detect_anomalies`). Its
  latency rises, most for operations that read or write disk. **Memory and CPU rise too, often
  by larger factors than anything else**: written data stays in the page cache, which counts as
  container memory, and the writer itself runs on the CPU. Databases (for example carts-db,
  orders-db, ts-*-mongo) are the most sensitive; application services suffer mainly when they
  log or persist synchronously.
- **Traces.** Operations that touch storage get slower: database client spans (for example
  `find ts.station`, `XRepository.findById`) or the database-backed service's own spans.
- **Logs.** Slow-query warnings or timeouts in the service or in its callers.

## Confirm

1. `detect_anomalies(metric="diskio")`: a strong increase in one service at the onset, or a
   `diskio` series in `appeared_after_alert`.
2. `query_metrics(service=<suspect>)`: diskio and latency rise together.
3. If the suspect is a database, its owning service (`get_service_topology`) should show slower
   repository or database spans in `query_traces`.

## Distinguish from

- **Memory pressure.** Both raise `mem`. Paging under memory pressure raises `diskio` by up to
  about x1000; a disk stressor raises it by x10,000 or more (often x100,000), or from
  nothing. Above that, trust `diskio` over the larger `mem` factor; below it, `mem` decides.
- **CPU saturation.** Both raise CPU. A CPU hog leaves `diskio` and `mem` flat. Where no
  `diskio` is recorded at all, the two can look the same (see fault-types).
- **Bursty background I/O.** Many services have sporadic disk bursts (log rotation, compaction,
  checkpoints) before the alert as well. A burst that also occurs in the baseline is not a
  fault; look for a sustained change that starts at the onset.
- **More load.** More requests mean more disk I/O in many services together.
- `diskio` is not recorded for every service in every case. A missing series says nothing;
  judge the services where it exists, and rely on latency and traces elsewhere.

## Typical causes

A disk-heavy batch job or backup, a stress process writing to disk, a slow or full volume, an
inefficient query that scans data.

## Remediation

1. **Contain.** Find the process doing the I/O (per-process disk statistics in the container
   or on the node) and stop or throttle it if it is not part of the service's work: a stray
   job, a backup or a runaway log writer.
2. **Find the cause.** Check log levels and log volume, temporary files, a compaction or
   batch job, and the volume's IOPS or throughput limits.
3. **Fix.** Lower the log level or rotate logs, move scratch data off the service's volume,
   schedule batch work away from serving hours, or give the volume more IOPS.
4. **Verify.** The service's disk I/O returns to its baseline, and its request latency
   follows.
