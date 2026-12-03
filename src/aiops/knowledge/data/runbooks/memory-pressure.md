---
id: memory-pressure
title: Memory pressure (memory hog, leak, OOM)
applies_to: mem
keywords: memory, mem, leak, hog, stress, oom, oomkilled, out of memory, heap, gc, garbage collection, swap, restart, crash, killed
summary: One service's memory jumps or ramps up; it may slow down from garbage collection or be killed and restarted, which callers see as errors.
---

## Symptoms

- **Metrics.** The faulty service's `mem` rises at the onset. A stressor or a large allocation
  makes it jump to a plateau; a leak makes it climb steadily. In garbage-collected runtimes
  (Java, Go, Node.js, C#) CPU often rises with it and latency spikes irregularly.
- **Out of memory.** If memory hits the container limit, the process is killed and restarted:
  metrics gap or reset (memory falls back to its normal level), spans of the service stop and
  then resume, and its logs show startup lines (framework banners, "Started ... in N seconds",
  connection pools initialising). Callers log connection errors during the restart.
- **Logs.** OutOfMemoryError or GC warnings in the faulty service, or only the restart lines.

## Confirm

1. `detect_anomalies(metric="mem")`: a strong `mem` increase whose onset is at or just after
   the alert.
2. `query_metrics(service=<suspect>)`: the shape (jump, ramp, sawtooth from repeated restarts)
   and whether CPU and latency move with it.
3. `search_logs(service=<suspect>)`: new templates after the alert, such as startup lines or
   memory errors; `templates_decreased` shows the work that stopped during a restart.
4. Check that the services with errors or latency call the suspect.

## Distinguish from

- **Normal growth.** Caches and JVM heaps grow slowly in many services; a few percent over the
  window is not an anomaly. Look for the service with the largest relative change.
- **CPU saturation.** A memory stressor raises CPU too, often by a larger factor. Memory
  rising by about x2.5 or more is what marks this fault. If memory stays flat, see
  cpu-saturation.
- **Disk I/O stress.** Writing to disk fills the page cache and raises `mem` as well. If
  `diskio` rose by x10,000 or more, from zero, or appeared after the alert, it is a disk
  fault. Paging under memory pressure raises the service's `diskio` too, by up to about
  x1000, and it can be the largest change in the case; that is still a memory fault.
- **Code-level faults** can also crash a service; then exceptions, not memory growth, come
  first (see code-level-fault).

## Typical causes

A memory leak in new code, an unbounded cache or queue, a large request or batch, a memory
stress process, a memory limit set too low.

## Remediation

1. **Contain.** Restart the affected replicas (rolling, one at a time) to free the memory, and
   raise the memory limit for now if the container is near it or being OOM-killed. A restart
   only buys time when the cause is a leak.
2. **Find the cause.** Take a heap profile or dump before the restart if you can. Look for a
   leak (memory that only grows), an unbounded cache or queue, or a recent change or traffic
   pattern that keeps large objects alive.
3. **Fix.** Roll back the change or fix the leak; bound caches and queues; set the runtime's
   heap size within the container limit.
4. **Verify.** Memory stays flat after the fix (no steady climb), with no OOM kills or
   restarts, and the service's latency is back to normal.
