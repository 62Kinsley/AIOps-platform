---
id: fault-types
title: Telling fault types apart (which resource is at fault)
applies_to: any fault
keywords: fault type, which fault, classify, tell apart, distinguish, compare, resource, change, factor, ratio, stressor, side effect, cpu or socket, memory or disk, delay or loss
summary: How to name the fault type of the root-cause service from how much each of its own metrics changed against its baseline, checked in an order that avoids the usual confusions.
---

## Principle

Judge the fault type on the **root-cause service's own metrics**, by how much each changed
against its own baseline: `change` (after_median / baseline) in
`detect_anomalies(service=<root cause>)`, which lists all of the service's series. Do not
compare anomaly scores between metrics. A score counts the change in units of the baseline's
noise, so a quiet CPU series can score 1000 for a change that a socket count scores 50 for.

A fault consumes one resource, and others move with it:

- Every stressor runs on the CPU, so CPU rises with almost every resource fault. A CPU rise
  says little when another resource rose clearly as well.
- Writing to disk fills the page cache, which counts as container memory, so a disk fault
  raises memory too, often many times over.
- Memory pressure can make a container page to disk, so a memory fault can raise disk I/O,
  even by several hundred times, but far less than a disk fault does (x100,000 and more).
- Network faults slow requests down without using resources: CPU stays flat or drops.

## Code-level faults first

Where the case has logs or traces, check them first. New exception or stack-trace templates
in the service's **own** logs, error status codes on its own spans, or a service that stops
serving (its spans or logs stop) point to a **code** fault, even when CPU, sockets or latency
moved too. Resource and network faults make the **callers** log timeouts and connection
errors; the faulty service itself rarely logs new exceptions. See code-level-fault.

## Then the resources, in this order

Stop at the first match.

1. **Disk.** `diskio` appeared after the alert (`appeared_after_alert`), rose from zero, or
   rose about x10,000 or more: **disk**, even if memory and CPU rose by larger factors. A
   rise of up to about x1000 is not enough, even when it is the largest change in the case:
   paging under memory pressure does that (and other services sharing the node may show
   x20-x40). Go on to the next steps; the memory step decides.
2. **Network.** CPU is flat or lower (change below about x1.3) and latency rose clearly
   (x3 or more): a **network** fault.
   - **Loss**: `latency-90` rose about three or more times as much as `latency-50` (for
     example p50 x1.5, p90 x40). Most requests are fine; the unlucky ones wait for
     retransmissions. Throughput often drops, and sockets may rise as connections hang.
   - **Delay**: `latency-50` and `latency-90` rose by similar factors. Every request pays the
     added time.
3. **Memory or socket.** Compare `mem` against about x2.5 and `socket` against about x1.8.
   Whichever exceeds its mark by more names the fault, **memory** or **socket**, even if CPU
   rose by a larger factor. A doubled socket count is rare otherwise: CPU and memory faults
   move it by x1.5 at most, while a memory stressor raises `mem` x3 to x100. Do not explain a
   doubled socket count away as requests queueing behind a saturated CPU, even when CPU sits
   on a flat plateau dozens of times its baseline: socket stressors burn CPU like that too,
   while a CPU hog leaves the service's sockets within x1.5 of their baseline.
4. **CPU.** CPU rose (x1.3 or more, typically to a flat plateau) and nothing above matched:
   **cpu**. Where the system records no `diskio` at all, a disk stressor looks the same (CPU
   up, everything else flat); cpu is then the better guess, but not a certain one.
5. Only latency rose, a little: a weak **network** fault; tell loss from delay as in step 2.

## The metric to report

Report the metric of the resource at fault: `cpu`, `mem`, `diskio` (disk faults; `latency`
if the service records no diskio), `socket`, or `latency` for delay, loss and code-level
faults.

## Pitfalls

- Use the root-cause service's metrics, not its callers'. Callers show latency and errors
  whatever the fault below them is.
- A series whose baseline is zero has no `change`. Read its `after_median` and
  `flat_baseline` instead.
- Small counts move in steps: sockets going from 2 to 3 is x1.5, not a socket fault.
- A series missing from a service says nothing; `diskio` in particular is reported only for
  some services.
