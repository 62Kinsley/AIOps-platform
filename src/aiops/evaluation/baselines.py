"""Baselines that need no LLM: reference points for the agent, at no cost.

``anomaly`` ranks the services by their most anomalous metric series. Every
series is scored against its own pre-alert baseline with the robust z-score of
:mod:`aiops.monitoring.anomaly`, the scorer behind the ``detect_anomalies``
tool, and a service ranks where its strongest series ranks. This is close in
spirit to BARO's robust scorer, one of RCAEval's strongest metric-based methods.

``anomaly-common`` does the same on the metric columns that every case of the
dataset has, which removes the column-presence shortcut of the leakage audit.

``cpu`` does the same on the CPU series only: the plainest metric baseline.

``trace-latency`` ranks the services by how much the time spent in their own
spans grew after the alert (traces only: Online Boutique and Train Ticket of
RE2 and RE3).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aiops.data.catalog import DataLayout
from aiops.data.dataset import BlindCase, BlindDataset
from aiops.data.readers import split_metric_name
from aiops.evaluation.runner import Prediction
from aiops.monitoring import anomaly
from aiops.monitoring import traces as tracetools


class AnomalyRanking:
    """Services ranked by the score of their strongest metric series (of the given kinds)."""

    def __init__(self, layout: DataLayout | None = None, *, common_metrics_only: bool = False,
                 kinds: tuple[str, ...] | None = None):
        self.layout = layout or DataLayout.default()
        self.common_metrics_only = common_metrics_only
        self.kinds = tuple(kinds) if kinds else None
        self.name = ("-".join(self.kinds) if self.kinds
                     else "anomaly-common" if common_metrics_only else "anomaly")
        self.params = {"common_metrics_only": common_metrics_only}
        if self.kinds:  # absent otherwise, so that the earlier runs still resume
            self.params["kinds"] = list(self.kinds)
        self._common: dict[str, set[str]] = {}

    def rank(self, case: BlindCase) -> Prediction:
        metrics = case.metrics
        if self.common_metrics_only:
            common = self._common_columns(case.dataset)
            metrics = metrics[[c for c in metrics.columns if c in common]]
        if self.kinds:
            metrics = metrics[[c for c in metrics.columns
                               if split_metric_name(c)[1] in self.kinds]]
        metrics = metrics.set_axis(metrics.index - case.inject_time, axis=0)
        scores = anomaly.score_series(metrics)  # strongest first
        services = list(dict.fromkeys(scores["service"]))
        # services without a scorable series come last, in candidate order
        services += [s for s in case.candidate_services if s not in services]
        return Prediction(services=services, indicators=scores["series"].tolist())

    def _common_columns(self, dataset: str) -> set[str]:
        if dataset not in self._common:
            blind = BlindDataset.open(dataset, self.layout)
            self._common[dataset] = set(blind.common_metric_columns())
        return self._common[dataset]


class TraceLatencyRanking:
    """Services ranked by the growth of their spans' self time after the alert.

    A span's self time is its duration minus its child spans' durations (at least
    zero), so that a caller is not blamed for the time it spends waiting on the
    faulty service. A client span, whose children are another service's spans,
    counts for that service: its self time is the network and the queueing in
    front of the callee, where a delay or packet loss injected into the callee
    shows (on the dev split this lifted AC@1 from 0.42 to 0.56). Each service's 90th-percentile self time after the alert is
    divided by the one before it (at least 1 µs), and the services are ranked by
    that ratio, highest first. A service that records no spans of its own (Online Boutique's
    cartservice) is measured by its callers' client spans whose operation names
    it (``hipstershop.CartService/GetCart``), as ``query_traces`` does. Services
    without enough spans on both sides come last, in candidate order. A case
    without traces fails: this baseline has nothing to rank it by.
    """

    name = "trace-latency"
    params = {"statistic": "p90 self time, after / before", "client_spans": "callee",
              "min_spans": tracetools.MIN_SPANS}

    def __init__(self, layout: DataLayout | None = None):
        self.layout = layout or DataLayout.default()

    def rank(self, case: BlindCase) -> Prediction:
        raw = case.traces
        if raw is None:
            raise ValueError("this case records no traces")
        spans = tracetools.prepare(raw, case.inject_time)
        ratios = self_time_ratios(spans, case.candidate_services)
        services = list(ratios.index)
        services += [s for s in case.candidate_services if s not in services]
        return Prediction(services=services, indicators=[f"{s}_latency" for s in ratios.index],
                          info={"p90_ratio": {s: round(float(r), 3) for s, r in ratios.items()}})


def self_time(spans: pd.DataFrame) -> pd.Series:
    """Each span's duration minus the durations of its child spans, at least zero (µs)."""
    children = (spans.loc[spans["parent_span_id"].notna()]
                .groupby("parent_span_id")["duration_us"].sum())
    waited = spans["span_id"].map(children).fillna(0.0)
    return (spans["duration_us"] - waited).clip(lower=0.0)


def self_time_ratios(spans: pd.DataFrame, candidates: list[str]) -> pd.Series:
    """Per service, p90 self time after the alert / before it, highest first (see
    :class:`TraceLatencyRanking`)."""
    spans = spans.assign(self_us=self_time(spans),
                         owner=spans["service"].astype(str))
    own = set(spans["owner"])
    # a span whose children are another service's (a client span) waits on that service:
    # its own time is the network and queueing in front of it, so it counts for the callee
    child = spans.loc[spans["parent_span_id"].notna(), ["parent_span_id", "owner"]]
    callee = child.groupby("parent_span_id")["owner"].agg(lambda s: s.iloc[0] if s.nunique() == 1
                                                           else None)
    called = spans["span_id"].map(callee)
    remote = called.notna() & (called != spans["owner"])
    spans.loc[remote, "owner"] = called[remote]
    leaves = ~spans["span_id"].isin(set(spans["parent_span_id"].dropna()))
    operation = spans["operation"].astype(str).str.lower()
    for name in candidates:  # services seen only in their callers' client spans
        if name in own:
            continue
        mentions = leaves & operation.str.contains(name.lower().replace("-", ""), regex=False)
        spans.loc[mentions, "owner"] = name
    after = spans["t"] >= 0
    grouped = spans.groupby([spans["owner"], np.where(after, "after", "before")])["self_us"]
    table = pd.DataFrame({"count": grouped.size(), "p90": grouped.quantile(0.9)}).unstack()
    table = table.reindex(columns=pd.MultiIndex.from_product(
        [["count", "p90"], ["before", "after"]]))
    enough = ((table[("count", "before")] >= tracetools.MIN_SPANS)
              & (table[("count", "after")] >= tracetools.MIN_SPANS))
    table = table[enough]
    # against at least 1 µs: a service that spent no time of its own before still compares
    ratio = table[("p90", "after")] / table[("p90", "before")].clip(lower=1.0)
    return ratio.sort_values(ascending=False, kind="stable").rename("p90_ratio")
