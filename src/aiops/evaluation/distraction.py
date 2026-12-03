"""Was a method taken in by a distractor? Scores runs on the cases of ``aiops-data distractors``.

Evaluator side: it reads what was planted where (``labels/distractors.json``). Per case:
- ``distractor_rank``: where the bystander's service lands in the method's ranking (NaN
  when it isn't ranked), scored by RCAEval's service names, as the root cause is;
- ``fooled``: the bystander is ranked first, ahead of the root cause;
- ``mentioned``: the answer's evidence names the bystander, which shows the method saw it
  (and, if not fooled, set it aside).

A run on the original cases scored against the same table gives the control: how often a
method ranks that service first when nothing was planted there.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from aiops.evaluation.scoring import rank_of, service_ranking, to_service


def distraction(predictions: pd.DataFrame, distractors: pd.DataFrame) -> pd.DataFrame:
    """Per case of ``predictions`` that has a distractor: its kind, bystander and the
    verdicts above."""
    rows = []
    for record in predictions.itertuples(index=False):
        if record.case_id not in distractors.index:
            continue
        planted = distractors.loc[record.case_id]
        services = record.services if isinstance(record.services, list) else []
        rank = rank_of(to_service(planted["service"]), service_ranking(services))
        info = record.info if isinstance(record.info, dict) else {}
        evidence = str(info.get("evidence") or "")
        rows.append({
            "case_id": record.case_id, "kind": planted["kind"], "bystander": planted["service"],
            "distractor_rank": rank, "fooled": bool(rank == 1),
            "distractor_top3": bool(rank <= 3) if not np.isnan(rank) else False,
            "mentioned": bool(re.search(rf"(?<![\w-]){re.escape(planted['service'])}(?![\w-])",
                                        evidence, re.I)),
        })
    return pd.DataFrame(rows, columns=["case_id", "kind", "bystander", "distractor_rank",
                                       "fooled", "distractor_top3", "mentioned"])


def summarize_distraction(cases: pd.DataFrame, scored: pd.DataFrame) -> dict:
    """Shares over the cases: fooled, distractor in the top 3, mentioned; and per kind,
    AC@1 and fooled. ``scored`` is the run's :func:`score_cases` rows (for AC@1)."""
    merged = cases.merge(scored[["case_id", "top1"]], on="case_id", how="left")
    by_kind = {kind: {"cases": len(g), "AC@1": float(g["top1"].mean()),
                      "fooled": float(g["fooled"].mean())}
               for kind, g in merged.groupby("kind")}
    return {"cases": len(merged), "fooled": float(merged["fooled"].mean()),
            "distractor top 3": float(merged["distractor_top3"].mean()),
            "mentioned": float(merged["mentioned"].mean()), "by_kind": by_kind}
