"""The dashboard: runs in PostgreSQL, a FastAPI service over them, and a React front end.

The database is an index of the run directories (``aiops-dashboard ingest``):
cases with their ground truth, runs, scored predictions and the steps of each
agent session. Like ``runs/`` and ``labels/`` it holds the answers, so it is for
evaluation and display only; agent sessions never see it.
"""
