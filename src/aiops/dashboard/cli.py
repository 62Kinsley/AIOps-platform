"""``aiops-dashboard``: fill the dashboard database from the runs, and serve the dashboard.

    aiops-dashboard ingest                    # every case, every run under <data dir>/runs
    aiops-dashboard ingest agent-opus-5-5-medium-v3
    aiops-dashboard tickets agent-opus-5-5-medium-v4 --case RE2-OB-0078b4ee   # open tickets
    aiops-dashboard serve                     # http://127.0.0.1:8000 (API under /api)
    aiops-dashboard serve --demo              # read-only, for a public deployment

The database is $AIOPS_DATABASE_URL (default postgresql://localhost/aiops). It
holds the ground truth, like runs/ and labels/.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import psycopg

from aiops.data.catalog import DataLayout
from aiops.dashboard.db import connect, database_url

# the built front end, when running from a source checkout (web/dist)
STATIC_DIR = Path(__file__).resolve().parents[3] / "web" / "dist"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aiops-dashboard", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--database-url", help="default: $AIOPS_DATABASE_URL or a local aiops")
    parser.add_argument("--data-dir", type=Path, help="data directory (default: $AIOPS_DATA_DIR "
                                                       "or ./data)")
    parser.add_argument("--runs-dir", type=Path, help="where runs live (default: <data dir>/runs)")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", help="load cases and runs into the database")
    ingest.add_argument("runs", nargs="*", metavar="RUN", help="default: every run")
    tickets = sub.add_parser("tickets", help="open a ticket on each answer of a run that has "
                                             "none yet (the run must be ingested)")
    tickets.add_argument("run", help="an ingested run")
    tickets.add_argument("--case", nargs="+", metavar="ID", help="just these cases")
    tickets.add_argument("--assignee", help="assign the new tickets to this person")
    tickets.add_argument("--actor", default="aiops-dashboard",
                         help="who opens them, in their timelines (default: %(default)s)")
    serve = sub.add_parser("serve", help="serve the API and the built front end")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--static", type=Path, default=STATIC_DIR,
                       help="built front end to serve (default: web/dist)")
    serve.add_argument("--demo", action="store_true",
                       default=os.environ.get("AIOPS_DEMO", "").lower() in ("1", "true", "yes"),
                       help="a read-only demo: GET requests only, no live runs, no annotations "
                            "(default: $AIOPS_DEMO)")
    args = parser.parse_args(argv)
    layout = DataLayout(args.data_dir) if args.data_dir else DataLayout.default()
    try:
        if args.command == "ingest":
            return _ingest(args, layout)
        if args.command == "tickets":
            return _tickets(args)
        return _serve(args, layout)
    except (FileNotFoundError, KeyError, psycopg.OperationalError) as error:
        if isinstance(error, KeyError):
            error = error.args[0]
        print(f"error: {error}".rstrip(), file=sys.stderr)
        return 1


def _ingest(args, layout: DataLayout) -> int:
    from aiops.dashboard.ingest import ingest

    runs_dir = args.runs_dir or layout.root / "runs"
    with connect(args.database_url) as conn:
        loaded = ingest(conn, layout, runs_dir, args.runs or None,
                        progress=lambda r: print(f"  {r['run']}: {r['cases']} cases, "
                                                 f"{r['steps']} steps, {r['judgments']} "
                                                 f"judgments, {r['reports']} reports",
                                                 flush=True))
    print(f"{loaded[0]['cases']} cases and {len(loaded) - 1} runs -> "
          f"{database_url(args.database_url)}")
    return 0


def _tickets(args) -> int:
    from aiops.dashboard.db import create_schema
    from aiops.dashboard.tickets import open_tickets

    with connect(args.database_url) as conn:
        create_schema(conn)
        opened = open_tickets(conn, args.run, args.case, actor=args.actor, assignee=args.assignee)
    ids = opened["ids"]
    n = opened["opened"]
    print(f"{n} ticket{'' if n == 1 else 's'} opened on {args.run}'s answers"
          + (f": #{ids[0]}" + (f" to #{ids[-1]}" if len(ids) > 1 else "") if ids else ""))
    return 0


def _serve(args, layout: DataLayout) -> int:
    import uvicorn

    from aiops.dashboard.api import create_app
    from aiops.dashboard.db import create_schema

    with connect(args.database_url, read_only=args.demo) as conn:  # fail early if it's down
        if args.demo:
            conn.execute("SELECT 1")
        else:  # the tickets' tables, on a database ingested before they existed
            create_schema(conn)
    if not (args.static / "index.html").is_file():
        print(f"no built front end in {args.static}: serving the API only "
              "(build it with `npm run build` in web/)", file=sys.stderr)
    if args.demo:
        print("a read-only demo: live runs, annotations and changes are off", file=sys.stderr)
    app = create_app(args.database_url, args.static, layout,
                     args.runs_dir or layout.root / "runs", demo=args.demo)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
