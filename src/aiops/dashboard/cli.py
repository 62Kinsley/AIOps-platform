"""``aiops-dashboard``: fill the dashboard database from the runs, and serve the dashboard.

    aiops-dashboard ingest                    # every case, every run under <data dir>/runs
    aiops-dashboard ingest agent-opus-5-5-medium-v3
    aiops-dashboard serve                     # http://127.0.0.1:8000 (API under /api)

The database is $AIOPS_DATABASE_URL (default postgresql://localhost/aiops). It
holds the ground truth, like runs/ and labels/.
"""

from __future__ import annotations

import argparse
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
    serve = sub.add_parser("serve", help="serve the API and the built front end")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--static", type=Path, default=STATIC_DIR,
                       help="built front end to serve (default: web/dist)")
    args = parser.parse_args(argv)
    layout = DataLayout(args.data_dir) if args.data_dir else DataLayout.default()
    try:
        if args.command == "ingest":
            return _ingest(args, layout)
        return _serve(args, layout)
    except (FileNotFoundError, psycopg.OperationalError) as error:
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


def _serve(args, layout: DataLayout) -> int:
    import uvicorn

    from aiops.dashboard.api import create_app

    with connect(args.database_url):  # fail early when the database is down
        pass
    if not (args.static / "index.html").is_file():
        print(f"no built front end in {args.static}: serving the API only "
              "(build it with `npm run build` in web/)", file=sys.stderr)
    app = create_app(args.database_url, args.static, layout,
                     args.runs_dir or layout.root / "runs")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
