"""Command line: fetch the window, run the comparison, refresh the tables."""

import argparse
import json
from dataclasses import fields
from pathlib import Path

from .config import Experiment


def main(argv=None):
    parser = argparse.ArgumentParser(prog="assiut-landcover", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch", help="download the study window (about 36 MB)")
    fetch.add_argument("--data", type=Path, default=Path("data"))

    run = commands.add_parser("run", help="train, evaluate, and write the metrics and the map")
    run.add_argument("--data", type=Path, default=Path("data"))
    run.add_argument("--out", type=Path, default=Path("results"))
    for field in fields(Experiment):
        flag = "--" + field.name.replace("_", "-")
        run.add_argument(flag, type=field.type, default=field.default, help="default: %(default)s")

    tables = commands.add_parser("tables", help="write the results block of the README")
    tables.add_argument("--main", type=Path, default=Path("results/metrics.json"))
    tables.add_argument("--quarters", type=Path, default=Path("results/quarters/metrics.json"))
    tables.add_argument("--readme", type=Path, default=Path("README.md"))

    args = parser.parse_args(argv)
    if args.command == "fetch":
        from .fetch import fetch as fetch_window

        manifest = fetch_window(args.data)
        print(json.dumps({k: manifest[k] for k in ("scene", "processing_baseline")}))
        return 0

    from . import report

    if args.command == "tables":
        both = [json.loads(p.read_text(encoding="utf-8")) for p in (args.main, args.quarters)]
        block = report.markdown(*both)
        report.update_readme(args.readme, block)
        print(block)
        return 0

    from . import experiment, features

    cfg = Experiment(**{f.name: getattr(args, f.name) for f in fields(Experiment)})
    data = features.load(args.data)
    metrics, prediction = experiment.run(data, cfg)
    report.write(data, prediction, metrics, args.out)
    print(json.dumps(metrics["differences"], indent=2))
    return 0
