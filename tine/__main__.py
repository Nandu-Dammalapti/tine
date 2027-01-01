"""Command-line entry points; no model calls are made by offline commands."""

import argparse
import json
import sys
from pathlib import Path

# How long ``tine serve`` lets requests in flight finish after it is told to stop.
# docker-compose.yml's stop_grace_period must be longer, or Docker kills the process
# first and the ledger is not closed.
SERVE_SHUTDOWN_SECONDS = 20


def freeze_notes(policy: dict) -> list[str]:
    """What to read beside a new policy's bound: one line with the held-out loss and
    the losses seen against the losses allowed, then a warning for each sign that the
    certificate has no margin. The counts are read from the policy's own figures. A
    chain that passed has a low count on the certify part by selection; the test part
    played no role in the choice, so its loss is the one to expect."""
    from tine.calibration import clopper_pearson_upper
    from tine.planning import max_failures

    guarantee, estimate = policy["guarantee"], policy["estimate"]
    if not policy["stages"]:
        return []
    epsilon, certify, test = guarantee["epsilon"], guarantee["certify_tasks"], estimate["test_tasks"]
    seen = round(guarantee["certify_degradation_rate"] * certify)
    allowed = max_failures(certify, epsilon, guarantee["delta"])
    lost = round(estimate["degradation_rate"] * test)
    upper = clopper_pearson_upper(lost, test, 0.05)
    notes = [f"Held-out test part: {lost} of {test} tasks lost ({lost / test:.2%}, 95% upper bound {upper:.2%}). "
             f"Certify part: {seen} of {certify} lost, {allowed} allowed at epsilon {epsilon:.2%}."]
    if lost / test > epsilon:
        notes.append(f"Warning: the held-out loss ({lost / test:.2%}) is above epsilon ({epsilon:.2%}). "
                     "Quote the held-out loss beside the bound.")
    if allowed is not None and seen >= allowed:
        notes.append(f"Warning: the certify part used every loss it was allowed ({seen} of {allowed}). "
                     "One more loss would not have certified; this certificate has no margin.")
    return notes


def _protect_inputs(parser, output, *sources, experiment=False):
    """Refuse output paths that would replace or remove supplied evidence."""
    if experiment:
        from tine.artifacts import RUN_FILES

        # Publication also removes stale artifacts from other experiment types.
        targets = (output / name for name in RUN_FILES)
    else:
        targets = (output,)
    inputs = [(source, source.resolve()) for source in sources if source is not None]
    for target in targets:
        destination = target.resolve()
        for source, resolved in inputs:
            if destination == resolved or (target.exists() and source.exists() and target.samefile(source)):
                parser.error(f"--output conflicts with input {source}. Choose a separate output path.")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="tine")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "demo"):
        run = commands.add_parser(name, help="Evaluate graded outcomes" if name == "run" else "Synthetic CPU end-to-end check")
        run.add_argument("--output", type=Path, required=True)
        run.add_argument("--epsilon", type=float, default=0.02)
        run.add_argument("--delta", type=float, default=0.05)
        run.add_argument("--seed", type=int, default=42)
        run.add_argument("--latency-samples", type=int, default=0,
                         help="Measure warm per-request CPU routing on up to N test tasks per tenant/method (0 disables)")
        if name == "run":
            run.add_argument("--input", type=Path, required=True)
            run.add_argument("--frontier", required=True, help="Predeclared frontier baseline, not selected on test labels")
            run.add_argument("--embeddings", type=Path)
            run.add_argument("--rule", choices=("absolute", "relative"), default="absolute",
                             help="relative: compare each model with the frontier's own predicted success")
            run.add_argument("--loss", choices=("degradation", "net"), default="degradation",
                             help="net: bound overall accuracy loss, letting gains offset losses")
        else:
            run.add_argument("--tasks", type=int, default=2000)
    importer = commands.add_parser("import-llmrouterbench", help="Convert extracted upstream result JSON")
    importer.add_argument("--input", type=Path, required=True)
    importer.add_argument("--output", type=Path, required=True)
    importer.add_argument("--tenant", default="benchmark")
    for option in ("dataset", "model", "split"):
        importer.add_argument(f"--{option}")
    importer.add_argument("--score-threshold", type=float)
    importer.add_argument("--run-selection", choices=("error", "latest"), default="error")
    cascade = commands.add_parser("cascade", help="Evaluate try-cheap-first escalation chains")
    cascade.add_argument("--input", type=Path, required=True)
    cascade.add_argument("--frontier", required=True)
    cascade.add_argument("--output", type=Path, required=True)
    cascade.add_argument("--epsilon", type=float, nargs="+", default=[0.02, 0.01, 0.005])
    cascade.add_argument("--catch", type=float, nargs="+", default=[1.0, 0.95, 0.9],
                         help="Assumed share of wrong answers the check catches")
    cascade.add_argument("--seeds", type=int, default=10,
                         help="Number of seeds to try, starting at 0 (default 10)")
    cascade.add_argument("--checks", type=Path, help="Measured check results CSV (task_id, model, passed)")
    cascade.add_argument("--fractions", type=float, nargs=3, metavar=("CHOOSE", "CERTIFY", "TEST"),
                         help="Task shares when no gate or response check is fitted (default 0.4 0.3 0.3)")
    cascade.add_argument("--delta", type=float, default=0.05)
    cascade.add_argument("--max-length", type=int, default=3)
    cascade.add_argument("--shortlist", choices=("savings", "measured"), default="savings",
                         help="How to pick the eight candidates chains are built from: savings with a perfect "
                              "check (default) or measured check results on the choose part, per epsilon")
    cascade.add_argument("--catch-rates", type=Path,
                         help="CSV (model, catch_rate): also simulate each model's own catch rate")
    cascade.add_argument("--gate", choices=("logistic", "knn", "cluster"),
                         help="Also try chains gated by this router predictor")
    cascade.add_argument("--gate-embeddings", type=Path,
                         help="NPZ of fixed prompt embeddings for the gate predictor (default: TF-IDF)")
    cascade.add_argument("--response-check", action="store_true",
                         help="Also try chains that accept an answer by its response size")
    cascade.add_argument("--response-threshold", type=float, nargs="+",
                         help="Response-score thresholds to try")
    cascade.add_argument("--fit-fractions", type=float, nargs=5,
                         metavar=("TRAIN", "SCORE", "CHOOSE", "CERTIFY", "TEST"),
                         help="Task shares when a gate or response check is fitted")
    cascade.add_argument("--gate-threshold", type=float, nargs="+",
                         help="Predicted-success thresholds to try for the gate")
    freeze = commands.add_parser("freeze-policy", help="Choose and certify one chain and write it as a policy file")
    freeze.add_argument("--input", required=True, type=Path)
    freeze.add_argument("--frontier", required=True)
    freeze.add_argument("--checks", required=True, type=Path,
                        help="Measured check results CSV (task_id, model, passed). With a matches_frontier column, "
                             "as scripts/agreement_pairs.py writes it, the policy also records its drift baseline")
    freeze.add_argument("--epsilon", required=True, type=float)
    freeze.add_argument("--delta", type=float, default=0.05)
    freeze.add_argument("--seed", type=int, default=42)
    freeze.add_argument("--max-length", type=int, default=3)
    freeze.add_argument("--shortlist", choices=("savings", "measured"), default="savings",
                        help="How to pick the eight candidates chains are built from (see tine cascade)")
    freeze.add_argument("--fractions", type=float, nargs=3, metavar=("CHOOSE", "CERTIFY", "TEST"),
                        default=[0.4, 0.3, 0.3])
    freeze.add_argument("--single-check", default="none",
                        help="Name of the check the results measured for a single model, e.g. tests+judge. "
                             "The default, none, is refused when those results rejected any answer of a "
                             "model in the chosen chain")
    freeze.add_argument("--tenant", help="Tenant to name in the policy file (default: the tenant in --input)")
    freeze.add_argument("--answer-pattern", metavar="REGEX",
                        help="How the proxy reads a comparable answer from a reply for agreement stages: the last "
                             "match, its first group if it has one. Must read what the recorded answers held")
    freeze.add_argument("--answer-compare", choices=("exact", "math"),
                        help="How agreement compares two answers: exact text (the default, not written), or math, "
                             "by value after dropping LaTeX notation (docs/POLICY.md). Must be the comparison the "
                             "checks were measured with (scripts/agreement_pairs.py --answer-compare)")
    freeze.add_argument("--output", required=True, type=Path, help="Policy JSON")
    combine = commands.add_parser("combine-outcomes", help="Pool outcome files into one calibration group")
    combine.add_argument("--input", type=Path, nargs="+", required=True)
    combine.add_argument("--output", type=Path, required=True)
    combine.add_argument("--task-type", help="Relabel every task to this one group, e.g. coding")
    combine.add_argument("--exclude-model", action="append", default=[],
                         help="Exclude one exact model name. Repeat for additional models.")
    combine.add_argument("--keep-unpriced-models", action="store_true",
                         help="Keep models whose recorded cost is zero on every row")
    coding = commands.add_parser("import-coding-tasks", help="Prepare original coding prompts and checks")
    coding.add_argument("--dataset", required=True, choices=("humaneval", "mbpp"))
    coding.add_argument("--input", type=Path, required=True)
    coding.add_argument("--output", type=Path, required=True)
    coding.add_argument("--tenant", default="benchmark")
    preflight = commands.add_parser("preflight", help="Check outcome coverage and calibration sample sizes")
    preflight.add_argument("--input", type=Path, required=True)
    preflight.add_argument("--frontier", required=True)
    preflight.add_argument("--epsilon", type=float, default=0.02)
    preflight.add_argument("--delta", type=float, default=0.05)
    preflight.add_argument("--seed", type=int, default=42)
    preflight.add_argument("--loss", choices=("degradation", "net"), default="degradation",
                           help="Match the loss used by run. Net loss planning assumes zero gains.")
    inspect = commands.add_parser("inspect", help="Validate canonical outcomes and show models/coverage")
    inspect.add_argument("--input", type=Path, required=True)
    backup = commands.add_parser("backup-ledger",
                                 help="Copy the ledger to one consistent file, also while the proxy is running")
    backup.add_argument("--ledger", type=Path,
                        help="Ledger SQLite file; opened read-only (default: TINE_LEDGER_PATH, as the proxy reads it)")
    backup.add_argument("--output", type=Path, required=True,
                        help="File to write, with mode 600. Only its directory needs to be writable")
    backup.add_argument("--force", action="store_true", help="Replace --output if it exists")
    server = commands.add_parser("serve", help="Start the authenticated development proxy")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8000)
    server.add_argument("--shutdown-seconds", type=int, default=SERVE_SHUTDOWN_SECONDS,
                        help="On SIGTERM or Ctrl-C, how long requests in flight may take to finish before they "
                             "are cut. An open stream is cut at this time too. Whole number, at least 1 "
                             f"(default {SERVE_SHUTDOWN_SECONDS})")
    args = parser.parse_args(argv)
    if args.command in {"preflight", "run", "demo"}:
        from tine.routing import router_seed

        try:
            router_seed(args.seed)
        except ValueError as exc:
            parser.error(f"invalid --seed value {args.seed} ({exc})")
    if args.command == "serve" and args.shutdown_seconds < 1:
        parser.error("--shutdown-seconds must be at least 1")
    if args.command == "cascade":
        from tine.cascade import sweep_probabilities

        if args.seeds < 1:
            parser.error("--seeds must be at least 1")
        try:
            sweep_probabilities(args.epsilon, args.catch, measured=args.checks is not None)
        except ValueError as error:
            parser.error(str(error))
    if args.command in {"run", "demo"}:
        from tine.data import read_outcomes, synthetic_fixture
        from tine.pipeline import run_experiment

        if args.command == "demo":
            frame = synthetic_fixture(n_tasks=args.tasks, seed=args.seed)
            frontier = "frontier"
        else:
            _protect_inputs(parser, args.output, args.input, args.embeddings, experiment=True)
            frame, frontier = read_outcomes(args.input), args.frontier
        summary = run_experiment(frame, frontier, args.output, epsilon=args.epsilon,
                                 delta=args.delta, seed=args.seed,
                                 embeddings=getattr(args, "embeddings", None),
                                 synthetic=args.command == "demo", latency_samples=args.latency_samples,
                                 rule=getattr(args, "rule", "absolute"),
                                 loss=getattr(args, "loss", "degradation"))
        print(json.dumps(summary, indent=2, allow_nan=False))
        print(f"Report: {args.output / 'report.md'}")
    elif args.command == "import-llmrouterbench":
        from tine.data import import_llmrouterbench

        _protect_inputs(parser, args.output, args.input)
        try:
            frame = import_llmrouterbench(args.input, args.output, tenant=args.tenant,
                                         dataset=args.dataset, model=args.model, split=args.split,
                                         score_threshold=args.score_threshold, run_selection=args.run_selection)
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps({"rows": len(frame), "tasks": len(frame[["tenant", "task_id"]].drop_duplicates()),
                          "models": sorted(frame.model.unique()), "output": str(args.output)}, indent=2))
    elif args.command == "cascade":
        from tine.cascade import run_cascade_experiment
        from tine.checks import read_catch_rates, read_checks
        from tine.data import read_outcomes

        _protect_inputs(parser, args.output, args.input, args.checks, args.catch_rates, args.gate_embeddings,
                        experiment=True)
        checks = read_checks(args.checks) if args.checks else None
        try:
            catch_rates = read_catch_rates(args.catch_rates) if args.catch_rates else None
        except ValueError as error:
            parser.error(f"--catch-rates {error}")
        result = run_cascade_experiment(read_outcomes(args.input), args.frontier, args.output,
                                        epsilons=args.epsilon, catches=args.catch, checks=checks,
                                        delta=args.delta, seeds=range(args.seeds),
                                        max_length=args.max_length, gate_method=args.gate,
                                        shortlist=args.shortlist,
                                        catch_rates=catch_rates, gate_embeddings=args.gate_embeddings,
                                        response_check=args.response_check,
                                        fit_fractions=args.fit_fractions,
                                        **({"fractions": tuple(args.fractions)} if args.fractions else {}),
                                        **({"gate_thresholds": args.gate_threshold}
                                           if args.gate_threshold else {}),
                                        **({"response_thresholds": args.response_threshold}
                                           if args.response_threshold else {}))
        print(json.dumps(result["summary"], indent=2, default=float))
        print(f"Report: {args.output / 'report.md'}")
    elif args.command == "freeze-policy":
        from tine.artifacts import atomic_write_text
        from tine.checks import read_checks
        from tine.data import read_outcomes
        from tine.policy import check_answer_pattern, dumps, freeze_policy

        # Checked before the outcomes are read, so a typo does not cost a long run.
        _protect_inputs(parser, args.output, args.input, args.checks)
        if args.tenant is not None and not args.tenant.strip():
            parser.error("--tenant must be a nonempty name")
        if args.answer_pattern is not None:
            try:
                check_answer_pattern(args.answer_pattern)
            except ValueError as error:
                parser.error(f"--answer-pattern: {error}")
        policy = freeze_policy(read_outcomes(args.input), args.frontier, read_checks(args.checks),
                               epsilon=args.epsilon, delta=args.delta, seed=args.seed,
                               max_length=args.max_length, fractions=tuple(args.fractions),
                               shortlist=args.shortlist,
                               single_check=args.single_check, tenant=args.tenant,
                               answer_pattern=args.answer_pattern, answer_compare=args.answer_compare)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(args.output, dumps(policy))
        print(json.dumps({key: policy[key] for key in ("stages", "guarantee", "estimate")}, indent=2, default=float))
        for line in freeze_notes(policy):
            print(line, file=sys.stderr if line.startswith("Warning") else sys.stdout)
        print(f"Policy: {args.output}")
    elif args.command == "combine-outcomes":
        from tine.data import combine_outcomes, read_outcomes, write_outcomes

        if any(not name.strip() for name in args.exclude_model):
            parser.error("--exclude-model must be a nonempty model name")
        if any(path.resolve() == args.output.resolve() for path in args.input):
            parser.error("Output must differ from every input")
        frame, report = combine_outcomes([read_outcomes(path) for path in args.input],
                                         task_type=args.task_type,
                                         exclude_models=args.exclude_model,
                                         keep_unpriced_models=args.keep_unpriced_models)
        write_outcomes(frame, args.output)
        print(json.dumps({**report, "output": str(args.output)}, indent=2))
    elif args.command == "import-coding-tasks":
        from tine.coding_tasks import load_coding_tasks, write_coding_tasks

        if args.input.resolve() == args.output.resolve():
            parser.error("Coding task input and output must be different files")
        tasks = load_coding_tasks(args.input, dataset=args.dataset, tenant=args.tenant)
        write_coding_tasks(tasks, args.output)
        print(json.dumps({"dataset": args.dataset, "tasks": len(tasks), "output": str(args.output)}, indent=2))
    elif args.command == "preflight":
        from tine.data import read_outcomes
        from tine.pipeline import preflight as outcome_preflight

        report = outcome_preflight(read_outcomes(args.input), args.frontier,
                                   epsilon=args.epsilon, delta=args.delta, seed=args.seed, loss=args.loss)
        print(json.dumps(report, indent=2, allow_nan=False))
    elif args.command == "inspect":
        from tine.data import read_outcomes

        frame = read_outcomes(args.input)
        print(json.dumps({"rows": len(frame), "tasks": len(frame[["tenant", "task_id"]].drop_duplicates()),
                          "pending_outcomes": int(frame.success.isna().sum()),
                          "models": sorted(frame.model.unique()),
                          "tenants": sorted(frame.tenant.unique()),
                          "task_types": sorted(frame.task_type.unique()),
                          "model_coverage": frame.groupby("model").size().to_dict()}, indent=2))
    elif args.command == "backup-ledger":
        import os
        import sqlite3

        from tine.ledger import DEFAULT_LEDGER_PATH, backup_ledger

        source = args.ledger or Path(os.environ.get("TINE_LEDGER_PATH") or DEFAULT_LEDGER_PATH)
        try:
            result = backup_ledger(source, args.output, force=args.force)
        except (OSError, ValueError, sqlite3.Error) as error:
            raise SystemExit(f"tine backup-ledger: {error}") from error
        print(json.dumps(result, indent=2))
    else:
        import logging

        import uvicorn
        from tine.proxy import create_app

        # The proxy logs each loaded policy at startup, and warnings about them. Only
        # Tine's own loggers: httpx would log every upstream request at this level.
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s:     %(name)s: %(message)s"))
        tine_log = logging.getLogger("tine")
        tine_log.addHandler(handler)
        tine_log.setLevel(logging.INFO)
        tine_log.propagate = False
        try:
            app = create_app()
        except ValueError as error:
            # A refused configuration. In a container this is the end of the log before a
            # restart, so it is one line that names the setting, with no traceback over it.
            raise SystemExit(f"tine serve: the configuration was refused. {error}") from None
        # Without a limit uvicorn waits for every open connection, and a stream that
        # never ends would hold a stop until the supervisor kills the process.
        uvicorn.run(app, host=args.host, port=args.port, timeout_graceful_shutdown=args.shutdown_seconds)


if __name__ == "__main__":
    main()
