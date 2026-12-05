"""Commands for market capture, training and evaluation."""

import argparse
import csv
from dataclasses import asdict, replace
from decimal import InvalidOperation
import hashlib
import json
import logging
from pathlib import Path
from time import perf_counter, time_ns
from urllib.error import URLError

from .alphas import DEFAULT_ALPHA, get_alpha
from .candles import export_candles
from .data import (
    DEFAULT_CAPTURE_ROOT, capture, hour_filename, quote_time_bounds, read_parquet_events,
    stream_files, write_json,
)
from .experiment import (
    ARTIFACT_FORMATS, MODEL_ALGORITHMS, POLICIES, ModelSpec, TrainingExperiment, checkpoint_algorithm,
    execution_report, load_experiment, utc_time, validate_seed,
)
from .market_db import DEFAULT_MARKET_DB, ingest, query
from .portfolio import Portfolio, baseline
from .refdata import (
    INSTRUMENTS_FILE, capture_refdata, validate_policy_symbols,
)
from .refdata_store import parse_timestamp, query_refdata
from .replay import D, MS, Settings, instrument_specs, replay_period, replay_reference, replay_window
from .training_report import EpisodeLogger


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def experiment_signature(dataset: Path, config: Path, end_ns: int | None = None, *,
                         refdata_hash: str | None = None) -> dict:
    if refdata_hash is None:
        refdata_hash = file_sha256(dataset / INSTRUMENTS_FILE)
    config_hash = file_sha256(config)
    legacy = dataset / "events.parquet"
    if legacy.is_file():
        events_hash = file_sha256(legacy)
    else:
        hours = stream_files(dataset, end_ns)
        if not hours:
            raise ValueError(f"No finalized market data hours in {dataset}.")
        digest = hashlib.sha256()
        for quote, trade in hours:
            if quote.name == "quote.parquet":
                first = next(read_parquet_events((quote,), "quotes"), None)
                if first is None:
                    raise ValueError(f"Empty quote file: {quote}.")
                name = hour_filename(first["receive_ns"])
                keys = (f"quote/{name}", f"trade/{name}")
            else:
                keys = (quote.relative_to(dataset).as_posix(), trade.relative_to(dataset).as_posix())
            for path, key in zip((quote, trade), keys, strict=True):
                digest.update(key.encode() + b"\0")
                with path.open("rb") as handle:
                    digest.update(hashlib.file_digest(handle, "sha256").digest())
        events_hash = digest.hexdigest()
    return {"events": events_hash, "instruments": refdata_hash, "config": config_hash}


def training(args) -> dict:
    if args.timesteps < 1:
        raise ValueError("Training timesteps must be positive.")
    model_dir = args.model
    settings = Settings.load(args.config, args.dataset, args.symbol)
    reference, refdata_hash = replay_reference(args.dataset, settings.symbols)
    instruments = instrument_specs(reference, settings.cash)
    steps = replay_window(args.dataset, settings, "train")
    signature = experiment_signature(args.dataset, args.config, settings.end, refdata_hash=refdata_hash)
    _, result = train_checkpoint(model_dir, steps, instruments, settings, signature,
                                 args.timesteps, args.seed, experiment_id=args.config.stem)
    return training_summary(result)


def train_checkpoint(model_dir, steps, instruments, settings, signature, timesteps, seed, *,
                     experiment_id, alpha=DEFAULT_ALPHA, spec=ModelSpec(), episodes=None,
                     validation_steps=None, offline_checkpoint=None):
    from .learning import PortfolioEnv, save_checkpoint, train, train_episodes

    initial_path = None
    if offline_checkpoint is not None:
        with (offline_checkpoint / "training.json").open(encoding="utf-8") as handle:
            metadata = json.load(handle)
        validate_policy_symbols(metadata.get("tickers"), settings.symbols)
        if metadata.get("alpha", DEFAULT_ALPHA) != alpha:
            raise ValueError("The initial offline checkpoint must use this experiment's alpha.")
        if metadata.get("decision_ms", settings.decision_ms) != settings.decision_ms:
            raise ValueError("The initial offline checkpoint must use this experiment's decision cadence.")
        if checkpoint_algorithm(metadata) != spec.algorithm:
            raise ValueError("The initial offline checkpoint must use this experiment's model algorithm.")
        initial_path = offline_checkpoint / spec.checkpoint_name
        if not initial_path.is_file():
            raise ValueError(f"No offline weights at {initial_path}.")

    model_dir.mkdir(parents=True)
    orders_dir = Path("experiments").resolve() / experiment_id / "logs" / "orders"
    orders_dir.mkdir(parents=True, exist_ok=True)
    orders_log = orders_dir / f"train-{time_ns()}.jsonl"
    requested_steps = timesteps if episodes is None else episodes * len(steps)
    result = {"signature": signature, "tickers": settings.symbols, "seed": seed,
              "alpha": alpha, "model": asdict(spec), "decision_ms": settings.decision_ms,
              "training_intervals": len(steps), "orders_log": str(orders_log),
              "requested_timesteps": requested_steps}

    def progress(actual_steps, details):
        result.update(
            completed_episodes=logger.completed,
            elapsed_seconds=round(perf_counter() - logger.started, 3),
            last_episode_pnl=logger.last_pnl, pnl_currency=logger.last_currency,
            actual_timesteps=actual_steps,
            **details,
        )
        pending = model_dir / "training.pending.json"
        write_json(pending, result)
        pending.replace(model_dir / "training.json")

    def validation_pnl(model):
        portfolio = evaluate(spec.algorithm, instruments, settings, validation_steps, model, alpha)
        return D(portfolio.decisions[-1]["portfolio_value"]) - settings.initial_cash

    with ((model_dir / "episodes.jsonl").open("w", encoding="utf-8") as stream,
          orders_log.open("x", encoding="utf-8") as order_stream):
        logger = EpisodeLogger(stream, order_stream)
        env = PortfolioEnv(steps, instruments, settings, alpha, logger=logger)
        if episodes is None:
            model = train(env, timesteps, seed, spec)
            save_checkpoint(model, model_dir / spec.checkpoint_name)
            progress(model.num_timesteps, {})
        else:
            result["validation_currency"] = Portfolio(instruments, settings).valuation_currency
            if initial_path is not None:
                result["initial_offline_checkpoint"] = str(initial_path)
            model = train_episodes(env, episodes, seed, spec, model_dir, validation_pnl,
                                   initial_path, progress)
            progress(result["actual_timesteps"], {})
    return model, result


def training_summary(result):
    keys = ("elapsed_seconds", "completed_episodes", "actual_timesteps",
            "last_episode_pnl", "pnl_currency")
    return {key: result[key] for key in keys if key in result}


def backtest(args) -> dict:
    settings = Settings.load(args.config, args.dataset, args.symbol)
    settings = replace(settings, fee_multiplier=args.fee_multiplier,
                       latency_ms=round(settings.latency_ms * args.latency_multiplier))
    settings.validate_execution()
    reference, refdata_hash = replay_reference(args.dataset, settings.symbols)
    signature = experiment_signature(args.dataset, args.config, settings.end, refdata_hash=refdata_hash)
    model = None
    alpha = DEFAULT_ALPHA
    if args.policy in MODEL_ALGORITHMS:
        if args.model is None:
            raise ValueError("Model backtesting requires --model pointing to the training directory.")
        with (args.model / "training.json").open(encoding="utf-8") as handle:
            metadata = json.load(handle)
        validate_policy_symbols(metadata.get("tickers"), settings.symbols)
        if metadata["signature"] != signature:
            raise ValueError("The evaluation data and base config must match the frozen experiment.")
        if checkpoint_algorithm(metadata) != args.policy:
            raise ValueError("The checkpoint algorithm must match --policy.")
        alpha = metadata.get("alpha", DEFAULT_ALPHA)
        model = load_policy(args.model)

    instruments = instrument_specs(reference, settings.cash)
    steps = replay_window(args.dataset, settings, args.split)
    portfolio = evaluate(args.policy, instruments, settings, steps, model, alpha)
    result = {
        "policy": args.policy, "split": args.split, "signature": signature, "tickers": settings.symbols,
        "intervals": len(steps), "effective_latency_ms": settings.latency_ms,
        "effective_fee_bps": str(settings.fee_rate * 10_000),
        **portfolio.summary(),
    }
    return write_evaluation(args.output, portfolio, result)


def load_policy(directory: Path):
    from .learning import load_checkpoint

    with (directory / "training.json").open(encoding="utf-8") as handle:
        algorithm = checkpoint_algorithm(json.load(handle))
    return load_checkpoint(directory / f"{algorithm}.zip", algorithm)


def evaluate(policy, instruments, settings, steps, model=None, alpha=DEFAULT_ALPHA) -> Portfolio:
    portfolio = Portfolio(instruments, settings)
    adapter = get_alpha(alpha)
    for index, interval in enumerate(steps):
        observation = None
        if policy in MODEL_ALGORITHMS:
            observation = adapter.observation(portfolio, interval)
            action, _ = model.predict(observation, deterministic=True)
            targets = adapter.targets(action, settings)
        else:
            targets = baseline(policy, interval, settings.max_weight, index)
        portfolio.step(interval, targets, observation=observation)
    return portfolio


def write_evaluation(output: Path, portfolio: Portfolio, result: dict) -> dict:
    output.mkdir(parents=True)
    with (output / "decisions.jsonl").open("w", encoding="utf-8") as handle:
        for decision in portfolio.decisions:
            handle.write(json.dumps(decision, allow_nan=False) + "\n")
    columns = ["decision_ns", "arrival_ns", "symbol", "side", "requested", "limit", "filled",
               "vwap", "notional", "fee", "status"]
    with (output / "orders.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(portfolio.orders)
    write_json(output / "summary.json", result)
    return result


def run_experiment(args) -> dict:
    experiment = load_experiment(args.config)
    output = args.output.resolve() if args.output is not None else experiment.output
    first, last = quote_time_bounds(experiment.dataset)
    stage = getattr(args, "stage", None)
    seed = getattr(args, "seed", None)
    if seed is not None:
        if not isinstance(experiment, TrainingExperiment) or stage not in (None, "all", "train"):
            raise ValueError("--seed is only available when running or checking training.")
        experiment = replace(experiment, seed=validate_seed(seed))
    if isinstance(experiment, TrainingExperiment):
        return run_training_experiment(args, experiment, output, first, last, stage or "all")
    if stage is not None:
        raise ValueError("--stage requires an experiment with [training].")
    return run_frozen_experiment(args, experiment, output, first, last)


def run_training_experiment(args, experiment, output, first, last, stage) -> dict:
    settings = experiment.settings
    if settings.start < first or settings.end - 1 > last:
        raise ValueError(f"[splits] must fit in the finalized recording ({utc_time(first)} to {utc_time(last)}).")
    windows = settings.windows()
    if stage != "all":
        windows = {stage: windows[stage]}
    replay_windows = windows
    if stage == "train" and experiment.episodes is not None:
        replay_windows = {**windows, "validation": settings.windows()["validation"]}
    for split, (start, end) in replay_windows.items():
        if end - start < settings.decision_ms * MS:
            raise ValueError(f"The {split} split must contain at least one full decision interval.")

    reference, refdata_hash = replay_reference(experiment.dataset, settings.symbols)
    instruments = instrument_specs(reference, settings.cash)
    steps = {split: replay_window(experiment.dataset, settings, split) for split in replay_windows}
    model_dir = output / experiment.model_dir
    result = {
        "dataset": str(experiment.dataset),
        "model": str(model_dir),
        "model_spec": asdict(experiment.model),
        "alpha": experiment.alpha,
        "artifact_formats": ARTIFACT_FORMATS,
        "output": str(output),
        "stage": stage,
        "tickers": settings.symbols,
        "requested_policies": experiment.policies,
        "recording": {"first_event": utc_time(first), "last_event": utc_time(last)},
        "splits": {split: window_report(start, end, steps[split], settings.symbols)
                   for split, (start, end) in replay_windows.items()},
        "execution": execution_report(settings),
        "training": {"seed": experiment.seed},
    }
    if experiment.episodes is None:
        result["training"]["requested_timesteps"] = experiment.timesteps
    else:
        result["training"]["requested_episodes"] = experiment.episodes
        if "train" in steps:
            result["training"]["requested_timesteps"] = experiment.episodes * len(steps["train"])
    if args.check:
        return result
    destinations = [model_dir if split == "train" else output / split for split in windows]
    if stage == "all":
        destinations.append(output / "comparison.json")
    for path in destinations:
        if path.exists():
            raise ValueError(f"Artifact already exists at {path}. Choose a new experiment output or stage.")

    signature = experiment_signature(experiment.dataset, args.config, settings.end,
                                     refdata_hash=refdata_hash)
    if "train" in steps:
        options = {}
        if experiment.episodes is not None:
            options = {"episodes": experiment.episodes, "validation_steps": steps["validation"],
                       "offline_checkpoint": experiment.offline_checkpoint}
        model, result["training"] = train_checkpoint(
            model_dir, steps["train"], instruments, settings, signature,
            experiment.timesteps, experiment.seed, experiment_id=experiment.experiment_id,
            alpha=experiment.alpha, spec=experiment.model, **options,
        )
        if stage == "train":
            return training_summary(result["training"])
    else:
        checkpoint_path = model_dir / "training.json"
        if not checkpoint_path.is_file():
            raise ValueError(f"No checkpoint metadata at {checkpoint_path}. Run --stage train first.")
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        validate_policy_symbols(checkpoint.get("tickers"), settings.symbols)
        if checkpoint["signature"] != signature or checkpoint.get("alpha", DEFAULT_ALPHA) != experiment.alpha:
            raise ValueError("The checkpoint must match this experiment config, capture, and alpha.")
        if checkpoint_algorithm(checkpoint) != experiment.model.algorithm:
            raise ValueError("The checkpoint algorithm must match [model].algorithm.")
        model = load_policy(model_dir)
        result["training"] = checkpoint

    result["signature"] = signature
    result["evaluation"] = {}
    for split in ("validation", "test"):
        if split not in steps:
            continue
        split_dir = output / split
        split_dir.mkdir(parents=True)
        context = {"split": split, "tickers": settings.symbols, "signature": signature,
                   "alpha": experiment.alpha, **result["splits"][split]}
        metrics = compare_policies(experiment.policies[split], split_dir, instruments, settings,
                                   steps[split], model, context, experiment.alpha)
        result["evaluation"][split] = metrics
        write_json(split_dir / "comparison.json", {**context, "policies": metrics})
    if stage == "all":
        write_json(output / "comparison.json", result)
    return result


def run_frozen_experiment(args, experiment, output, first, last) -> dict:
    if experiment.start < first or experiment.end - 1 > last:
        raise ValueError(f"[window] must fit in the finalized recording ({utc_time(first)} to {utc_time(last)}).")

    settings = experiment.settings(first)
    if experiment.end - experiment.start < settings.decision_ms * MS:
        raise ValueError("[window] must contain at least one full decision interval.")
    with (experiment.model / "training.json").open(encoding="utf-8") as handle:
        checkpoint = json.load(handle)
    validate_policy_symbols(checkpoint.get("tickers"), settings.symbols)
    alpha = checkpoint.get("alpha", DEFAULT_ALPHA)
    get_alpha(alpha)
    if file_sha256(experiment.training_config) != checkpoint["signature"]["config"]:
        raise ValueError("[experiment].training_config must match the checkpoint's original TOML.")
    algorithm = checkpoint_algorithm(checkpoint)
    policies = experiment.policies or (algorithm,)
    if algorithm not in policies:
        raise ValueError("The checkpoint algorithm must appear in [experiment].policies.")
    if not (experiment.model / f"{algorithm}.zip").is_file():
        raise ValueError(f"No {algorithm.upper()} checkpoint found in {experiment.model}.")

    reference, refdata_hash = replay_reference(experiment.dataset, settings.symbols)
    instruments = instrument_specs(reference, settings.cash)
    steps = replay_period(experiment.dataset, settings, experiment.start, experiment.end)
    result = {
        "dataset": str(experiment.dataset),
        "model": str(experiment.model),
        "alpha": alpha,
        "output": str(output),
        "tickers": settings.symbols,
        "requested_policies": policies,
        "recording": {"first_event": utc_time(first), "last_event": utc_time(last),
                      "first_receive_ns": first, "last_receive_ns": last},
        **window_report(experiment.start, experiment.end, steps, settings.symbols),
        "execution": execution_report(settings),
    }
    if args.check:
        return result
    if output.exists():
        raise ValueError(f"Choose a new experiment output directory: {output}.")
    model = load_policy(experiment.model)
    result["signature"] = experiment_signature(experiment.dataset, args.config, experiment.end,
                                               refdata_hash=refdata_hash)
    result["checkpoint_signature"] = checkpoint["signature"]
    output.mkdir(parents=True)
    result["policies"] = compare_policies(
        policies, output, instruments, settings, steps, model, result, alpha,
    )
    write_json(output / "comparison.json", result)
    return result


def window_report(start, end, steps, symbols) -> dict:
    return {
        "window": {"start": utc_time(start), "end": utc_time(end)},
        "intervals": len(steps),
        "usable_decision_quotes": {
            symbol: sum(step.decision.quotes[index] is not None for step in steps)
            for index, symbol in enumerate(symbols)
        },
    }


def compare_policies(requested, output, instruments, settings, steps, model, context,
                     alpha=DEFAULT_ALPHA) -> dict:
    policies = {}
    for policy in requested:
        portfolio = evaluate(policy, instruments, settings, steps, model, alpha)
        metrics = portfolio.summary()
        write_evaluation(output / policy, portfolio, {"policy": policy, **context, **metrics})
        policies[policy] = metrics
    return policies


def positive(value: str) -> D:
    try:
        number = D(value)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("Use a positive finite number.") from exc
    if not number.is_finite() or number <= 0:
        raise argparse.ArgumentTypeError("Use a positive finite number.")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    refdata = commands.add_parser(
        "refdata", aliases=["reference"], help="Refresh MongoDB refdata or query it as of a UTC time.",
    )
    refdata.add_argument("--output", type=Path, help="Optionally export the assembled catalog as JSON.")
    refdata.add_argument("--as-of", type=parse_timestamp, help="Read MongoDB at this timestamp without refreshing.")
    dumper = commands.add_parser("capture", help="Record public spot books and trades into Parquet.")
    dumper.add_argument("--output-root", "--dataset", type=Path, default=DEFAULT_CAPTURE_ROOT,
                        help="Parent directory for timestamped runs (default: data/captures).")
    tickers = dumper.add_mutually_exclusive_group(required=True)
    tickers.add_argument("--symbol", action="append", help="Ticker to record. Repeat for each ticker.")
    tickers.add_argument("--symbols", help="Comma-separated tickers to record, in capture order.")
    duration = dumper.add_mutually_exclusive_group()
    duration.add_argument("--seconds", type=positive, default=D(60))
    duration.add_argument("--continuous", action="store_true", help="Capture until Ctrl-C.")
    importer = commands.add_parser("db-ingest", help="Import finalized capture files into chDB.")
    importer.add_argument("--dataset", type=Path, required=True, help="Capture run directory.")
    importer.add_argument("--db", type=Path, default=DEFAULT_MARKET_DB)
    importer.add_argument("--follow", action="store_true", help="Import new finalized hours until Ctrl-C.")
    history = commands.add_parser("db-query", help="Run a read-only market-history SQL query in chDB.")
    history.add_argument("--db", type=Path, default=DEFAULT_MARKET_DB)
    history.add_argument("sql")
    candles = commands.add_parser("candles", help="Aggregate recorded trade prints to OHLCV.")
    candles.add_argument("--dataset", type=Path, required=True)
    candles.add_argument("--output", type=Path, required=True)
    candles.add_argument("--minutes", type=int, default=1)
    setup = commands.add_parser("train", help="Train and save one PPO checkpoint.")
    evaluate = commands.add_parser("backtest", help="Evaluate a baseline or frozen model checkpoint.")
    for command in (setup, evaluate):
        command.add_argument("--dataset", type=Path, required=True)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--symbol", action="append", required=True,
                             help="Ticker in portfolio order. Repeat for each ticker.")
    setup.add_argument("--model", type=Path, required=True)
    setup.add_argument("--timesteps", type=int, default=10_000)
    setup.add_argument("--seed", type=int, default=42)
    evaluate.add_argument("--model", type=Path)
    evaluate.add_argument("--policy", choices=POLICIES, required=True)
    evaluate.add_argument("--split", choices=("train", "validation", "test"), required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--latency-multiplier", type=positive, default=D(1))
    evaluate.add_argument("--fee-multiplier", type=positive, default=D(1))
    experiment = commands.add_parser("experiment", help="Train or evaluate a model checkpoint from TOML.")
    experiment.add_argument("--stage", choices=("all", "train", "validation", "test"),
                            help="Choose a stage of a training experiment (default: all).")
    experiment.add_argument("--config", type=Path, required=True)
    experiment.add_argument("--seed", type=int, help="Override [training].seed for this run.")
    experiment.add_argument("--check", action="store_true", help="Validate and show coverage without training or evaluating.")
    experiment.add_argument("--output", type=Path, help="Override the experiment's output directory.")
    args = parser.parse_args()
    try:
        if args.command in {"reference", "refdata"}:
            if args.output is not None and args.output.exists():
                raise ValueError("Choose a new filename for the reference snapshot.")
            data, updates = query_refdata(args.as_of)
            result = {"as_of": data["fetched_at"], "instruments": len(data["instruments"]), **updates}
            if args.output is not None:
                write_json(args.output, data)
                result["output"] = str(args.output)
        elif args.command == "capture":
            logging.basicConfig(level=logging.INFO, format="%(message)s")
            requested = args.symbol if args.symbols is None else args.symbols.split(",")
            catalog, _ = query_refdata()
            metadata = capture_refdata(catalog, requested)
            seconds = None if args.continuous else float(args.seconds)
            result = capture(args.output_root, metadata, seconds, refresh_catalog=query_refdata)
        elif args.command == "db-ingest":
            result = ingest(args.dataset, args.db, follow=args.follow)
            if result is None:
                return
        elif args.command == "db-query":
            print(query(args.db, args.sql), end="")
            return
        elif args.command == "candles":
            result = {"bars": export_candles(args.dataset, args.output, args.minutes),
                      "output": str(args.output)}
        elif args.command == "train":
            result = training(args)
        elif args.command == "experiment":
            result = run_experiment(args)
        else:
            result = backtest(args)
    except (ImportError, InvalidOperation, KeyError, OSError, ValueError, URLError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
