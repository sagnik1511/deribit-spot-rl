"""Commands for market capture, training and evaluation."""

import argparse
import csv
from dataclasses import replace
from decimal import InvalidOperation
import hashlib
import json
import logging
from pathlib import Path
from urllib.error import URLError

from .candles import export_candles
from .data import DEFAULT_CAPTURE_ROOT, capture, hour_filename, read_parquet_events, stream_files, write_json
from .portfolio import Portfolio, action_weights, baseline
from .refdata import (
    INSTRUMENTS_FILE, capture_refdata, validate_policy_symbols,
)
from .refdata_store import parse_timestamp, query_refdata
from .replay import D, Settings, instrument_specs, replay_reference, replay_window


def experiment_signature(dataset: Path, config: Path, end_ns: int | None = None, *,
                         refdata_hash: str | None = None) -> dict:
    if refdata_hash is None:
        with (dataset / INSTRUMENTS_FILE).open("rb") as handle:
            refdata_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    with config.open("rb") as handle:
        config_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    legacy = dataset / "events.parquet"
    if legacy.is_file():
        with legacy.open("rb") as handle:
            events_hash = hashlib.file_digest(handle, "sha256").hexdigest()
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
    from .learning import PortfolioEnv, train

    if args.timesteps < 1:
        raise ValueError("Training timesteps must be positive.")
    model_dir = args.model
    settings = Settings.load(args.config, args.dataset, args.symbol)
    reference, refdata_hash = replay_reference(args.dataset, settings.symbols)
    instruments = instrument_specs(reference)
    steps = replay_window(args.dataset, settings, "train")
    signature = experiment_signature(args.dataset, args.config, settings.end, refdata_hash=refdata_hash)
    model_dir.mkdir(parents=True)
    model = train(PortfolioEnv(steps, instruments, settings), args.timesteps, args.seed)
    model.save(model_dir / "ppo.zip")
    result = {"signature": signature, "tickers": settings.symbols, "seed": args.seed,
              "training_intervals": len(steps),
              "requested_timesteps": args.timesteps, "actual_timesteps": model.num_timesteps}
    write_json(model_dir / "training.json", result)
    return result


def backtest(args) -> dict:
    settings = Settings.load(args.config, args.dataset, args.symbol)
    settings = replace(settings, fee_multiplier=args.fee_multiplier,
                       latency_ms=round(settings.latency_ms * args.latency_multiplier))
    settings.validate_execution()
    reference, refdata_hash = replay_reference(args.dataset, settings.symbols)
    signature = experiment_signature(args.dataset, args.config, settings.end, refdata_hash=refdata_hash)
    model = None
    if args.policy == "ppo":
        if args.model is None:
            raise ValueError("PPO backtesting requires --model pointing to the training directory.")
        with (args.model / "training.json").open(encoding="utf-8") as handle:
            metadata = json.load(handle)
        validate_policy_symbols(metadata.get("tickers"), settings.symbols)
        if metadata["signature"] != signature:
            raise ValueError("The evaluation data and base config must match the frozen experiment.")
        from stable_baselines3 import PPO

        model = PPO.load(args.model / "ppo.zip", device="cpu")

    instruments = instrument_specs(reference)
    steps = replay_window(args.dataset, settings, args.split)
    portfolio = Portfolio(instruments, settings)
    for index, interval in enumerate(steps):
        if model is None:
            targets = baseline(args.policy, interval, settings.max_weight, index)
        else:
            action, _ = model.predict(portfolio.observation(interval), deterministic=True)
            targets = action_weights(action, settings.max_weight)
        portfolio.step(interval, targets)

    args.output.mkdir(parents=True)
    with (args.output / "decisions.jsonl").open("w", encoding="utf-8") as handle:
        for decision in portfolio.decisions:
            handle.write(json.dumps(decision, allow_nan=False) + "\n")
    columns = ["decision_ns", "arrival_ns", "symbol", "side", "requested", "limit", "filled",
               "vwap", "notional", "fee", "status"]
    with (args.output / "orders.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(portfolio.orders)
    result = {
        "policy": args.policy, "split": args.split, "signature": signature, "tickers": settings.symbols,
        "intervals": len(steps), "effective_latency_ms": settings.latency_ms,
        "effective_fee_bps": str(settings.fee_rate * 10_000),
        **portfolio.summary(),
    }
    write_json(args.output / "summary.json", result)
    return result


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
    dumper.add_argument("--symbol", action="append", required=True, help="Ticker to record. Repeat for each ticker.")
    duration = dumper.add_mutually_exclusive_group()
    duration.add_argument("--seconds", type=positive, default=D(60))
    duration.add_argument("--continuous", action="store_true", help="Capture until Ctrl-C.")
    candles = commands.add_parser("candles", help="Aggregate recorded trade prints to OHLCV.")
    candles.add_argument("--dataset", type=Path, required=True)
    candles.add_argument("--output", type=Path, required=True)
    candles.add_argument("--minutes", type=int, default=1)
    setup = commands.add_parser("train", help="Train and save one PPO checkpoint.")
    evaluate = commands.add_parser("backtest", help="Evaluate a baseline or frozen PPO checkpoint.")
    for command in (setup, evaluate):
        command.add_argument("--dataset", type=Path, required=True)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--symbol", action="append", required=True,
                             help="Ticker in portfolio order. Repeat for each ticker.")
    setup.add_argument("--model", type=Path, required=True)
    setup.add_argument("--timesteps", type=int, default=10_000)
    setup.add_argument("--seed", type=int, default=42)
    evaluate.add_argument("--model", type=Path)
    evaluate.add_argument("--policy", choices=("equal-weight", "momentum", "ppo"), required=True)
    evaluate.add_argument("--split", choices=("train", "validation", "test"), required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--latency-multiplier", type=positive, default=D(1))
    evaluate.add_argument("--fee-multiplier", type=positive, default=D(1))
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
            catalog, _ = query_refdata()
            metadata = capture_refdata(catalog, args.symbol)
            seconds = None if args.continuous else float(args.seconds)
            result = capture(args.output_root, metadata, seconds, refresh_catalog=query_refdata)
        elif args.command == "candles":
            result = {"bars": export_candles(args.dataset, args.output, args.minutes),
                      "output": str(args.output)}
        elif args.command == "train":
            result = training(args)
        else:
            result = backtest(args)
    except (ImportError, InvalidOperation, KeyError, OSError, ValueError, URLError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
