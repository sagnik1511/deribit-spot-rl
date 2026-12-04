"""Commands for market capture, training and evaluation."""

import argparse
import csv
from dataclasses import replace
from decimal import InvalidOperation
import hashlib
import json
from pathlib import Path
from urllib.error import URLError

from .candles import export_candles
from .data import capture, write_json
from .portfolio import Portfolio, action_weights, baseline
from .refdata import INSTRUMENTS_FILE, define_universe, read_refdata, reference_data
from .replay import D, Settings, load_instruments, replay_window


def experiment_signature(dataset: Path, config: Path) -> dict:
    files = {"events": dataset / "events.parquet", "instruments": dataset / INSTRUMENTS_FILE,
             "config": config}
    signature = {}
    for name, path in files.items():
        with path.open("rb") as handle:
            signature[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    return signature


def training(args) -> dict:
    from .learning import PortfolioEnv, train

    if args.timesteps < 1:
        raise ValueError("Training timesteps must be positive.")
    model_dir = args.model
    settings = Settings.load(args.config, args.dataset)
    instruments = load_instruments(args.dataset, settings.symbols)
    steps = replay_window(args.dataset, settings, "train")
    signature = experiment_signature(args.dataset, args.config)
    model_dir.mkdir(parents=True)
    model = train(PortfolioEnv(steps, instruments, settings), args.timesteps, args.seed)
    model.save(model_dir / "ppo.zip")
    result = {"signature": signature, "tickers": settings.symbols, "seed": args.seed,
              "training_intervals": len(steps),
              "requested_timesteps": args.timesteps, "actual_timesteps": model.num_timesteps}
    write_json(model_dir / "training.json", result)
    return result


def backtest(args) -> dict:
    settings = Settings.load(args.config, args.dataset)
    settings = replace(settings, fee_multiplier=args.fee_multiplier,
                       latency_ms=round(settings.latency_ms * args.latency_multiplier))
    settings.validate_execution()
    instruments = load_instruments(args.dataset, settings.symbols)
    steps = replay_window(args.dataset, settings, args.split)
    signature = experiment_signature(args.dataset, args.config)
    model = None
    if args.policy == "ppo":
        from stable_baselines3 import PPO

        if args.model is None:
            raise ValueError("PPO backtesting requires --model pointing to the training directory.")
        with (args.model / "training.json").open(encoding="utf-8") as handle:
            if json.load(handle)["signature"] != signature:
                raise ValueError("The evaluation data and base config must match the frozen experiment.")
        model = PPO.load(args.model / "ppo.zip", device="cpu")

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
    reference = commands.add_parser("reference", help="Fetch public Deribit spot metadata.")
    reference.add_argument("--output", type=Path, required=True)
    refdata = commands.add_parser("refdata", help="Resolve a ticker list and save its universe.")
    refdata.add_argument("tickers", nargs="+", help="Deribit spot instrument names in portfolio order.")
    refdata.add_argument("--output", type=Path, required=True)
    dumper = commands.add_parser("capture", help="Record public spot books and trades into Parquet.")
    dumper.add_argument("--dataset", type=Path, required=True)
    source = dumper.add_mutually_exclusive_group(required=True)
    source.add_argument("--refdata", type=Path, help="Universe file from dsrl refdata.")
    source.add_argument("--symbol", action="append", help="Resolve tickers at capture time.")
    dumper.add_argument("--seconds", type=positive, default=D(60))
    candles = commands.add_parser("candles", help="Aggregate recorded trade prints to OHLCV.")
    candles.add_argument("--dataset", type=Path, required=True)
    candles.add_argument("--output", type=Path, required=True)
    candles.add_argument("--minutes", type=int, default=1)
    setup = commands.add_parser("train", help="Train and save one PPO checkpoint.")
    evaluate = commands.add_parser("backtest", help="Evaluate a baseline or frozen PPO checkpoint.")
    for command in (setup, evaluate):
        command.add_argument("--dataset", type=Path, required=True)
        command.add_argument("--config", type=Path, required=True)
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
            if args.output.exists():
                raise ValueError("Choose a new filename for the reference snapshot.")
            data = reference_data()
            if args.command == "refdata":
                data = define_universe(data, args.tickers)
            write_json(args.output, data)
            result = {"instruments": len(data["instruments"]), "output": str(args.output)}
            if args.command == "refdata":
                result["tickers"] = [item["instrument_name"] for item in data["instruments"]]
        elif args.command == "capture":
            metadata = (read_refdata(args.refdata) if args.refdata
                        else define_universe(reference_data(), args.symbol))
            result = capture(args.dataset, metadata, float(args.seconds))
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
