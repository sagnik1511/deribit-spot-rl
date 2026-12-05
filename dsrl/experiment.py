"""Configuration for training and evaluating portfolio experiments."""

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
import tomllib

from .alphas import DEFAULT_ALPHA, MULTI_QUOTE_ALPHA, get_alpha
from .refdata import normalize_symbols
from .replay import Settings, utc_ns

OFF_POLICY_ALGORITHMS = ("sac", "td3")
MODEL_ALGORITHMS = ("ppo", "a2c", *OFF_POLICY_ALGORITHMS)
POLICIES = ("equal-weight", "momentum", *MODEL_ALGORITHMS)
EXECUTION_FIELDS = {
    "initial_cash": Decimal,
    "decision_ms": int,
    "latency_ms": int,
    "stale_ms": int,
    "depth": int,
    "max_weight": float,
    "deadband": float,
    "limit_bps": Decimal,
    "fee_bps": Decimal,
}

ARTIFACT_FORMATS = {
    "checkpoint_format": "zip",
    "metadata_format": "json",
    "decisions_format": "jsonl",
    "orders_format": "csv",
}


@dataclass(frozen=True)
class ModelSpec:
    algorithm: str = "ppo"
    policy: str = "MlpPolicy"
    device: str = "cpu"
    n_steps: int | None = 128
    batch_size: int | None = 64
    buffer_size: int | None = None
    learning_starts: int | None = None

    @property
    def checkpoint_name(self) -> str:
        return f"{self.algorithm}.zip"

    @classmethod
    def load(cls, raw: dict):
        table = config_table(raw, "model", cls.__dataclass_fields__)
        algorithm = table.get("algorithm", "ppo")
        if algorithm not in MODEL_ALGORITHMS:
            raise ValueError(f"[model].algorithm must be one of: {', '.join(MODEL_ALGORITHMS)}.")
        if algorithm in OFF_POLICY_ALGORITHMS:
            if "n_steps" in table:
                raise ValueError("SAC and TD3 use a replay buffer. Remove [model].n_steps.")
            model = cls(**{"buffer_size": 100_000, "learning_starts": 256, **table, "n_steps": None})
            for field, minimum in (("buffer_size", 1), ("batch_size", 1), ("learning_starts", 0)):
                value = getattr(model, field)
                if type(value) is not int or value < minimum:
                    raise ValueError(f"[model].{field} must be an integer of at least {minimum}.")
        else:
            if table.keys() & {"buffer_size", "learning_starts"}:
                raise ValueError("[model].buffer_size and learning_starts are for SAC and TD3.")
            if algorithm == "a2c":
                if "batch_size" in table:
                    raise ValueError("A2C uses the full rollout. Remove [model].batch_size.")
                table = {**table, "batch_size": None}
            model = cls(**table)
            if type(model.n_steps) is not int or model.n_steps < 2:
                raise ValueError("[model].n_steps must be an integer of at least 2.")
            if (algorithm == "ppo" and (type(model.batch_size) is not int
                                        or not 2 <= model.batch_size <= model.n_steps
                                        or model.n_steps % model.batch_size)):
                raise ValueError("[model].n_steps must be divisible by batch_size, and batch_size must be at least 2.")

        if (model.policy, model.device) != ("MlpPolicy", "cpu"):
            raise ValueError("[model] supports MlpPolicy on cpu.")
        return model


def checkpoint_algorithm(metadata: dict) -> str:
    algorithm = metadata.get("model", {}).get("algorithm", "ppo")
    if algorithm not in MODEL_ALGORITHMS:
        raise ValueError(f"Unsupported checkpoint algorithm: {algorithm!r}.")
    return algorithm


def config_table(raw, name, fields):
    table = raw.get(name, {})
    if not isinstance(table, dict):
        raise ValueError(f"Use a [{name}] TOML table.")
    unknown = table.keys() - fields.keys()
    if unknown:
        raise ValueError(f"Unknown [{name}] options: {', '.join(sorted(unknown))}.")
    return table


def validate_seed(seed: int) -> int:
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("The model seed must be an integer from 0 to 4294967295.")
    return seed


@dataclass(frozen=True)
class TrainingExperiment:
    experiment_id: str
    dataset: Path
    output: Path
    settings: Settings
    policies: dict[str, tuple[str, ...]]
    model: ModelSpec
    alpha: str
    model_dir: str
    timesteps: int | None
    episodes: int | None
    offline_checkpoint: Path | None
    seed: int

    @classmethod
    def load(cls, filename: Path, raw: dict):
        experiment = raw["experiment"]
        training = raw["training"]
        if not isinstance(experiment, dict) or not isinstance(training, dict):
            raise ValueError("Use [experiment] and [training] TOML tables.")
        unknown = training.keys() - {"timesteps", "episodes", "offline_checkpoint", "seed"}
        if unknown:
            raise ValueError(f"Unknown [training] options: {', '.join(sorted(unknown))}.")
        episodes = training.get("episodes")
        if "episodes" in training and "timesteps" in training:
            raise ValueError("Set either [training].episodes or [training].timesteps.")
        if episodes is not None and (type(episodes) is not int or episodes < 1):
            raise ValueError("[training].episodes must be a positive integer.")
        if "offline_checkpoint" in training and episodes is None:
            raise ValueError("[training].offline_checkpoint requires episodes.")
        timesteps = training.get("timesteps", 10_000) if episodes is None else None
        seed = validate_seed(training.get("seed", 42))
        if episodes is None and (type(timesteps) is not int or timesteps < 1):
            raise ValueError("[training].timesteps must be a positive integer.")

        base = filename.resolve().parent
        offline_checkpoint = None
        if "offline_checkpoint" in training:
            value = training["offline_checkpoint"]
            if not isinstance(value, str) or not value.strip():
                raise ValueError("[training].offline_checkpoint must be a model directory path.")
            offline_checkpoint = (base / value).resolve()
        dataset = experiment_path(base, experiment, "dataset")
        artifacts = config_table(raw, "artifacts", {**ARTIFACT_FORMATS, "directory": "", "model_dir": ""})
        output = (experiment_path(base, artifacts, "directory") if "directory" in artifacts
                  else experiment_path(base, experiment, "output"))
        for field, supported in ARTIFACT_FORMATS.items():
            if artifacts.get(field, supported) != supported:
                raise ValueError(f"[artifacts].{field} supports {supported!r}.")
        model_dir = artifacts.get("model_dir", "model")
        if (not isinstance(model_dir, str) or not model_dir.strip()
                or Path(model_dir).name != model_dir
                or model_dir in {".", "..", "validation", "test", "comparison.json"}):
            raise ValueError("[artifacts].model_dir must name a model subdirectory.")

        symbols = normalize_symbols(string_list(experiment["symbols"], "symbols"))
        model = ModelSpec.load(raw)
        default_policies = experiment_policies(
            experiment, [model.algorithm, "equal-weight", "momentum"], algorithm=model.algorithm,
        )
        validation = config_table(raw, "validation", {"policies": []})
        test = config_table(raw, "test", {"policies": []})
        policies = {
            "validation": experiment_policies(validation, default_policies, section="validation", algorithm=model.algorithm),
            "test": experiment_policies(test, default_policies, section="test", algorithm=model.algorithm),
        }
        alpha = experiment.get("alpha", DEFAULT_ALPHA)
        get_alpha(alpha)
        execution_overrides(raw["execution"])
        settings = Settings.load(filename, dataset, symbols)
        if alpha == MULTI_QUOTE_ALPHA and settings.cash is None:
            raise ValueError(f"{MULTI_QUOTE_ALPHA} requires [cash].")
        experiment_id = experiment.get("id", filename.stem)
        if (not isinstance(experiment_id, str) or not experiment_id.strip()
                or Path(experiment_id).name != experiment_id or experiment_id in {".", ".."}
                or "\\" in experiment_id):
            raise ValueError("[experiment].id must be a single directory name.")
        return cls(experiment_id, dataset, output, settings, policies, model, alpha,
                   model_dir, timesteps, episodes, offline_checkpoint, seed)


@dataclass(frozen=True)
class EvaluationExperiment:
    dataset: Path
    model: Path
    training_config: Path
    output: Path
    symbols: tuple[str, ...]
    policies: tuple[str, ...] | None
    start: int
    end: int
    override: dict

    @classmethod
    def load(cls, filename: Path, raw: dict):
        base = filename.resolve().parent
        experiment = raw["experiment"]
        window = raw["window"]
        if not isinstance(experiment, dict) or not isinstance(window, dict):
            raise ValueError("Use [experiment] and [window] TOML tables.")
        paths = [experiment_path(base, experiment, name)
                 for name in ("dataset", "model", "training_config", "output")]
        symbols = normalize_symbols(string_list(experiment["symbols"], "symbols"))
        policies = experiment_policies(experiment, ()) if "policies" in experiment else None
        dates = [window[key] for key in ("start", "end")]
        if any(not isinstance(value, (str, datetime)) for value in dates):
            raise ValueError("Give [window].start and [window].end as timezone-aware timestamps.")
        start, end = map(utc_ns, dates)
        if start >= end:
            raise ValueError("[window].end must be later than [window].start.")
        return cls(*paths, symbols, policies, start, end, execution_overrides(raw.get("execution", {})))

    def settings(self, first_recorded_ns: int) -> Settings:
        base = Settings.load(self.training_config, self.dataset, self.symbols)
        settings = replace(base, start=first_recorded_ns, end=self.end, **self.override)
        settings.validate_execution()
        return settings


def load_experiment(filename: Path) -> TrainingExperiment | EvaluationExperiment:
    with filename.open("rb") as handle:
        raw = tomllib.load(handle, parse_float=Decimal)
    if "training" in raw:
        if "window" in raw:
            raise ValueError("Use [splits] for a training experiment.")
        return TrainingExperiment.load(filename, raw)
    return EvaluationExperiment.load(filename, raw)


def experiment_path(base: Path, experiment: dict, name: str) -> Path:
    value = experiment[name]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"[experiment].{name} must be a path.")
    return (base / value).resolve()


def experiment_policies(experiment: dict, default, *, section="experiment", algorithm=None) -> tuple[str, ...]:
    policies = tuple(string_list(experiment.get("policies", list(default)), "policies", section=section))
    models = tuple(policy for policy in policies if policy in MODEL_ALGORITHMS)
    if (len(models) != 1 or (algorithm is not None and models[0] != algorithm)
            or len(set(policies)) != len(policies) or any(policy not in POLICIES for policy in policies)):
        expected = algorithm or "one model (" + ", ".join(MODEL_ALGORITHMS) + ")"
        raise ValueError(f"[{section}].policies must include {expected} and can include each baseline once.")
    return policies


def string_list(value, name: str, *, section="experiment") -> list[str]:
    if not isinstance(value, list) or not value or any(not isinstance(item, str) for item in value):
        raise ValueError(f"[{section}].{name} must be a nonempty list of strings.")
    return value


def execution_overrides(table: dict) -> dict:
    if not isinstance(table, dict):
        raise ValueError("Use an [execution] TOML table.")
    overrides = {}
    for key, value in table.items():
        kind = EXECUTION_FIELDS.get(key)
        if kind is None:
            raise ValueError(f"Unknown [execution] option: {key}.")
        if kind is int:
            if type(value) is not int:
                raise ValueError(f"[execution].{key} must be an integer.")
            overrides[key] = value
            continue
        if isinstance(value, bool) or not isinstance(value, (str, int, Decimal)):
            raise ValueError(f"[execution].{key} must be a finite number.")
        try:
            number = Decimal(value)
        except InvalidOperation as exc:
            raise ValueError(f"[execution].{key} must be a finite number.") from exc
        if not number.is_finite():
            raise ValueError(f"[execution].{key} must be a finite number.")
        overrides[key] = kind(number)
    return overrides


def utc_time(timestamp_ns: int) -> str:
    seconds, nanos = divmod(timestamp_ns, 1_000_000_000)
    timestamp = datetime.fromtimestamp(seconds, timezone.utc) + timedelta(microseconds=nanos // 1000)
    return timestamp.isoformat().replace("+00:00", "Z")


def execution_report(settings: Settings) -> dict:
    report = {}
    for key in EXECUTION_FIELDS:
        value = getattr(settings, key)
        report[key] = str(value) if isinstance(value, Decimal) else value
    if settings.cash is not None:
        report["cash"] = {
            "valuation_currency": settings.cash.valuation_currency,
            "rates": {currency: str(rate) for currency, rate in settings.cash.rates.items()},
            "allocations": {currency: str(weight) for currency, weight in settings.cash.allocations.items()},
        }
    return report
