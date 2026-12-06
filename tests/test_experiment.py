from argparse import Namespace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from dsrl.alphas import ALPHAS
from dsrl.cli import run_experiment
from dsrl.data import quote_time_bounds
from dsrl.experiment import load_experiment
from dsrl.replay import replay_window
from tests.fixture import create_fixture


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        training_config = cls.root / "training.toml"
        create_fixture(cls.root / "capture", training_config)
        model = cls.root / "model"
        model.mkdir()
        (model / "ppo.zip").touch()
        cls.signature = {
            "config": hashlib.sha256(training_config.read_bytes()).hexdigest(),
            "events": "training capture fingerprint",
            "instruments": "training refdata fingerprint",
        }
        (model / "training.json").write_text(json.dumps({
            "tickers": ["AAA_USDC", "BBB_USDC"], "signature": cls.signature,
        }))

    def config(self, end="2025-01-01T00:46:00Z", overrides="", symbols=("AAA_USDC", "BBB_USDC")):
        with TemporaryDirectory(dir=self.root) as temp:
            output = Path(temp)
        path = output.with_suffix(".toml")
        path.write_text(f'''[experiment]
dataset = "capture"
model = "model"
training_config = "training.toml"
output = "{output.name}"
symbols = {json.dumps(symbols)}
policies = ["ppo", "equal-weight", "momentum"]

[window]
start = "2025-01-01T00:38:00Z"
end = "{end}"

[execution]
{overrides}
''')
        return path, output

    def test_check_resolves_window_and_execution_without_loading_the_model(self):
        config, output = self.config(overrides='initial_cash = "2000"\nlatency_ms = 200')
        with patch("dsrl.cli.load_policy") as load:
            result = run_experiment(Namespace(config=config, check=True, output=None))
        self.assertEqual(result["intervals"], 8)
        self.assertEqual(result["window"], {"start": "2025-01-01T00:38:00Z", "end": "2025-01-01T00:46:00Z"})
        self.assertEqual(result["recording"]["last_event"], "2025-01-01T00:48:00Z")
        self.assertEqual(result["execution"]["initial_cash"], "2000")
        self.assertEqual(result["execution"]["latency_ms"], 200)
        self.assertEqual(result["usable_decision_quotes"], {"AAA_USDC": 8, "BBB_USDC": 8})
        self.assertFalse(output.exists())
        load.assert_not_called()

    def test_rejects_out_of_range_period_and_invalid_execution_values(self):
        cases = [
            ("2025-01-01T01:00:00Z", "", "must fit in the finalized recording"),
            ("2025-01-01T00:38:30Z", "", "at least one full decision interval"),
            ("2025-01-01T00:46:00Z", "latency_ms = 60000", "latency within one decision interval"),
            ("2025-01-01T00:46:00Z", "depth = 1.5", "depth must be an integer"),
        ]
        for end, overrides, message in cases:
            with self.subTest(end=end, overrides=overrides):
                config, output = self.config(end, overrides)
                with self.assertRaisesRegex(ValueError, message):
                    run_experiment(Namespace(config=config, check=True, output=None))
                self.assertFalse(output.exists())

    def test_ticker_order_must_match_the_checkpoint(self):
        config, _ = self.config(symbols=("BBB_USDC", "AAA_USDC"))
        with self.assertRaisesRegex(ValueError, "PPO checkpoint requires this ticker order"):
            run_experiment(Namespace(config=config, check=True, output=None))

    def training_config(self, training="episodes = 2", validation=None):
        config, output = self.config()
        original = (self.root / "training.toml").read_text()
        if validation is not None:
            original = original.replace('"2025-01-01T00:24:00+00:00"', validation)
        config.write_text(f'''[experiment]
dataset = "capture"
output = "{output.name}"
symbols = ["AAA_USDC", "BBB_USDC"]

[training]
{training}

{original}''')
        return config, output

    def test_training_check_validates_all_splits_without_creating_output(self):
        config, output = self.training_config()
        with patch("dsrl.cli.train_checkpoint") as train:
            result = run_experiment(Namespace(config=config, check=True, output=None))
        self.assertEqual({split: report["intervals"] for split, report in result["splits"].items()},
                         {"train": 24, "validation": 12, "test": 12})
        self.assertFalse(output.exists())
        train.assert_not_called()

    def test_training_seed_override_does_not_edit_config(self):
        config, output = self.training_config(training="episodes = 3\nseed = 42")
        original = config.read_bytes()
        args = Namespace(config=config, check=True, stage="train", output=None, seed=123)
        self.assertEqual(run_experiment(args)["training"]["seed"], 123)
        self.assertEqual(config.read_bytes(), original)
        self.assertFalse(output.exists())
        args.seed = 2**32
        with self.assertRaisesRegex(ValueError, "seed must be an integer"):
            run_experiment(args)
        args.stage, args.seed = "validation", 123
        with self.assertRaisesRegex(ValueError, "only available.*training"):
            run_experiment(args)

    def test_a2c_experiment_uses_algorithm_specific_defaults(self):
        config, output = self.training_config(training="episodes = 2")
        content = config.read_text() + '''
[model]
algorithm = "a2c"
n_steps = 16
'''
        config.write_text(content)
        args = Namespace(config=config, check=True, output=None)
        result = run_experiment(args)
        self.assertEqual(result["model_spec"]["algorithm"], "a2c")
        self.assertIsNone(result["model_spec"]["batch_size"])
        for policies in result["requested_policies"].values():
            self.assertEqual(policies, ("a2c", "equal-weight", "momentum"))
        config.write_text(content + "batch_size = 8\n")
        with self.assertRaisesRegex(ValueError, "A2C uses the full rollout"):
            run_experiment(args)
        self.assertFalse(output.exists())

    def test_experience_replay_models_use_their_own_settings(self):
        for algorithm in ("sac", "td3"):
            with self.subTest(algorithm=algorithm):
                config, output = self.training_config(training="episodes = 2")
                content = config.read_text() + f'''
[model]
algorithm = "{algorithm}"
batch_size = 16
buffer_size = 128
learning_starts = 8
'''
                config.write_text(content)
                args = Namespace(config=config, check=True, output=None)
                result = run_experiment(args)
                spec = result["model_spec"]
                self.assertEqual(spec["algorithm"], algorithm)
                self.assertIsNone(spec["n_steps"])
                self.assertEqual(spec["buffer_size"], 128)
                self.assertEqual(spec["learning_starts"], 8)
                self.assertEqual(result["requested_policies"]["validation"],
                                 (algorithm, "equal-weight", "momentum"))
                config.write_text(content + "n_steps = 16\n")
                with self.assertRaisesRegex(ValueError, "Remove .*n_steps"):
                    run_experiment(args)
                self.assertFalse(output.exists())

    def test_episode_experiment_requires_validation_and_marks_to_capture_end(self):
        config, output = self.training_config(training="episodes = 3")
        config.write_text(config.read_text().replace(
            'end = "2025-01-01T00:48:00+00:00"', 'end = "capture_end"',
        ))
        train_args = Namespace(config=config, check=True, output=None, stage="train")
        result = run_experiment(train_args)
        self.assertEqual(set(result["splits"]), {"train", "validation"})
        self.assertEqual(result["training"]["requested_episodes"], 3)
        self.assertEqual(result["splits"]["train"]["intervals"], 24)
        self.assertFalse(output.exists())

        experiment = load_experiment(config)
        test = replay_window(experiment.dataset, experiment.settings, "test")
        self.assertEqual(test[-1].close.at_ns, quote_time_bounds(experiment.dataset)[1])

    def test_training_experiment_rejects_invalid_settings_and_boundaries(self):
        for training, validation, message in (
            ("timesteps = 8192", None, "Replace .*timesteps"),
            ("episodes = 0", None, "episodes must be a positive integer"),

            ("", None, "episodes must be a positive integer"),
            ("episodes = 1\nseed = -1", None, "seed must be an integer"),
            ("episodes = 1", "0", "Split timestamps must include a time zone"),
            ("episodes = 1", '"2025-01-01T00:00:30Z"', "train split must contain"),
        ):
            with self.subTest(training=training, validation=validation):
                config, output = self.training_config(training, validation)
                with self.assertRaisesRegex(ValueError, message):
                    run_experiment(Namespace(config=config, check=True, output=None))
                self.assertFalse(output.exists())

    def test_training_experiment_fits_only_the_train_split_and_compares_holdouts(self):
        config, output = self.training_config()
        model = Mock()
        model.predict.return_value = (np.array([1.0, 0.0, -1.0]), None)
        with patch("dsrl.cli.train_checkpoint", return_value=(model, {})) as train:
            result = run_experiment(Namespace(config=config, check=False, output=None))
        train.assert_called_once()
        self.assertEqual(len(train.call_args.args[1]), 24)
        self.assertEqual(model.predict.call_count, 24)
        self.assertEqual(set(result["evaluation"]), {"validation", "test"})
        for split in result["evaluation"]:
            self.assertEqual(set(result["evaluation"][split]), {"ppo", "equal-weight", "momentum"})
            self.assertTrue((output / split / "ppo" / "summary.json").is_file())
        self.assertTrue((output / "comparison.json").is_file())

    def test_validation_loads_same_experiment_checkpoint_and_uses_registered_alpha(self):
        config, output = self.training_config()
        config.write_text(config.read_text().replace(
            '[experiment]', '[experiment]\nalpha = "alpha-test-v1"', 1,
        ) + '''
[validation]
policies = ["ppo"]

[model]
n_steps = 32
batch_size = 16

[artifacts]
model_dir = "checkpoint"
''')
        adapter = Mock()
        adapter.observation.return_value = np.array([0.25, -0.25])
        adapter.targets.return_value = np.array([0.4, 0.4, 0.2])
        model = Mock()
        model.predict.return_value = (np.array([0.0]), None)

        def save_checkpoint(model_dir, steps, instruments, settings, signature, *args,
                            experiment_id, alpha, spec, validation_steps, offline_checkpoint):
            self.assertEqual(experiment_id, config.stem)
            self.assertEqual(len(steps), 24)
            self.assertEqual((spec.n_steps, spec.batch_size), (32, 16))
            model_dir.mkdir(parents=True)
            metadata = {"alpha": alpha, "tickers": settings.symbols, "signature": signature}
            (model_dir / "training.json").write_text(json.dumps(metadata))
            return model, metadata

        with (patch.dict(ALPHAS, {"alpha-test-v1": adapter}),
              patch("dsrl.cli.train_checkpoint", side_effect=save_checkpoint) as train,
              patch("dsrl.cli.load_policy", return_value=model) as load):
            run_experiment(Namespace(config=config, check=False, output=None, stage="train"))
            self.assertFalse((output / "test").exists())
            args = Namespace(config=config, check=False, output=None, stage="validation")
            result = run_experiment(args)
            train.assert_called_once()
            load.assert_called_once_with(output.resolve() / "checkpoint")
            self.assertEqual(set(result["evaluation"]["validation"]), {"ppo"})
            self.assertFalse((output / "test").exists())
            decision = (output / "validation" / "ppo" / "decisions.jsonl").read_text().splitlines()[0]
            self.assertEqual(json.loads(decision)["observation"], [0.25, -0.25])
            adapter.targets.assert_called()
            args.output = output / "unused"
            with self.assertRaisesRegex(ValueError, "Run --stage train first"):
                run_experiment(args)
            self.assertFalse(args.output.exists())

    def test_frozen_policy_writes_comparison_on_a_different_dataset(self):
        config, output = self.config()
        model = Mock()
        model.predict.return_value = (np.array([1.0, 0.0, -1.0]), None)
        with patch("dsrl.cli.load_policy", return_value=model) as load:
            result = run_experiment(Namespace(config=config, check=False, output=None))
        load.assert_called_once()
        self.assertEqual(model.predict.call_count, result["intervals"])
        model.learn.assert_not_called()
        self.assertEqual(result["checkpoint_signature"], self.signature)
        self.assertNotEqual(result["signature"]["events"], self.signature["events"])
        self.assertEqual(set(result["policies"]), {"ppo", "equal-weight", "momentum"})
        self.assertTrue((output / "comparison.json").is_file())
        for policy in result["policies"]:
            self.assertTrue((output / policy / "summary.json").is_file())
            self.assertTrue((output / policy / "decisions.jsonl").is_file())
            self.assertTrue((output / policy / "orders.csv").is_file())


if __name__ == "__main__":
    unittest.main()
