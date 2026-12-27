"""Pipeline adapters for WIBA (learning/wiba_trainer.py), so it trains and tests through training_manager like the
other models:

    pipe = training_manager.PipelineFactory(training_manager.ModelArchitecture.WIBA).make_training_pipeline()
    pipe.set_up(training_data_menu, validation_data_menu)   # menus: paths under data/training (generate_data_list)
    pipe.train(); pipe.save_model("my_wiba")                # -> learning/model/my_wiba.pth

The in-run validation is WIBA's own hold-out inside the training data (val_mode in config/wiba/trainer_config.yaml),
as in wiba_trainer.train_and_save; validation_data_menu is what the validator's test_model() reports on.
"""
import os
import sys

import yaml

from pipeline_adapters.base import Adapter
from pipeline_adapters.artifacts import DataFactoryArtifacts, ModelFactoryArtifacts, ValidatorArtifacts

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.append(_REPO)
from learning import wiba_trainer  # noqa: E402

CONFIG_FILE = os.path.join(_REPO, "learning", "config", "wiba", "trainer_config.yaml")


def load_config(config_file: str = CONFIG_FILE) -> dict:
    with open(config_file) as f:
        return yaml.safe_load(f)


class WibaDataFactoryAdapter(Adapter):
    def __init__(self, labels=("force", "torque"), extra_fields=(), config_file: str = CONFIG_FILE) -> None:
        """labels: ("force", "torque") = v1, one shared basis (deployed); ("force",) = the force-only model."""
        super().__init__()
        self.labels, self.extra_fields, self.config_file = tuple(labels), list(extra_fields), config_file

    def set_up(self, sample_data_menu: list, regenerate: bool = False) -> None:
        print("Setting up WIBA data factory...")
        self.implementation = wiba_trainer.WibaDataFactory(self.labels, self.extra_fields,
                                                           load_config(self.config_file)["val_mode"])

    def generate_artifacts(self, data_menu: list, can_inspect_data: bool = False) -> DataFactoryArtifacts:
        artifacts = DataFactoryArtifacts()
        artifacts.datasets = self.implementation.prepare(data_menu)          # wiba_trainer.WibaData
        artifacts.window = wiba_trainer.WINDOW
        artifacts.dim_of_input = artifacts.datasets.frame_dim
        artifacts.dim_of_label = artifacts.datasets.n_out
        artifacts.num_of_conditions = len(artifacts.datasets.files)
        return artifacts


class WibaModelFactoryAdapter(Adapter):
    def __init__(self, config_file: str = CONFIG_FILE) -> None:
        super().__init__()
        self.config_file = config_file

    def set_up(self, artifacts: DataFactoryArtifacts) -> None:
        print("Setting up WIBA net factory...")
        d = artifacts.datasets
        self.data = d
        self.implementation = wiba_trainer.WibaNetFactory(d.in_dim, d.frame_dim, d.n_out, d.Ct.shape[1],
                                                          load_config(self.config_file)["basis"])

    def generate_artifacts(self) -> ModelFactoryArtifacts:
        artifacts = ModelFactoryArtifacts()
        artifacts.wiba_net_factory = self.implementation
        artifacts.wiba_data = self.data          # the in-run validation uses the hold-out of the training data
        artifacts.config = self.implementation.generate_self_config()
        return artifacts


class WibaValidatorAdapter(Adapter):
    def set_up(self, artifacts_data: DataFactoryArtifacts, artifacts_model: ModelFactoryArtifacts) -> None:
        print("Setting up WIBA validator...")
        self.validator_instance = wiba_trainer.WibaEvaluator(getattr(artifacts_model, "wiba_data", None))
        self.artifacts_model = artifacts_model
        self.test_files = artifacts_data.datasets.files if artifacts_data is not None else []

    def generate_artifacts(self) -> ValidatorArtifacts:
        artifacts = ValidatorArtifacts()
        artifacts.in_run_validate = self.validator_instance.callback_validation
        return artifacts

    def test_model(self) -> dict:
        """Per-file RMSE of the saved (test pipeline) or just trained basis, per-file least-squares a."""
        pkg = getattr(self.artifacts_model, "wiba_checkpoint", None)
        if pkg is None:
            pkg = wiba_trainer.make_checkpoint(self.artifacts_model.wiba_data, self.artifacts_model.wiba_net_factory,
                                               self.artifacts_model.wiba_trainer)
        return wiba_trainer.WibaEvaluator.test_model(pkg, self.test_files)


class WibaTrainerAdapter(Adapter):
    def __init__(self, config_file: str = CONFIG_FILE) -> None:
        super().__init__()
        self.config_file = config_file

    def set_up(self, artifacts_data: DataFactoryArtifacts, artifacts_model: ModelFactoryArtifacts,
               artifacts_validator: ValidatorArtifacts) -> None:
        print("Setting up WIBA trainer...")
        cfg = load_config(self.config_file)
        self.implementation = wiba_trainer.WibaTrainer(artifacts_model.wiba_data, artifacts_model.wiba_net_factory,
                                                       artifacts_validator.in_run_validate, tuple(cfg["seeds"]),
                                                       int(cfg["epochs"]))
        artifacts_model.wiba_trainer = self.implementation      # the saver reads the best basis from it

    def train(self):
        self.implementation.train_model()

    def generate_results(self):
        return self.implementation.plot_loss()


class WibaModelSaver:
    def set_up(self, artifacts_model: ModelFactoryArtifacts, artifacts_data: DataFactoryArtifacts) -> None:
        self.artifacts_model = artifacts_model

    def save_model(self, name) -> str:
        m = self.artifacts_model
        return wiba_trainer.save_checkpoint(wiba_trainer.make_checkpoint(m.wiba_data, m.wiba_net_factory, m.wiba_trainer),
                                            wiba_trainer.model_path(name))


class WibaModelLoader:
    def generate_artifacts(self, name) -> ModelFactoryArtifacts:
        import torch
        artifacts = ModelFactoryArtifacts()
        artifacts.wiba_checkpoint = torch.load(wiba_trainer.model_path(name), weights_only=False)
        return artifacts
