from enum import Enum
import data_factory
import pipeline_adapters

class ModelArchitecture(Enum):
    DAIML = 0
    SIMPLE_NET = 1
    ROTOR_NET = 2
    SEQUENCE_NET = 3   # resmlp / gru / res_gru / tcn, selectable via config model_type
    DAIML_FORCE_TORQUE = 4   # DAIML v1: one shared phi for disturbance force + torque
    DAIML_TORQUE = 5         # DAIML v2: separate torque phi (pairs with a force-only DAIML model)
    SEQUENCE_NET_FORCE_TORQUE = 6   # sequence net with disturbance force + torque labels
    WIBA = 7                 # WIBA v1: one shared basis for disturbance force + torque (deployed; wiba_trainer.py)
    WIBA_FORCE = 8           # WIBA force-only basis

class TrainingPipeline:
    def __init__(
        self,
        data_adapter: pipeline_adapters.Adapter,
        model_adapter: pipeline_adapters.Adapter,
        trainer_adapter: pipeline_adapters.Adapter,
        validator_adapter: pipeline_adapters.Adapter,
        model_saver
    ) -> None:
        self.data_adapter = data_adapter
        self.model_adapter = model_adapter
        self.trainer_adapter = trainer_adapter
        self.validator_adapter = validator_adapter
        self.model_saver = model_saver

    def set_up(self, training_data_menu: list, validation_data_menu: list, can_inspect_data=False) -> None:
        # regenerate=True: training recomputes pipeline-owned normalization params from this data
        self.data_adapter.set_up(training_data_menu, regenerate=True)
        training_data_artifacts = self.data_adapter.generate_artifacts(training_data_menu, can_inspect_data)
        validation_data_artifacts = self.data_adapter.generate_artifacts(validation_data_menu, can_inspect_data)
        self.model_adapter.set_up(training_data_artifacts)
        model_artifacts = self.model_adapter.generate_artifacts()
        self.validator_adapter.set_up(validation_data_artifacts, model_artifacts)
        validator_artifacts = self.validator_adapter.generate_artifacts()
        self.trainer_adapter.set_up(training_data_artifacts, model_artifacts, validator_artifacts)
        self.model_saver.set_up(model_artifacts, training_data_artifacts)

    def train(self) -> None:
        self.trainer_adapter.train()

    def show_result_only(self) -> None:
        self.trainer_adapter.generate_results()

    def save_model(self, name):
        self.model_saver.save_model(name)


class TestPipeline:
    def __init__(
        self,
        data_adapter: pipeline_adapters.Adapter,
        validator_adapter: pipeline_adapters.Adapter,
        model_loader: pipeline_adapters.DaimlModelLoader
    ) -> None:
        self.data_adapter = data_adapter
        self.validator_adapter = validator_adapter
        self.model_loader = model_loader

    def set_up(self, data_menu: list, model_name: str) -> None:
        # regenerate=False (default): reuse the pipeline-owned training normalization for the test set
        self.data_adapter.set_up(data_menu)
        data_artifacts = self.data_adapter.generate_artifacts(data_menu)
        model_artifacts = self.model_loader.generate_artifacts(model_name)
        self.validator_adapter.set_up(data_artifacts, model_artifacts)

    def test(self) -> None:
        self.validator_adapter.test_model()
        

class PipelineFactory:
    """An abstract factory selects and instruct the detailed factories to create parts"""
    PIPELINE_BUILDERS = {
        ModelArchitecture.DAIML: {
            "train": lambda: TrainingPipeline(
                pipeline_adapters.DaimlDataFactoryAdapter(),
                pipeline_adapters.DaimlModelFactoryAdapter(),
                pipeline_adapters.DaimlTrainerAdapter(),
                pipeline_adapters.DaimlValidatorAdapter(),
                pipeline_adapters.DaimlModelSaver(),
            ),
            "test": lambda: TestPipeline(
                pipeline_adapters.DaimlDataFactoryAdapter(),
                pipeline_adapters.DaimlValidatorAdapter(),
                pipeline_adapters.DaimlModelLoader(),
            ),
        },

        ModelArchitecture.DAIML_FORCE_TORQUE: {
            "train": lambda: TrainingPipeline(
                pipeline_adapters.DaimlDataFactoryAdapter(data_factory.DaimlForceTorqueDataFactory),
                pipeline_adapters.DaimlModelFactoryAdapter(),
                pipeline_adapters.DaimlTrainerAdapter(),
                pipeline_adapters.DaimlValidatorAdapter(),
                pipeline_adapters.DaimlModelSaver(),
            ),
            "test": lambda: TestPipeline(
                pipeline_adapters.DaimlDataFactoryAdapter(data_factory.DaimlForceTorqueDataFactory),
                pipeline_adapters.DaimlValidatorAdapter(),
                pipeline_adapters.DaimlModelLoader(),
            ),
        },

        ModelArchitecture.DAIML_TORQUE: {
            "train": lambda: TrainingPipeline(
                pipeline_adapters.DaimlDataFactoryAdapter(data_factory.DaimlTorqueDataFactory),
                pipeline_adapters.DaimlModelFactoryAdapter(),
                pipeline_adapters.DaimlTrainerAdapter(),
                pipeline_adapters.DaimlValidatorAdapter(),
                pipeline_adapters.DaimlModelSaver(),
            ),
            "test": lambda: TestPipeline(
                pipeline_adapters.DaimlDataFactoryAdapter(data_factory.DaimlTorqueDataFactory),
                pipeline_adapters.DaimlValidatorAdapter(),
                pipeline_adapters.DaimlModelLoader(),
            ),
        },

        ModelArchitecture.SIMPLE_NET: {
            "train": lambda: TrainingPipeline(
                pipeline_adapters.SimpleDataFactoryAdapter(),
                pipeline_adapters.SimpleModelFactoryAdapter(),
                pipeline_adapters.SimpleTrainerAdapter(),
                pipeline_adapters.SimpleValidatorAdapter(),
                pipeline_adapters.SimpleModelSaver(),
            ),
            "test": lambda: TestPipeline(
                pipeline_adapters.SimpleDataFactoryAdapter(),
                pipeline_adapters.SimpleValidatorAdapter(),
                pipeline_adapters.SimpleModelLoader(),
            ),
        },

        ModelArchitecture.ROTOR_NET: {
            "train": lambda: TrainingPipeline(
                pipeline_adapters.RotorNetDataFactoryAdapter(),
                pipeline_adapters.RotorNetModelFactoryAdapter(),
                pipeline_adapters.RotorNetTrainerAdapter(),
                pipeline_adapters.RotorNetValidatorAdapter(),
                pipeline_adapters.RotorNetModelSaver(),
            ),
            "test": lambda: TestPipeline(
                pipeline_adapters.RotorNetDataFactoryAdapter(),
                pipeline_adapters.RotorNetValidatorAdapter(),
                pipeline_adapters.RotorNetModelLoader(),
            ),
        },

        ModelArchitecture.SEQUENCE_NET: {
            "train": lambda: TrainingPipeline(
                pipeline_adapters.SequenceDataFactoryAdapter(),
                pipeline_adapters.SequenceModelFactoryAdapter(),
                pipeline_adapters.SequenceTrainerAdapter(),
                pipeline_adapters.SequenceValidatorAdapter(),
                pipeline_adapters.SequenceModelSaver(),
            ),
            "test": lambda: TestPipeline(
                pipeline_adapters.SequenceDataFactoryAdapter(),
                pipeline_adapters.SequenceValidatorAdapter(),
                pipeline_adapters.SequenceModelLoader(),
            ),
        },

        ModelArchitecture.SEQUENCE_NET_FORCE_TORQUE: {
            "train": lambda: TrainingPipeline(
                pipeline_adapters.SequenceDataFactoryAdapter(data_factory.SequenceForceTorqueDataFactory),
                pipeline_adapters.SequenceModelFactoryAdapter(),
                pipeline_adapters.SequenceTrainerAdapter(),
                pipeline_adapters.SequenceValidatorAdapter(),
                pipeline_adapters.SequenceModelSaver(),
            ),
            "test": lambda: TestPipeline(
                pipeline_adapters.SequenceDataFactoryAdapter(data_factory.SequenceForceTorqueDataFactory),
                pipeline_adapters.SequenceValidatorAdapter(),
                pipeline_adapters.SequenceModelLoader(),
            ),
        },

        ModelArchitecture.WIBA: {
            "train": lambda: TrainingPipeline(
                pipeline_adapters.WibaDataFactoryAdapter(("force", "torque")),
                pipeline_adapters.WibaModelFactoryAdapter(),
                pipeline_adapters.WibaTrainerAdapter(),
                pipeline_adapters.WibaValidatorAdapter(),
                pipeline_adapters.WibaModelSaver(),
            ),
            "test": lambda: TestPipeline(
                pipeline_adapters.WibaDataFactoryAdapter(("force", "torque")),
                pipeline_adapters.WibaValidatorAdapter(),
                pipeline_adapters.WibaModelLoader(),
            ),
        },

        ModelArchitecture.WIBA_FORCE: {
            "train": lambda: TrainingPipeline(
                pipeline_adapters.WibaDataFactoryAdapter(("force",)),
                pipeline_adapters.WibaModelFactoryAdapter(),
                pipeline_adapters.WibaTrainerAdapter(),
                pipeline_adapters.WibaValidatorAdapter(),
                pipeline_adapters.WibaModelSaver(),
            ),
            "test": lambda: TestPipeline(
                pipeline_adapters.WibaDataFactoryAdapter(("force",)),
                pipeline_adapters.WibaValidatorAdapter(),
                pipeline_adapters.WibaModelLoader(),
            ),
        },
    }

    def __init__(self, model_type: ModelArchitecture) -> None:
        self.config = self.load_config(model_type)

    def load_config(self, model_type: ModelArchitecture) -> None:
        """Simple config for now, can load from a file later"""
        config = {}
        config["model_type"] = model_type
        return config

    def make_training_pipeline(self) -> TrainingPipeline:
        """API for users to get the training pipeline, the main job is to select the right adapters"""
        return self.PIPELINE_BUILDERS[self.config["model_type"]]["train"]()

    def make_test_pipeline(self) -> TestPipeline:
        """API for users to get the testing pipeline, the main job is to select the right adapters"""
        return self.PIPELINE_BUILDERS[self.config["model_type"]]["test"]()
