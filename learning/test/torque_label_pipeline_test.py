"""Torque-label training pipelines: DAIML v1 (shared phi, force + torque labels), DAIML v2 (separate
torque phi) and the sequence net with force + torque labels read their own schema (config folder) and
plug into the standard pipeline. From repo root:
    python -m unittest learning.test.torque_label_pipeline_test
"""
import unittest

import learning  # noqa: F401  (puts learning/ on sys.path for the pipeline's flat imports)
import data_factory
import training_manager
import pipeline_adapters


class TestDaimlTorqueSchemas(unittest.TestCase):
    def test_force_schema_unchanged(self):
        factory = data_factory.DaimlDataFactory()
        self.assertEqual(factory.label_headers, ["f_disturb_sensed_raw_0", "f_disturb_sensed_raw_1", "f_disturb_sensed_raw_2"])
        self.assertTrue(factory.normalization_params_file_path.endswith("pure_diaml_net/normalization_params.yaml"))

    def test_shared_schema_has_force_and_torque_labels(self):
        factory = data_factory.DaimlForceTorqueDataFactory()
        self.assertEqual(factory.label_headers[:3], data_factory.DaimlDataFactory().label_headers)
        self.assertEqual(factory.label_headers[3:], ["torque_disturb_sensed_raw_0", "torque_disturb_sensed_raw_1",
                                                     "torque_disturb_sensed_raw_2"])
        self.assertEqual(factory.input_headers, data_factory.DaimlDataFactory().input_headers)
        self.assertIn("pure_diaml_net_force_torque", factory.normalization_params_file_path)

    def test_torque_schema_adds_omega_dot_input(self):
        factory = data_factory.DaimlTorqueDataFactory()
        self.assertEqual(factory.label_headers, ["torque_disturb_sensed_raw_0", "torque_disturb_sensed_raw_1",
                                                 "torque_disturb_sensed_raw_2"])
        for name in ["omega_dot_body_0", "sensed_omega_0", "torque_ctrl_input_0"]:
            self.assertIn(name, factory.input_headers)
        self.assertEqual(len(factory.input_headers), len(data_factory.DaimlDataFactory().input_headers) + 3)

    def test_pipelines_use_the_matching_factory(self):
        for arch, factory_class in [(training_manager.ModelArchitecture.DAIML, data_factory.DaimlDataFactory),
                                    (training_manager.ModelArchitecture.DAIML_FORCE_TORQUE, data_factory.DaimlForceTorqueDataFactory),
                                    (training_manager.ModelArchitecture.DAIML_TORQUE, data_factory.DaimlTorqueDataFactory)]:
            pipeline_factory = training_manager.PipelineFactory(arch)
            for pipeline in [pipeline_factory.make_training_pipeline(), pipeline_factory.make_test_pipeline()]:
                self.assertIsInstance(pipeline.data_adapter, pipeline_adapters.DaimlDataFactoryAdapter)
                self.assertIs(pipeline.data_adapter.factory_class, factory_class)



class TestSequenceTorqueSchema(unittest.TestCase):
    def test_force_torque_schema(self):
        factory = data_factory.SequenceForceTorqueDataFactory()
        force_only = data_factory.SequenceDataFactory()
        self.assertEqual(factory.input_headers, force_only.input_headers)
        self.assertEqual(factory.label_headers, force_only.label_headers + [
            "torque_disturb_sensed_raw_0", "torque_disturb_sensed_raw_1", "torque_disturb_sensed_raw_2"])
        self.assertEqual(factory.window, force_only.window)
        self.assertIn("sequence_net_force_torque", factory.normalization_params_file_path)

    def test_pipelines_use_the_matching_factory(self):
        for arch, factory_class in [(training_manager.ModelArchitecture.SEQUENCE_NET, data_factory.SequenceDataFactory),
                                    (training_manager.ModelArchitecture.SEQUENCE_NET_FORCE_TORQUE,
                                     data_factory.SequenceForceTorqueDataFactory)]:
            pipeline_factory = training_manager.PipelineFactory(arch)
            for pipeline in [pipeline_factory.make_training_pipeline(), pipeline_factory.make_test_pipeline()]:
                self.assertIs(pipeline.data_adapter.factory_class, factory_class)


if __name__ == "__main__":
    unittest.main()
