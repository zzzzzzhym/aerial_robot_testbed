"""WIBA through the training-manager pipeline (pipeline_adapters/wiba_adapters.py): same checkpoint as
wiba_trainer.train_and_save, test pipeline on a saved model, and no change of torch's global default dtype."""
import glob
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in (REPO, os.path.join(REPO, "learning")):
    if p not in sys.path:
        sys.path.insert(0, p)
import training_manager  # noqa: E402
import pipeline_adapters  # noqa: E402
from learning import wiba_trainer  # noqa: E402

TRAIN = os.path.join(REPO, "data", "training", "wind_free_space_training_cfd_fl3_aligned_bemt")


class TestWibaPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        files = sorted(glob.glob(os.path.join(TRAIN, "*.csv")))[:2]
        if not files:
            raise unittest.SkipTest("FL3 training CSVs not present")
        cls.tmp = tempfile.mkdtemp()
        cls.menu = []
        for i, f in enumerate(files):
            path = os.path.join(cls.tmp, f"c{i}.csv")
            pd.read_csv(f).head(150).to_csv(path, index=False)
            cls.menu.append(path)                       # absolute paths are accepted next to data/training names
        cls.cfg = os.path.join(cls.tmp, "trainer_config.yaml")
        with open(cls.cfg, "w") as fh:
            yaml.safe_dump({"seeds": [0], "epochs": 2, "basis": "mlp", "val_mode": "random"}, fh)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def pipeline(self, labels):
        return training_manager.TrainingPipeline(
            pipeline_adapters.WibaDataFactoryAdapter(labels, config_file=self.cfg),
            pipeline_adapters.WibaModelFactoryAdapter(config_file=self.cfg),
            pipeline_adapters.WibaTrainerAdapter(config_file=self.cfg),
            pipeline_adapters.WibaValidatorAdapter(),
            pipeline_adapters.WibaModelSaver())

    def test_pipeline_checkpoint_equals_train_and_save(self):
        torch.set_default_dtype(torch.float64)            # as after importing learning.model / trainer / validator
        try:
            pipe = self.pipeline(("force", "torque"))
            pipe.set_up(self.menu, self.menu[-1:])
            pipe.train()
            pipe.save_model(os.path.join(self.tmp, "pipe"))      # absolute name: saved next to it as pipe.pth
            out = os.path.join(self.tmp, "pipe.pth")
            self.assertEqual(torch.get_default_dtype(), torch.float64)
        finally:
            torch.set_default_dtype(torch.float32)
        ref = wiba_trainer.train_and_save(train_dir=self.tmp, out_path=os.path.join(self.tmp, "ref.pth"), seeds=(0,),
                                          epochs=2, verbose=False, labels=("force", "torque"))
        a, b = torch.load(out, weights_only=False), torch.load(ref, weights_only=False)
        self.assertTrue(all(torch.equal(a["net"][k], b["net"][k]) for k in a["net"]))
        np.testing.assert_array_equal(a["a0"], b["a0"])
        self.assertEqual(a["val_metric"], b["val_metric"])
        self.assertEqual(a["labels"], ["force", "torque"])

        res = pipe.validator_adapter.test_model()           # validation menu: the last file
        self.assertEqual(res["mean"].shape, (6,))
        self.assertTrue(np.all(np.isfinite(res["mean"])))

    def test_test_pipeline_on_a_saved_model(self):
        pipe = self.pipeline(("force",))
        pipe.set_up(self.menu, self.menu)
        pipe.train()
        pipe.save_model(os.path.join(self.tmp, "force_only"))
        test = training_manager.TestPipeline(pipeline_adapters.WibaDataFactoryAdapter(("force",), config_file=self.cfg),
                                             pipeline_adapters.WibaValidatorAdapter(),
                                             pipeline_adapters.WibaModelLoader())
        test.set_up(self.menu, os.path.join(self.tmp, "force_only"))
        res = test.validator_adapter.test_model()
        self.assertEqual(set(res), {"c0.csv", "c1.csv", "mean"})
        self.assertEqual(res["mean"].shape, (3,))

    def test_factory_knows_wiba(self):
        for arch in (training_manager.ModelArchitecture.WIBA, training_manager.ModelArchitecture.WIBA_FORCE):
            pipe = training_manager.PipelineFactory(arch).make_training_pipeline()
            self.assertIsInstance(pipe.trainer_adapter, pipeline_adapters.WibaTrainerAdapter)
        self.assertEqual(training_manager.PipelineFactory(training_manager.ModelArchitecture.WIBA)
                         .make_training_pipeline().data_adapter.labels, ("force", "torque"))

    def test_importing_the_trainer_keeps_the_global_dtype(self):
        import importlib
        torch.set_default_dtype(torch.float64)
        try:
            importlib.reload(wiba_trainer)
            self.assertEqual(torch.get_default_dtype(), torch.float64)
        finally:
            torch.set_default_dtype(torch.float32)


if __name__ == "__main__":
    unittest.main()
