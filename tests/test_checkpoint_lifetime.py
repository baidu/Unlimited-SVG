import gc
import runpy
import sys
import tempfile
import unittest
import weakref
from contextlib import chdir
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from PIL import Image
from safetensors.torch import save_file


SCRIPT = Path(__file__).resolve().parents[1] / "infer_hf.py"


class CheckpointLifetimeTest(unittest.TestCase):
    def test_releases_metadata_free_weights_before_inference(self):
        model = Mock()
        model.eval.return_value = model
        model.cuda.return_value = model
        cpu_weight = None

        def load_model(*args, state_dict, **kwargs):
            nonlocal cpu_weight
            cpu_weight = weakref.ref(state_dict["weight"])
            return model

        def infer(*args, **kwargs):
            gc.collect()
            self.assertIsNone(cpu_weight())
            return "<svg></svg>"

        model.infer.side_effect = infer
        with tempfile.TemporaryDirectory() as directory, chdir(directory):
            save_file({"weight": torch.ones(1)}, "model.safetensors")
            Image.new("RGB", (1, 1)).save("input.png")
            with (
                patch.object(sys, "argv", [str(SCRIPT), "input.png"]),
                patch("huggingface_hub.snapshot_download", return_value=directory),
                patch("transformers.AutoTokenizer.from_pretrained"),
                patch("transformers.AutoModel.from_pretrained", new=load_model),
            ):
                runpy.run_path(str(SCRIPT), run_name="__main__")
            model.infer.assert_called_once()
