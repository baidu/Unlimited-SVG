import runpy
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image, UnidentifiedImageError


SCRIPT = Path(__file__).resolve().parents[1] / "infer_hf.py"


class InputValidationTests(unittest.TestCase):
    def test_bad_input_does_not_start_model_download(self):
        with TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.png"
            invalid = Path(directory) / "invalid.png"
            invalid.write_bytes(b"not an image")
            truncated = Path(directory) / "truncated.bmp"
            Image.new("RGB", (16, 16)).save(truncated)
            truncated.write_bytes(truncated.read_bytes()[:-32])
            for path, error in (
                (missing, FileNotFoundError),
                (invalid, UnidentifiedImageError),
                (truncated, OSError),
            ):
                with (
                    self.subTest(path=path.name),
                    patch.object(sys, "argv", [str(SCRIPT), str(path)]),
                    patch(
                        "huggingface_hub.snapshot_download",
                        side_effect=AssertionError("unexpected model download"),
                    ),
                    self.assertRaises(error),
                ):
                    runpy.run_path(str(SCRIPT), run_name="__main__")
