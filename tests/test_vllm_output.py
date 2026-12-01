import runpy
import sys
import unittest
from contextlib import chdir, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from filelock import Timeout
from PIL import Image


SCRIPT = Path(__file__).resolve().parents[1] / "infer_vllm.py"


def chunk(text):
    choice = SimpleNamespace(delta=SimpleNamespace(content=text))
    return SimpleNamespace(choices=[choice])


class VllmOutputTest(unittest.TestCase):
    def test_overlapping_client_cannot_overwrite_active_stream(self):
        def first_stream():
            yield chunk("<svg><text>first")
            with patch("openai.OpenAI") as other, self.assertRaises(Timeout):
                runpy.run_path(str(SCRIPT), run_name="__main__")
            other.return_value.chat.completions.create.assert_not_called()
            yield chunk("</text></svg>")

        with TemporaryDirectory() as directory, chdir(directory):
            Image.new("RGB", (2, 2)).save("input.png")
            raw = Path("output-vllm.txt")
            svg = Path("output-vllm.svg")
            with (
                patch.object(sys, "argv", [str(SCRIPT), "input.png"]),
                patch("openai.OpenAI") as client,
            ):
                create = client.return_value.chat.completions.create
                create.return_value = nullcontext(first_stream())
                runpy.run_path(str(SCRIPT), run_name="__main__")
                self.assertEqual(raw.read_text(), "<svg><text>first</text></svg>")
                self.assertEqual(svg.read_text(), raw.read_text())

                create.return_value = nullcontext([chunk("<svg><circle/></svg>")])
                runpy.run_path(str(SCRIPT), run_name="__main__")
                self.assertEqual(raw.read_text(), "<svg><circle/></svg>")
                self.assertEqual(svg.read_text(), raw.read_text())
