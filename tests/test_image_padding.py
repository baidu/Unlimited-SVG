"""Tests for pad_to_square in infer_hf.py and infer_vllm.py.

The scripts run inference at import time, so the helpers are extracted
by AST instead of imported. Only Pillow is needed.
"""
import ast
import unittest
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
GRAY = (127, 127, 127)


def load_pad_to_square(script):
    tree = ast.parse((ROOT / script).read_text(encoding="utf-8"))
    nodes = [node for node in tree.body
             if isinstance(node, ast.FunctionDef)
             and node.name == "pad_to_square"]
    if len(nodes) != 1:
        raise AssertionError(f"{script}: expected one pad_to_square")
    namespace = {"Image": Image}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), script, "exec"),
         namespace)
    return namespace["pad_to_square"]


class PadToSquareTest(unittest.TestCase):
    def test_extreme_aspect_ratios_do_not_crash(self):
        # ImageOps.pad rounds the scaled short side to 0 at 4096:1 and
        # resize raises ValueError; the content must survive as a
        # one-pixel line in the centre of the gray canvas.
        for script in ("infer_hf.py", "infer_vllm.py"):
            pad = load_pad_to_square(script)
            for size in [(10000, 1), (4096, 1), (8192, 2),
                         (1, 10000), (1, 4096), (2, 8192)]:
                with self.subTest(script=script, size=size):
                    out = pad(Image.new("RGB", size, (255, 0, 0)))
                    self.assertEqual(out.size, (2048, 2048))
                    self.assertEqual(out.getpixel((1024, 1024)),
                                     (255, 0, 0))
                    self.assertEqual(out.getpixel((0, 0)), GRAY)

    def test_normal_sizes_match_imageops_pad(self):
        for script in ("infer_hf.py", "infer_vllm.py"):
            pad = load_pad_to_square(script)
            for size in [(100, 33), (33, 100), (1000, 999), (999, 1000),
                         (3, 2), (2, 3), (2048, 2048), (3000, 1),
                         (1, 3000)]:
                with self.subTest(script=script, size=size):
                    image = Image.new("RGB", size, (200, 30, 90))
                    expected = ImageOps.pad(
                        image.copy(), (2048, 2048),
                        method=Image.Resampling.BICUBIC, color=GRAY)
                    self.assertEqual(list(pad(image.copy()).getdata()),
                                     list(expected.getdata()))


if __name__ == "__main__":
    unittest.main()
