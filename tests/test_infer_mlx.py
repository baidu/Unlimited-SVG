import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import mlx.core as mx
    import numpy as np
    from huggingface_hub.errors import LocalEntryNotFoundError
    from mlx_vlm.models.deepseekocr import sam
    from PIL import Image

    import infer_mlx
except ImportError:  # MLX runs on Apple Silicon only.
    infer_mlx = None

needs_mlx = unittest.skipIf(infer_mlx is None, "MLX is not installed")

GRAY = (127, 127, 127)


def _pixel(image, x, y):
    return image.getpixel((x, y))


@needs_mlx
class PrepareImageTest(unittest.TestCase):
    def _prepare(self, image, **save_args):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.png"
            image.save(path, **save_args)
            return infer_mlx.prepare_image(path)

    def test_pads_to_a_gray_square_canvas(self):
        out = self._prepare(Image.new("RGB", (200, 100), (255, 0, 0)))
        self.assertEqual(out.size, (2048, 2048))
        self.assertEqual(out.mode, "RGB")
        # A 2:1 image fills rows 512..1535; the bands above and below are gray.
        self.assertEqual(_pixel(out, 1024, 100), GRAY)
        self.assertEqual(_pixel(out, 1024, 1947), GRAY)
        self.assertEqual(_pixel(out, 1024, 1024), (255, 0, 0))

    def test_transparent_pixels_become_white(self):
        out = self._prepare(Image.new("RGBA", (100, 100), (0, 0, 0, 0)))
        self.assertEqual(_pixel(out, 1024, 1024), (255, 255, 255))

    def test_exif_orientation_is_applied(self):
        exif = Image.Exif()
        exif[0x0112] = 6  # Rotate 90 degrees: the wide image becomes tall.
        out = self._prepare(
            Image.new("RGB", (200, 100), (0, 0, 255)), exif=exif
        )
        # Tall content fills columns 512..1535; the side bands are gray.
        self.assertEqual(_pixel(out, 100, 1024), GRAY)
        self.assertEqual(_pixel(out, 1024, 100), (0, 0, 255))


@needs_mlx
class ResolveModelTest(unittest.TestCase):
    def test_local_directory_is_used_as_given(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(infer_mlx, "snapshot_download") as hub:
                self.assertEqual(infer_mlx.resolve_model(directory), directory)
            hub.assert_not_called()

    def test_cached_repo_is_read_without_the_network(self):
        with mock.patch.object(
            infer_mlx, "snapshot_download", return_value="/cache/model"
        ) as hub:
            self.assertEqual(
                infer_mlx.resolve_model("org/model"), "/cache/model"
            )
        hub.assert_called_once_with("org/model", local_files_only=True)

    def test_uncached_repo_is_downloaded(self):
        with (
            mock.patch.object(
                infer_mlx,
                "snapshot_download",
                side_effect=[LocalEntryNotFoundError("missing"), "/new/model"],
            ) as hub,
            redirect_stderr(io.StringIO()) as stderr,
        ):
            result = infer_mlx.resolve_model("org/model")
        self.assertEqual(result, "/new/model")
        self.assertIn("downloading", stderr.getvalue())
        self.assertEqual(
            hub.call_args_list,
            [
                mock.call("org/model", local_files_only=True),
                mock.call("org/model"),
            ],
        )


@needs_mlx
class SamGlobalAttentionTest(unittest.TestCase):
    def _attention(self, grid, dim=32, heads=2):
        mx.random.seed(0)
        layer = sam.Attention(
            dim, num_heads=heads, use_rel_pos=True, input_size=(grid, grid)
        )
        head_dim = dim // heads
        layer.rel_pos_h = mx.random.normal((2 * grid - 1, head_dim)) * 0.1
        layer.rel_pos_w = mx.random.normal((2 * grid - 1, head_dim)) * 0.1
        x = mx.random.normal((1, grid, grid, dim))
        return layer, x

    def test_patch_is_installed(self):
        self.assertIs(sam.Attention.__call__, infer_mlx.sam_global_attention)

    def test_chunked_attention_matches_the_stock_layer(self):
        # 72 x 72 = 5,184 tokens, above the 4,096 threshold for chunking.
        layer, x = self._attention(grid=72)
        expected = infer_mlx._stock_attention(layer, x)
        actual = layer(x)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(mx.allclose(actual, expected, atol=1e-4).item())

    def test_small_inputs_use_the_stock_layer(self):
        layer, x = self._attention(grid=16)
        expected = infer_mlx._stock_attention(layer, x)
        self.assertTrue(mx.array_equal(layer(x), expected).item())


@needs_mlx
class GenerateTest(unittest.TestCase):
    VOCAB = 16

    def _logits(self, token):
        return mx.array(np.eye(self.VOCAB, dtype=np.float32)[token][None])

    def _model(self, tokens):
        steps = iter(tokens)

        def language_model(token, cache):
            return SimpleNamespace(logits=self._logits(next(steps))[:, None])

        return SimpleNamespace(language_model=language_model)

    def _generate(self, model, **kwargs):
        prefill = mock.patch.object(
            infer_mlx, "prefill", return_value=(self._logits(7), [])
        )
        with prefill:
            return list(infer_mlx.generate(model, None, None, **kwargs))

    def test_greedy_decoding_stops_at_eos(self):
        model = self._model([8, infer_mlx.EOS, 9])
        self.assertEqual(self._generate(model), [7, 8])

    def test_max_tokens_caps_the_output(self):
        model = self._model([5] * 10)
        self.assertEqual(self._generate(model, max_tokens=3), [7, 5, 5])

    def test_buffer_cache_is_cleared_while_decoding(self):
        model = self._model([5] * 700)
        with mock.patch.object(infer_mlx.mx, "clear_cache") as clear:
            tokens = self._generate(model, max_tokens=600)
        self.assertEqual(len(tokens), 600)
        self.assertEqual(clear.call_count, 600 // infer_mlx.CLEAR_EVERY)


if __name__ == "__main__":
    unittest.main()
