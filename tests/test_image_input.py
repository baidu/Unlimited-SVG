import io
import unittest

from PIL import Image

from image_input import normalize_grayscale_depth


class GrayscaleInputTests(unittest.TestCase):
    def decode_grayscale(self, values, mode="I;16", image_format="PNG", **options):
        source = Image.new(mode, (len(values), 1))
        source.putdata(values)
        with io.BytesIO() as stream:
            source.save(stream, image_format, **options)
            stream.seek(0)
            with Image.open(stream) as image:
                return normalize_grayscale_depth(image)

    def test_full_grayscale_range(self):
        for mode, image_format in [("I;16", "PNG"), ("I;16B", "TIFF")]:
            with self.subTest(mode=mode, image_format=image_format):
                image = self.decode_grayscale(
                    [0, 255, 16384, 32768, 65535], mode, image_format
                )
                self.assertEqual(image.mode, "L")
                self.assertEqual(
                    image.get_flattened_data(),
                    (0, 1, 64, 128, 255),
                )

    def test_png_transparency_uses_original_sample(self):
        for key in [0, 32768]:
            with self.subTest(key=key):
                image = self.decode_grayscale([key, key + 1], transparency=key)
                gray = 0 if key == 0 else 128
                self.assertEqual(
                    image.get_flattened_data(),
                    (255, gray),
                )
                self.assertNotIn("transparency", image.info)

    def test_preserve_rgba_for_compositing(self):
        image = Image.new("RGBA", (1, 1), (255, 0, 0, 128))
        self.assertIs(normalize_grayscale_depth(image), image)


if __name__ == "__main__":
    unittest.main()
