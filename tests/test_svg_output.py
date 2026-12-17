import unittest

from svg_output import extract_svg


class ExtractSvgTests(unittest.TestCase):
    def test_preserves_nested_svg_in_markdown(self):
        svg = (
            "<svg xmlns='http://www.w3.org/2000/svg'>\n"
            "  <svg viewBox='0 0 10 10'><text>雪 &amp; 水</text></svg>\n"
            "  <circle r='3'/>\n"
            "</svg>"
        )
        raw = f"Result:\n```xml\n{svg}\n```\nAnother example: <svg/>"
        self.assertEqual(extract_svg(raw), svg)

    def test_preserves_closing_tags_in_cdata_and_comments(self):
        svg = "<svg><!-- </svg> --><desc><![CDATA[</svg>]]></desc></svg>"
        self.assertEqual(extract_svg(svg), svg)

    def test_self_closing_root_with_quoted_greater_than(self):
        svg = '<svg aria-label="x > y" />'
        self.assertEqual(extract_svg(f"{svg} trailing text"), svg)

    def test_root_with_closing_marker_inside_long_attribute(self):
        svg = '<svg aria-label="' + "x" * 5000 + '/>y"/>'
        self.assertEqual(extract_svg(svg + " trailing text"), svg)

    def test_rejects_missing_truncated_and_malformed_output(self):
        for raw in ("no image", "<svg><svg></svg>", "<svg><path></svg>"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                extract_svg(raw)
