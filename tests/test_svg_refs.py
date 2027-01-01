from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from check_svg_refs import check_references, main


def check(body):
    root = ElementTree.fromstring(
        '<svg xmlns="http://www.w3.org/2000/svg" '
        'xmlns:xlink="http://www.w3.org/1999/xlink">' + body + '</svg>'
    )
    return check_references(root)


class ReferenceTests(unittest.TestCase):
    def test_gradient_and_group_share_an_id(self):
        body = ('<defs><linearGradient id="sky"/></defs>'
                '<g id="sky"><path fill="url(#sky)"/></g>')
        self.assertEqual(check(body), (["sky"], []))

    def test_forward_reference_and_nested_svg(self):
        body = '<use href="#x"/><svg><path id="x"/></svg>'
        self.assertEqual(check(body), ([], []))

    def test_both_href_forms_and_precedence(self):
        body = ('<use xlink:href="#a"/><use href="#b"/>'
                '<use href="#b" xlink:href="#ignored"/>')
        self.assertEqual(check(body), ([], ["a", "b"]))

    def test_paint_and_clip(self):
        body = """<path fill="url( '#c' )" clip-path="url(#d)" stroke="#fff"/>"""
        self.assertEqual(check(body), ([], ["c", "d"]))

    def test_external_and_non_reference_values(self):
        body = ('<use href="file.svg#mark"/><a href="https://example.org"/>'
                '<path data-note="url(#not-a-ref)" fill="#abcdef"/>')
        self.assertEqual(check(body), ([], []))

    def test_cli_reports_all_files_and_never_rewrites(self):
        with TemporaryDirectory() as temp:
            valid, bad, cut = (Path(temp) / name for name in ("a", "b", "c"))
            valid.write_bytes(b"<svg/>")
            bad.write_bytes(b'<svg><use href="#lost"/></svg>')
            cut.write_bytes(b"<svg>")
            original = bad.read_bytes()
            self.assertEqual(main([str(valid)]), 0)
            errors = StringIO()
            with redirect_stderr(errors):
                self.assertEqual(main([str(cut), str(bad), str(valid)]), 1)
            self.assertIn("lost", errors.getvalue())
            self.assertIn(str(cut), errors.getvalue())
            self.assertEqual(bad.read_bytes(), original)
