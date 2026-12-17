"""Regression tests for :mod:`svg_utils`.

Run with ``python -m unittest discover -s tests -v`` (no GPU, no model
download, no extra dependency required).
"""

import unittest
from pathlib import Path
from xml.etree import ElementTree

from svg_utils import (
    IncompleteSVGError,
    SVGValidationError,
    extract_svg,
    sanitize_svg,
    validate_svg,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"


FLAT = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
    '<rect width="100" height="100" fill="#fff"/>'
    '<circle cx="50" cy="50" r="20" fill="#1a73e8"/>'
    "</svg>"
)

NESTED = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048">'
    '<rect width="2048" height="2048" fill="#fff"/>'
    '<svg x="120" y="120" width="240" height="240" viewBox="0 0 24 24">'
    '<circle cx="12" cy="12" r="10" fill="#1a73e8"/>'
    "</svg>"
    '<text x="400" y="200" font-size="48">Hello</text>'
    "</svg>"
)

NESTED_THREE_LEVELS = (
    '<svg viewBox="0 0 10 10">'
    '<svg viewBox="0 0 5 5"><svg viewBox="0 0 2 2"><path d="M0 0L2 2"/></svg></svg>'
    "</svg>"
)


class ExtractSvgTest(unittest.TestCase):
    def test_flat_document_is_returned_unchanged(self):
        self.assertEqual(extract_svg(FLAT), FLAT)

    def test_nested_svg_is_not_truncated(self):
        self.assertEqual(extract_svg(NESTED), NESTED)
        # The regression this guards: the old non-greedy regex cut the outer
        # element at the inner </svg>, leaving unparseable XML behind.
        ElementTree.fromstring(extract_svg(NESTED))
        self.assertEqual(extract_svg(NESTED).count("<svg"), 2)

    def test_three_levels_of_nesting(self):
        self.assertEqual(extract_svg(NESTED_THREE_LEVELS), NESTED_THREE_LEVELS)
        ElementTree.fromstring(extract_svg(NESTED_THREE_LEVELS))

    def test_prose_and_markdown_fences_are_dropped(self):
        raw = (
            "Here is the SVG you asked for:\n```svg\n"
            + NESTED + "\n```\nHope it helps."
        )
        self.assertEqual(extract_svg(raw), NESTED)

    def test_xml_prolog_is_dropped(self):
        raw = '<?xml version="1.0" encoding="UTF-8"?>\n' + FLAT
        self.assertEqual(extract_svg(raw), FLAT)

    def test_only_the_first_document_is_returned(self):
        raw = FLAT + "\n\n" + NESTED
        self.assertEqual(extract_svg(raw), FLAT)

    def test_self_closing_root(self):
        raw = '<svg xmlns="http://www.w3.org/2000/svg"/>'
        self.assertEqual(extract_svg(raw), raw)

    def test_self_closing_children_do_not_increase_depth(self):
        cases = [
            "<svg><svg/></svg>",
            "<svg><svg /><svg><svg/></svg><circle r='2'/></svg>",
            '<svg xmlns:s="http://www.w3.org/2000/svg"><s:svg/></svg>',
        ]
        for raw in cases:
            with self.subTest(raw=raw):
                ElementTree.fromstring(raw)
                self.assertEqual(extract_svg(raw), raw)

    def test_leading_special_sections_do_not_supply_the_root(self):
        prefixes = [
            "<!-- example: <svg/> -->",
            '<![CDATA[example: <svg><text>wrong</text></svg>]]>',
            '<?example value="<svg/>"?>',
        ]
        for prefix in prefixes:
            with self.subTest(prefix=prefix):
                self.assertEqual(extract_svg(prefix + FLAT), FLAT)

    def test_unclosed_leading_special_section_does_not_supply_a_root(self):
        for prefix in ["<!--", "<![CDATA[", "<?example"]:
            with self.subTest(prefix=prefix):
                with self.assertRaisesRegex(IncompleteSVGError, "no opening"):
                    extract_svg(prefix + "<svg/>")

    def test_quoted_tag_in_leading_markup_is_not_the_root(self):
        raw = '<wrapper example="<svg/>">' + FLAT + "</wrapper>"
        self.assertEqual(extract_svg(raw), FLAT)

    def test_less_than_in_prose_does_not_hide_the_root(self):
        self.assertEqual(extract_svg("Size < 100 pixels.\n" + FLAT), FLAT)

    def test_truncated_closing_tag_is_incomplete(self):
        for raw in ["<svg></svg", "<svg><svg/></svg\n"]:
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(IncompleteSVGError, "unclosed"):
                    extract_svg(raw)

    def test_quoted_attribute_may_contain_angle_bracket(self):
        raw = '<svg viewBox="0 0 10 10"><rect data-note=\'a > b\' width="10"/></svg>'
        self.assertEqual(extract_svg(raw), raw)

    def test_comment_containing_closing_tag_is_ignored(self):
        raw = (
            '<svg viewBox="0 0 10 10"><!-- do not emit </svg> here -->'
            '<rect width="1"/></svg>'
        )
        self.assertEqual(extract_svg(raw), raw)
        ElementTree.fromstring(extract_svg(raw))

    def test_cdata_containing_closing_tag_is_ignored(self):
        raw = (
            '<svg viewBox="0 0 10 10"><style>'
            '<![CDATA[a::after{content:"</svg>"}]]></style></svg>'
        )
        self.assertEqual(extract_svg(raw), raw)

    def test_lookalike_tag_name_is_not_mistaken_for_svg(self):
        raw = "<svgfoo>ignore</svgfoo>" + FLAT
        self.assertEqual(extract_svg(raw), FLAT)

    def test_truncated_output_raises_incomplete(self):
        raw = NESTED[: NESTED.rindex("</svg>")]  # outer close tag lost
        with self.assertRaises(IncompleteSVGError) as caught:
            extract_svg(raw)
        self.assertIn("unclosed", str(caught.exception))

    def test_no_svg_raises_incomplete(self):
        with self.assertRaises(IncompleteSVGError) as caught:
            extract_svg("I cannot see an image, please upload one.")
        self.assertIn("no opening", str(caught.exception))

    def test_empty_text_raises_incomplete(self):
        with self.assertRaises(IncompleteSVGError):
            extract_svg("")

    def test_non_string_input_raises_type_error(self):
        with self.assertRaises(TypeError):
            extract_svg(b"<svg/>")

    def test_extraction_is_idempotent(self):
        once = extract_svg("prefix" + NESTED + "suffix")
        self.assertEqual(extract_svg(once), once)


class SanitizeSvgTest(unittest.TestCase):
    def test_clean_document_is_untouched(self):
        cleaned, removed = sanitize_svg(FLAT)
        self.assertEqual(cleaned, FLAT)
        self.assertEqual(removed, 0)

    def test_leaked_grounding_token_is_removed(self):
        raw = '<svg viewBox="0 0 10 10"><text><|det|>label</text></svg>'
        cleaned, removed = sanitize_svg(raw)
        self.assertEqual(removed, 1)
        self.assertNotIn("<|", cleaned)
        self.assertIn("label", cleaned)
        ElementTree.fromstring(cleaned)

    def test_end_of_sentence_token_is_removed(self):
        raw = '<svg viewBox="0 0 10 10"><text>hi</text><|end▁of▁sentence|></svg>'
        cleaned, removed = sanitize_svg(raw)
        self.assertEqual(removed, 1)
        self.assertNotIn("end▁of▁sentence", cleaned)

    def test_multiple_tokens_are_counted(self):
        raw = "<svg><|det|><|ref|><|/ref|></svg>"
        cleaned, removed = sanitize_svg(raw)
        self.assertEqual(removed, 3)
        self.assertEqual(cleaned, "<svg></svg>")

    def test_angle_brackets_inside_text_are_preserved(self):
        raw = "<svg><text>a &lt; b</text></svg>"
        self.assertEqual(sanitize_svg(raw), (raw, 0))

    def test_cdata_literal_markers_are_preserved(self):
        for token in ["<|det|>", "<|hello|>"]:
            raw = f"<svg><text><![CDATA[{token}]]></text></svg>"
            with self.subTest(token=token):
                cleaned, count = sanitize_svg(extract_svg(raw))
                self.assertEqual((cleaned, count), (raw, 0))
                self.assertEqual(ElementTree.fromstring(cleaned)[0].text, token)

    def test_comments_and_processing_instructions_are_preserved(self):
        raw = (
            '<svg><!-- <|det|> --><|det|><?example value="<|ref|>"?>'
            "<|ref|><text>label</text></svg>"
        )
        expected = (
            '<svg><!-- <|det|> --><?example value="<|ref|>"?>'
            "<text>label</text></svg>"
        )
        self.assertEqual(sanitize_svg(raw), (expected, 2))
        ElementTree.fromstring(expected)

    def test_unknown_markers_are_preserved_for_validation(self):
        raw = "<svg><text><|hello|></text></svg>"
        self.assertEqual(sanitize_svg(raw), (raw, 0))
        with self.assertRaises(SVGValidationError):
            validate_svg(raw)

    def test_escaped_markers_in_text_and_attributes_are_preserved(self):
        raw = '<svg data-note="&lt;|det|&gt;"><text>&lt;|ref|&gt;</text></svg>'
        self.assertEqual(sanitize_svg(raw), (raw, 0))
        parsed = ElementTree.fromstring(raw)
        self.assertEqual(parsed.attrib["data-note"], "<|det|>")
        self.assertEqual(parsed[0].text, "<|ref|>")

    def test_invalid_markers_inside_attributes_are_not_rewritten(self):
        raw = '<svg data-note="<|det|>"><text>label</text></svg>'
        self.assertEqual(sanitize_svg(raw), (raw, 0))
        with self.assertRaises(SVGValidationError):
            validate_svg(raw)

    def test_unclosed_protected_sections_are_not_cleaned(self):
        for section in ["<!--", "<![CDATA[", "<?example"]:
            raw = "<svg>" + section + "<|det|>"
            with self.subTest(section=section):
                self.assertEqual(sanitize_svg(raw), (raw, 0))

    def test_cleaning_is_idempotent(self):
        cleaned, count = sanitize_svg("<svg><|det|><text>label</text></svg>")
        self.assertEqual(count, 1)
        self.assertEqual(sanitize_svg(cleaned), (cleaned, 0))

    def test_non_string_input_raises_type_error(self):
        with self.assertRaises(TypeError):
            sanitize_svg(b"<svg/>")


class ValidateSvgTest(unittest.TestCase):
    def test_valid_document_passes(self):
        self.assertIsNone(validate_svg(FLAT))
        self.assertIsNone(validate_svg(NESTED))

    def test_error_reports_line_column_and_snippet(self):
        broken = (
            '<svg viewBox="0 0 10 10">\n'
            '  <rect width="10" height="10"/>\n'
            '  <text x="1" y="2">unclosed\n'
            "</svg>"
        )
        with self.assertRaises(SVGValidationError) as caught:
            validate_svg(broken)
        err = caught.exception
        self.assertIsNotNone(err.line)
        self.assertIn("line", str(err))
        self.assertIn("characters", str(err))
        self.assertIn("^", err.snippet or "")

    def test_empty_document_reports_validation_error(self):
        with self.assertRaises(SVGValidationError) as caught:
            validate_svg("")
        self.assertEqual((caught.exception.line, caught.exception.column), (1, 0))
        self.assertEqual(caught.exception.snippet, "\n^")

    def test_eof_on_empty_final_line_reports_validation_error(self):
        for raw, line in [("<svg>\n", 2), ("<svg>\n\n", 3)]:
            with self.subTest(raw=raw):
                with self.assertRaises(SVGValidationError) as caught:
                    validate_svg(raw)
                err = caught.exception
                self.assertEqual((err.line, err.column), (line, 0))
                self.assertEqual(err.snippet, "\n^")

    def test_caret_uses_zero_based_parser_column(self):
        with self.assertRaises(SVGValidationError) as caught:
            validate_svg("<svg>\n</g></svg>")
        err = caught.exception
        self.assertEqual((err.line, err.column), (2, 2))
        self.assertEqual(err.snippet, "</g></svg>\n  ^")

    def test_column_zero_has_a_caret(self):
        with self.assertRaises(SVGValidationError) as caught:
            validate_svg("<svg>\n&unknown;</svg>")
        self.assertEqual(caught.exception.column, 0)
        self.assertEqual(caught.exception.snippet, "&unknown;</svg>\n^")

    def test_xml_line_endings_are_normalized_in_snippets(self):
        for newline in ["\r", "\r\n"]:
            with self.subTest(newline=repr(newline)):
                with self.assertRaises(SVGValidationError) as caught:
                    validate_svg(f"<svg>{newline}<g>{newline}</svg>")
                err = caught.exception
                self.assertEqual((err.line, err.column), (3, 2))
                self.assertEqual(err.snippet, "</svg>\n  ^")

    def test_unicode_line_separator_does_not_change_xml_line_numbers(self):
        with self.assertRaises(SVGValidationError) as caught:
            validate_svg("<svg>\u2028</g></svg>")
        err = caught.exception
        self.assertEqual(err.line, 1)
        self.assertEqual(err.snippet, "<svg>\u2028</g></svg>\n        ^")

    def test_tabs_are_expanded_in_both_excerpt_and_caret(self):
        with self.assertRaises(SVGValidationError) as caught:
            validate_svg("<svg>\n\t</g></svg>")
        err = caught.exception
        self.assertEqual(err.column, 3)
        self.assertEqual(err.snippet, "        </g></svg>\n          ^")

    def test_long_line_excerpt_keeps_the_error_under_the_caret(self):
        with self.assertRaises(SVGValidationError) as caught:
            validate_svg("<svg>" + "x" * 200 + "</g></svg>")
        excerpt, caret = caught.exception.snippet.split("\n")
        self.assertLessEqual(len(excerpt), 120)
        self.assertEqual(caret.index("^"), 60)
        self.assertEqual(excerpt[caret.index("^")], "g")

    def test_real_output_with_leaked_tokens_is_invalid(self):
        """run4: 1536x1536 icon sheet that leaked <|det|> into the markup."""
        raw = (FIXTURES / "run4_invalid_1536.txt").read_text(encoding="utf-8")
        svg = extract_svg(raw)
        self.assertEqual(len(svg), 27943)
        with self.assertRaises(SVGValidationError) as caught:
            validate_svg(svg)
        # The defect the model actually produced, at the position xml.etree
        # points to; the old code surfaced this as a bare ParseError traceback.
        self.assertEqual((caught.exception.line, caught.exception.column), (300, 187))

    def test_sanitizing_real_output_removes_leaked_tokens(self):
        raw = (FIXTURES / "run4_invalid_1536.txt").read_text(encoding="utf-8")
        cleaned, removed = sanitize_svg(extract_svg(raw))
        self.assertEqual(removed, 44)
        self.assertNotIn("<|", cleaned)
        self.assertEqual(len(cleaned), 27635)

    def test_sanitizing_does_not_hide_remaining_defects(self):
        raw = (FIXTURES / "run4_invalid_1536.txt").read_text(encoding="utf-8")
        cleaned, _ = sanitize_svg(extract_svg(raw))
        with self.assertRaises(SVGValidationError) as caught:
            validate_svg(cleaned)
        err = caught.exception
        self.assertEqual((err.line, err.column), (349, 6))
        self.assertEqual(err.snippet, "    </g>\n      ^")


class RealOutputTest(unittest.TestCase):
    def test_truncated_real_output_is_reported_as_unclosed(self):
        """run1: 1024x1024 icon sheet cut off at the token limit."""
        raw = (FIXTURES / "run1_truncated_head.txt").read_text(encoding="utf-8")
        with self.assertRaises(IncompleteSVGError) as caught:
            extract_svg(raw)
        self.assertIn("unclosed", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
