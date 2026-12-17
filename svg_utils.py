"""Extract SVG from model output and report XML errors with source context.

Extraction preserves nested elements. Cleaning removes a small set of known
control markers outside markup; XML validation still rejects structural errors.
"""

from __future__ import annotations

import re
from xml.etree import ElementTree
from xml.parsers.expat import ErrorString

__all__ = [
    "IncompleteSVGError",
    "SVGValidationError",
    "extract_svg",
    "sanitize_svg",
    "validate_svg",
]


class IncompleteSVGError(ValueError):
    """No balanced ``<svg>...</svg>`` element could be located in the text."""


_TAG_NAME_STOP = frozenset(" \t\r\n/>")
_CDATA_OPEN = "<![CDATA["
_CDATA_CLOSE = "]]>"


def _local_name(name: str) -> str:
    """Return the lower-cased local part of a possibly namespaced tag name."""
    return name.rsplit(":", 1)[-1].lower()


def _read_name(text: str, pos: int) -> tuple[str, int]:
    """Read a tag name starting at ``pos``; return it with the index after it."""
    end = pos
    length = len(text)
    while end < length and text[end] not in _TAG_NAME_STOP:
        end += 1
    return text[pos:end], end


def _skip_tag(text: str, pos: int) -> tuple[int, bool]:
    """Return the index just past the ``>`` of the tag starting at ``pos``.

    The second element of the result is ``True`` when the tag is not closed
    before the end of the text, which is how truncation usually shows up.
    """
    index = pos + 1
    length = len(text)
    quote = ""
    while index < length:
        char = text[index]
        if quote:
            if char == quote:
                quote = ""
        elif char in "\"'":
            quote = char
        elif char == ">":
            return index + 1, False
        index += 1
    return length, True


def _skip_special(text: str, pos: int) -> int | None:
    """Skip comments, CDATA and processing instructions found at ``pos``.

    Returns the index to continue scanning from, or ``None`` when the text at
    ``pos`` does not start one of those constructs.
    """
    if text.startswith("<!--", pos):
        end = text.find("-->", pos + 4)
        return len(text) if end < 0 else end + 3
    if text.startswith(_CDATA_OPEN, pos):
        end = text.find(_CDATA_CLOSE, pos + len(_CDATA_OPEN))
        return len(text) if end < 0 else end + len(_CDATA_CLOSE)
    if text.startswith("<?", pos):
        end = text.find("?>", pos + 2)
        return len(text) if end < 0 else end + 2
    if text.startswith("<!", pos):
        end, _ = _skip_tag(text, pos)
        return end
    return None


def _find_opening_tag(text: str) -> int | None:
    """Return the offset of the first ``<svg>`` opening tag, if any."""
    pos = text.find("<")
    while pos >= 0:
        skipped = _skip_special(text, pos)
        if skipped is not None:
            pos = text.find("<", skipped)
            continue
        if text.startswith("</", pos):
            after_tag, _ = _skip_tag(text, pos)
            pos = text.find("<", after_tag)
            continue
        name, after = _read_name(text, pos + 1)
        if _local_name(name) == "svg" and after > pos + 1:
            return pos
        # Skip quoted values in other tags, but allow a bare '<' in prose.
        if name and (name[0].isalpha() or name[0] == "_"):
            after_tag, _ = _skip_tag(text, pos)
            pos = text.find("<", after_tag)
        else:
            pos = text.find("<", pos + 1)
    return None


def extract_svg(text: str) -> str:
    """Return the first balanced ``<svg>...</svg>`` element found in ``text``.

    Nested ``<svg>`` elements are kept verbatim, so the returned string is the
    outermost document exactly as the model wrote it.  Leading prose, Markdown
    code fences and trailing text are dropped.

    Raises:
        IncompleteSVGError: when no opening tag exists, or when the outermost
            element is never closed (typically a truncated generation).
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")

    start = _find_opening_tag(text)
    if start is None:
        raise IncompleteSVGError("no opening <svg> tag found")

    length = len(text)
    depth = 0
    index = start
    while index < length:
        lt = text.find("<", index)
        if lt < 0:
            break

        skipped = _skip_special(text, lt)
        if skipped is not None:
            index = skipped
            continue

        after_tag, truncated = _skip_tag(text, lt)
        if text.startswith("</", lt):
            if truncated:
                break
            name, _ = _read_name(text, lt + 2)
            if _local_name(name) == "svg":
                depth -= 1
                if depth <= 0:
                    return text[start:after_tag]
            index = after_tag
            continue

        name, _ = _read_name(text, lt + 1)
        if _local_name(name) == "svg":
            self_closing = text.startswith("/>", max(after_tag - 2, 0))
            if self_closing:
                if depth == 0:
                    return text[start:after_tag]
            else:
                depth += 1
        if truncated:
            break
        index = after_tag

    raise IncompleteSVGError(
        f"unclosed <svg> element: output ends after {length - start} characters "
        f"with {max(depth, 0)} SVG element(s) still open (generation truncated?)"
    )


class SVGValidationError(ValueError):
    """The extracted document exists but is not well-formed XML.

    Attributes:
        line: 1-based line number reported by the parser, when known.
        column: 0-based column reported by the parser, when known.
        snippet: the offending line with a caret under the failing column.
    """

    def __init__(self, message: str, *, line: int | None = None,
                 column: int | None = None, snippet: str = "") -> None:
        super().__init__(message)
        self.line = line
        self.column = column
        self.snippet = snippet


# Only these known control markers are removed. Unknown markers are preserved
# for validation rather than treating arbitrary <|...|> text as disposable.
_LEAKED_TOKEN = re.compile(r"<\|(?:det|ref|/ref|end▁of▁sentence)\|>")


def sanitize_svg(svg: str) -> tuple[str, int]:
    """Remove known control markers from XML character-data positions.

    Returns the cleaned text and the number of tokens that were removed.
    Comments, CDATA, processing instructions, declarations and tags (including
    attribute values) are copied unchanged. Unknown markers are also retained.
    This is output cleanup, not a security sanitizer or an XML repair tool.
    """
    if not isinstance(svg, str):
        raise TypeError(f"svg must be str, not {type(svg).__name__}")
    parts = []
    removed = 0
    index = 0
    while index < len(svg):
        lt = svg.find("<", index)
        if lt < 0:
            parts.append(svg[index:])
            break
        parts.append(svg[index:lt])
        skipped = _skip_special(svg, lt)
        if skipped is not None:
            parts.append(svg[lt:skipped])
            index = skipped
            continue
        token = _LEAKED_TOKEN.match(svg, lt)
        if token is not None:
            removed += 1
            index = token.end()
            continue
        after_tag, _ = _skip_tag(svg, lt)
        parts.append(svg[lt:after_tag])
        index = after_tag
    return "".join(parts), removed


def _snippet(svg: str, line: int | None, column: int | None) -> str:
    """Return the offending line with a caret pointing at ``column``."""
    # XML normalizes CRLF and CR, but not Unicode line separators. split('\n')
    # also retains the empty final line used by EOF errors.
    lines = svg.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if line is None or line < 1 or line > len(lines):
        return ""
    text = lines[line - 1]
    if column is None or column < 0:
        return text[:120].expandtabs()
    start = max(column - 60, 0)
    excerpt = text[start:start + 120]
    caret = " " * len(excerpt[:column - start].expandtabs()) + "^"
    return f"{excerpt.expandtabs()}\n{caret}"


def validate_svg(svg: str) -> None:
    """Raise :class:`SVGValidationError` unless ``svg`` parses as XML.

    Keeps the parser's 1-based line and 0-based column and adds an excerpt,
    a caret and the document length. This checks XML syntax, not SVG semantics.
    """
    try:
        ElementTree.fromstring(svg)
    except ElementTree.ParseError as exc:
        line, column = getattr(exc, "position", (None, None))
        where = f"line {line}, column {column}" if line else "unknown position"
        detail = ErrorString(exc.code) or str(exc)
        snippet = _snippet(svg, line, column)
        message = f"invalid SVG at {where}: {detail} ({len(svg)} characters)"
        if snippet:
            message = f"{message}\n{snippet}"
        raise SVGValidationError(
            message, line=line, column=column, snippet=snippet
        ) from exc
