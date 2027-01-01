"""Report duplicate IDs and unresolved local references in a generated SVG."""

import argparse
from collections import Counter
from pathlib import Path
import re
import sys
from xml.etree import ElementTree


XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
SVG_NS = "{http://www.w3.org/2000/svg}"
IRI_ATTRS = (
    "fill", "stroke", "clip-path", "filter", "mask",
    "marker-start", "marker-mid", "marker-end",
)
LOCAL_URL = re.compile(
    r"""url\(\s*(['"]?)#([^\s'"()]+)\1\s*\)""", re.IGNORECASE
)


def check_references(root):
    """Check simple SVG attributes without guessing how to repair references."""
    if root.tag not in ("svg", SVG_NS + "svg"):
        raise ValueError("Expected an SVG root element")

    ids = Counter()
    refs = set()
    for node in root.iter():
        name = node.get("id")
        if name:
            ids[name] += 1
        # SVG 2 href overrides the deprecated xlink:href when both exist.
        href = node.get("href", node.get(XLINK_HREF, "")).strip()
        if href.startswith("#") and len(href) > 1 and "%" not in href:
            refs.add(href[1:])
        for attr in IRI_ATTRS:
            value = node.get(attr)
            if value:
                match = LOCAL_URL.fullmatch(value.strip())
                if match and "%" not in match[2]:
                    refs.add(match[2])

    duplicates = sorted(name for name, count in ids.items() if count > 1)
    return duplicates, sorted(refs.difference(ids))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    failed = False
    for path in parser.parse_args(argv).files:
        try:
            duplicates, missing = check_references(ElementTree.parse(path).getroot())
        except (OSError, ElementTree.ParseError, ValueError) as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            failed = True
            continue
        for key in duplicates:
            print(f"{path}: duplicate ID {key!r}", file=sys.stderr)
        for key in missing:
            print(f"{path}: missing local target {key!r}", file=sys.stderr)
        if duplicates or missing:
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
