import re
from xml.etree import ElementTree


def extract_svg(raw, source="model output"):
    """Return the original text of the first SVG root in the response."""
    opening = re.search(r"<svg(?=[\s/>])", raw)
    if opening is None:
        raise ValueError(f"No SVG in {source}")

    start = opening.start()
    cursor = start
    parser = ElementTree.XMLPullParser(events=("start", "end"))
    depth = 0
    try:
        # Stop feeding XML as soon as the root closes, before any suffix.
        for closing in re.compile(r"</svg\s*>|/>").finditer(raw, start):
            end = closing.end()
            parser.feed(raw[cursor:end])
            cursor = end
            # Newer Expat versions can defer events across feed() calls.
            if hasattr(parser, "flush"):
                parser.flush()
            for event, _ in parser.read_events():
                if event == "start":
                    depth += 1
                else:
                    depth -= 1
                    if depth == 0:
                        return raw[start:end]
    except ElementTree.ParseError as error:
        raise ValueError(f"Invalid SVG in {source}: {error}") from error
    raise ValueError(f"Incomplete SVG in {source}")
