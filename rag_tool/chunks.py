"""Structure-first parsing and token-bounded splitting for local support documents."""
import ast
from collections import Counter
from collections.abc import Iterable, Iterator
from html.parser import HTMLParser
import re
from typing import Annotated, Callable

from pydantic import BaseModel, ConfigDict, Field


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    heading: Annotated[str, Field(min_length=1)]
    body: Annotated[str, Field(min_length=1)]
    parents: tuple[str, ...] = ()

    @property
    def display_path(self) -> tuple[str, ...]:
        return (*(title or UNTITLED for title in self.parents), self.heading)


UNTITLED = "未命名"
NodePath = tuple[tuple[str, int], ...]


class ParsedSection(Section):
    node_path: NodePath


def _child_path(parent: NodePath, title: str, counts: Counter[tuple[NodePath, str]]) -> NodePath:
    key = parent, title
    counts[key] += 1
    return (*parent, (title, counts[key]))


def section_paths(sections: Iterable[Section]) -> Iterator[tuple[NodePath, Section]]:
    counts = Counter()
    for section in sections:
        if isinstance(section, ParsedSection):
            yield section.node_path, section
        else:
            # Inline records name ancestor groups but do not encode separate occurrences of those groups.
            parent = tuple((title, 1) for title in section.parents)
            yield _child_path(parent, section.heading, counts), section


class HTMLSections(HTMLParser):
    def __init__(self):
        super().__init__()
        self.blocks: list[tuple[int, str]] = []
        self.parts: list[str] = []
        self.level = self.skip = 0

    def flush(self):
        text = "".join(self.parts)
        if self.level:
            self.blocks.append((self.level, " ".join(text.split())))
        elif text:
            self.blocks.append((0, text))
        self.parts.clear()

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1
        elif not self.skip and re.fullmatch(r"h[1-6]", tag):
            self.flush()
            self.level = int(tag[1])
        elif not self.skip and tag in ("p", "li", "pre", "div", "br"):
            self.parts.append("\n\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self.skip:
            self.skip -= 1
        elif not self.skip and tag == f"h{self.level}" and self.level:
            self.flush()
            self.level = 0
        elif not self.skip and tag in ("p", "li", "pre", "div"):
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def _heading_sections(blocks: Iterable[tuple[int, str]]) -> tuple[ParsedSection, ...]:
    stack: list[tuple[int, NodePath]] = []
    counts = Counter()
    body, result = [], []

    def flush():
        value = "\n".join(body).strip()
        if value:
            path = stack[-1][1] if stack else ()
            titles = tuple(title for title, _ in path)
            result.append(ParsedSection(heading=(titles[-1] or UNTITLED) if titles else "正文", body=value,
                                        parents=titles[:-1], node_path=path))
        body.clear()

    for level, text in blocks:
        if level == 0:
            body.append(text)
            continue
        flush()
        while stack and stack[-1][0] >= level:
            stack.pop()
        parent = stack[-1][1] if stack else ()
        # Allocate a node even when the heading has no body: its children still belong to it.
        stack.append((level, _child_path(parent, text, counts)))
    flush()
    return tuple(result)


_ATX = re.compile(r" {0,3}(#{1,6})(?:[ \t]+(.*))?")
_SETEXT = re.compile(r" {0,3}(=+|-+) *")
_RULE = re.compile(r" {0,3}(?:(?:\* *){3,}|(?:- *){3,}|(?:_ *){3,})")
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
_QUOTE = re.compile(r" {0,3}> ?")
_LIST = re.compile(r" {0,3}([-+*]|[0-9]{1,9}[.)])( +|$)")
_HTML_UNTIL_BLANK = re.compile(r"^ *$")
_HTML_DELIMITERS = (
    (re.compile(r"<(?:script|pre|style|textarea)(?=[ >]|$)", re.I),
     re.compile(r"</(?:script|pre|style|textarea)>", re.I)),
    (re.compile(r"<!--"), re.compile(r"-->")),
    (re.compile(r"<\?"), re.compile(r"\?>")),
    (re.compile(r"<![A-Za-z]"), re.compile(r">")),
    (re.compile(r"<!\[CDATA\["), re.compile(r"\]\]>")),
)
_HTML_BLOCK_TAG = re.compile(
    r"</?(?:address|article|aside|base|basefont|blockquote|body|caption|center|col|colgroup|dd|details|"
    r"dialog|dir|div|dl|dt|fieldset|figcaption|figure|footer|form|frame|frameset|h[1-6]|head|header|hr|"
    r"html|iframe|legend|li|link|main|menu|menuitem|nav|noframes|ol|optgroup|option|p|param|search|"
    r"section|summary|table|tbody|td|tfoot|th|thead|title|tr|track|ul)(?= |/?>|$)", re.I
)
_HTML_TAG = re.compile(
    r"(?:</[a-zA-Z][a-zA-Z0-9-]* *>|<[a-zA-Z][a-zA-Z0-9-]*"
    r"(?: +[a-zA-Z_:][a-zA-Z0-9_.:-]*(?: *= *(?:[^ \"'=<>`]+|'[^']*'|\"[^\"]*\"))?)* */?>) *"
)
_REFERENCE = re.compile(r" {0,3}\[(?:\\.|[^\[\]\\])+\]: *(?:<[^<>]*>|[^ ]+)"
                        r"(?: +(?:\"[^\"]*\"|'[^']*'|\([^()]*\)))? *")


def _markdown_start(line: str, paragraph: bool):
    """Classify a leaf or container opener, respecting paragraph interruption."""
    stripped = line.lstrip(" ")
    if not stripped:
        return "blank", None
    if len(line) - len(stripped) >= 4:
        return ("text" if paragraph else "code"), None
    if _ATX.fullmatch(line):
        return "heading", None
    if (marker := _FENCE.fullmatch(line)) and (marker[1][0] == "~" or "`" not in marker[2]):
        return "fence", marker[1]
    if _RULE.fullmatch(line):
        return "rule", None
    if quote := _QUOTE.match(line):
        return "quote", quote.end()
    if item := _LIST.match(line):
        marker, spaces = item.groups()
        nonempty = item.end() < len(line)
        if not paragraph or (nonempty and (len(marker) == 1 or int(marker[:-1]) == 1)):
            return "list", item.end(1) + (len(spaces) if nonempty and len(spaces) <= 4 else 1)
    if stripped.startswith("<"):
        for opener, closer in _HTML_DELIMITERS:
            if opener.match(stripped):
                return "html", closer
        if _HTML_BLOCK_TAG.match(stripped) or (not paragraph and _HTML_TAG.fullmatch(stripped)):
            return "html", _HTML_UNTIL_BLANK
    if not paragraph and _REFERENCE.fullmatch(line):
        return "reference", None
    return "text", None


def _markdown_blocks(text: str) -> Iterator[tuple[int, str]]:
    """Find top-level CommonMark heading blocks without rendering inline Markdown.

    This scanner handles ordinary single-line link reference definitions, not
    their full multiline grammar. Nested headings stay in the original body.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    containers: list[tuple[str, int]] = []
    empty_item = None
    paragraph = None
    fence = ""
    html_end = None
    body_start = 0
    for index, source in enumerate(lines):
        line = source.expandtabs(4)  # Tab stops matter for structure only, not for titles or body slices.
        depth = 0
        for marker, width in containers:
            if marker == "quote":
                quote = _QUOTE.match(line)
                if not quote:
                    break
                line = line[quote.end():]
            elif depth == empty_item and not line.strip(" "):
                break  # A blank line immediately after an empty item closes it.
            elif line.startswith(" " * width) or not line.strip(" "):
                line = line[width:]
            else:
                break
            depth += 1
        empty_item = None

        if depth < len(containers):
            # An unprefixed line can lazily continue a container's paragraph.
            # An outdented list item starts a block even if it couldn't interrupt
            # an ordinary paragraph at its own indentation.
            if (paragraph is not None and not _LIST.match(line)
                    and _markdown_start(line, paragraph=True)[0] == "text"):
                continue
            del containers[depth:]
            paragraph, fence, html_end = None, "", None

        if fence:
            stripped = line.lstrip(" ")
            closer = stripped.rstrip(" ")
            if len(line) - len(stripped) < 4 and closer.startswith(fence) and not closer.strip(fence[0]):
                fence = ""
            continue
        if html_end is not None:
            if html_end.search(line):
                html_end = None
            continue

        # A Setext underline takes precedence over a rule only when it
        # immediately follows a paragraph in the same container.
        if paragraph is not None and (underline := _SETEXT.fullmatch(line)):
            if not containers:
                for previous in lines[body_start:paragraph]:
                    yield 0, previous
                yield (1 if underline[1][0] == "=" else 2), "\n".join(lines[paragraph:index]).strip()
                body_start = index + 1
            paragraph = None
            continue

        kind, value = _markdown_start(line, paragraph is not None)
        while kind in ("quote", "list"):
            containers.append((kind, value))
            line = line[value:]
            if kind == "list" and not line.strip(" "):
                empty_item = len(containers) - 1
            paragraph = None
            kind, value = _markdown_start(line, paragraph=False)

        if kind == "text":
            if paragraph is None:
                paragraph = index
            continue
        paragraph = None
        if kind == "fence":
            fence = value
        elif kind == "html" and not value.search(line):
            html_end = value
        elif kind == "heading" and not containers:
            heading = _ATX.fullmatch(source)
            for previous in lines[body_start:index]:
                yield 0, previous
            title = re.sub(r"(?:^|[ \t]+)#+[ \t]*$", "", heading[2] or "").strip()
            yield len(heading[1]), title
            body_start = index + 1

    for previous in lines[body_start:]:
        yield 0, previous


def _text_blocks(text: str) -> Iterator[tuple[int, str]]:
    # Plain text may put a clause title on its own line or use `第一条：正文`.
    ordinal = r"第[一二三四五六七八九十百千0-9]+"
    levels = {"章": 1, "节": 2, "条": 3}
    for line in text.splitlines():
        if inline := re.match(rf"^\s*({ordinal}条)\s*[：:]\s*(\S.*)$", line):
            yield levels["条"], inline[1]
            yield 0, inline[2]
        else:
            heading = re.match(rf"^\s*({ordinal}([章节条])[^。]*)$", line)
            yield (levels[heading[2]], heading[1].strip()) if heading else (0, line)


def parse_sections(text: str, suffix: str) -> tuple[str, tuple[ParsedSection, ...]]:
    if suffix == ".py":
        result = []
        counts = Counter()

        def visit(node, parent=(), parents=()):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                parent = _child_path(parent, node.name, counts)
                if not isinstance(node, ast.ClassDef):
                    result.append(ParsedSection(heading=node.name, body=ast.get_source_segment(text, node),
                                                parents=parents, node_path=parent))
                parents = (*parents, node.name)
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.stmt, ast.ExceptHandler, ast.match_case)):
                    visit(child, parent, parents)

        visit(ast.parse(text))  # Parse example source only, never execute it.
        return "text/x-python", tuple(result)
    if suffix == ".txt":
        return "text/plain", _heading_sections(_text_blocks(text))
    if suffix == ".md":
        return "text/markdown", _heading_sections(_markdown_blocks(text))
    if suffix == ".html":
        parser = HTMLSections()
        parser.feed(text)
        parser.close()
        parser.flush()
        return "text/html", _heading_sections(parser.blocks)
    raise ValueError(f"不支持的客服文档格式：{suffix}")


Offsets = Callable[[str], list[tuple[int, int]]]


def token_chunks(text: str, size: int, overlap: int, offsets: Offsets):
    """Keep structural units whole; for an oversized unit prefer paragraph, sentence, then token boundaries."""
    if size <= overlap:
        raise ValueError("切片上限不足以容纳标题与重叠 Token。")
    start = 0
    while start < len(text):
        remaining = text[start:]
        spans = offsets(remaining)
        if len(spans) <= size:
            if remaining.strip():
                yield remaining.strip()
            return
        end = limit = spans[size - 1][1]
        for boundary in (r"\n\s*\n", r"[。！？!?；;]|\n"):
            positions = [m.end() for m in re.finditer(boundary, remaining[:limit])]
            if positions and len(offsets(remaining[:positions[-1]])) > overlap:
                end = positions[-1]
                break
        # Encoding an isolated slice can change the tokenization near its boundary.
        while len(offsets(remaining[:end])) > size:
            end -= 1
        yield remaining[:end].strip()
        actual = offsets(remaining[:end])
        step = actual[-overlap][0] if overlap and len(actual) > overlap else end
        start += max(step, 1)


_ITEM = re.compile(
    r"( *)(?:(?:([-+*])|[0-9]{1,9}([.)]))(?= |$)|"
    r"([（(])[一二三四五六七八九十百千零〇两0-9]+[）)]|[一二三四五六七八九十百千零〇两0-9]+([、．]))"
)
_MICRO_TITLE = re.compile(r"(?:【[^】]+】|\*\*[^*]+\*\*|__[^_]+__)[：:]?")
_TABLE_RULE = re.compile(r" *\|? *:?-+:? *(?:\| *:?-+:? *)*\|? *")
_SENTENCE_END = re.compile(r"(?:[。！？!?；;]+[”’」』）》)\"']*|\.+[”’」』）》)\"']*(?=\s|$))\s*")


def _semantic_blocks(text: str) -> Iterator[tuple[str, list[str]]]:
    """Find units inside a section; leave section identity to parse_sections."""
    lines = text.splitlines(keepends=True)
    layout = [line.expandtabs(4).rstrip("\r\n") for line in lines]

    def classify(i):
        line = layout[i]
        if not line.strip():
            return "blank", None
        if (_MICRO_TITLE.fullmatch(line.strip()) or (line.rstrip().endswith(("：", ":"))
                and i + 1 < len(lines) and _ITEM.match(layout[i + 1]))):
            return "title", None
        if (fence := _FENCE.fullmatch(line)) and (fence[1][0] == "~" or "`" not in fence[2]):
            return "fence", fence[1]
        if (i + 1 < len(lines) and "|" in line and "|" in layout[i + 1]
                and _TABLE_RULE.fullmatch(layout[i + 1])):
            return "table", None
        if item := _ITEM.match(line):
            return "list", (len(item[1]), item[item.lastindex])
        return "paragraph", None

    i = 0
    while i < len(lines):
        kind, marker = classify(i)
        start = i
        i += 1
        if kind == "blank":
            continue
        if kind == "fence":
            while i < len(lines):
                candidate = layout[i].lstrip(" ")
                i += 1
                if (len(layout[i - 1]) - len(candidate) < 4 and candidate.startswith(marker)
                        and not candidate.rstrip().strip(marker[0])):
                    # Keep the closing marker with the last code line if possible.
                    rows = lines[start:i]
                    yield kind, [*rows[:-2], "".join(rows[-2:])] if len(rows) > 2 else rows
                    break
            else:
                yield kind, lines[start:i]  # An unclosed Markdown fence consumes the rest.
        elif kind == "table":
            i += 1  # Header and delimiter together form the first logical row.
            while i < len(lines) and "|" in layout[i] and classify(i)[0] not in ("fence", "table", "list", "title"):
                i += 1
            yield kind, ["".join(lines[start:start + 2]), *lines[start + 2:i]]
        elif kind == "list":
            items, item_start = [], start
            while i < len(lines):
                end = i
                while i < len(lines) and not layout[i].strip():
                    i += 1
                if i < len(lines):
                    following, next_marker = classify(i)
                    if following == "list" and next_marker == marker:
                        items.append("".join(lines[item_start:i]))
                        item_start = i
                    elif (len(layout[i]) - len(layout[i].lstrip(" ")) > marker[0]
                          or (i == end and following == "paragraph")):
                        pass  # Nested content or an unindented lazy continuation.
                    else:
                        i = end
                        break
                    i += 1
                else:
                    i = end
                    break
            yield kind, [*items, "".join(lines[item_start:i])]
        else:
            continuation = "blank" if kind == "title" else "paragraph"
            while i < len(lines) and classify(i)[0] == continuation:
                i += 1
            yield kind, ["".join(lines[start:i])]


def _sentences(text: str) -> Iterator[str]:
    start = 0
    for end in _SENTENCE_END.finditer(text):
        yield text[start:end.end()]
        start = end.end()
    if start < len(text):
        yield text[start:]


def _hard_parts(text: str, size: int, offsets: Offsets, fits: Callable[[str], bool]) -> Iterator[str]:
    while text:
        if fits(text):
            yield text
            return
        spans = offsets(text)
        end = spans[min(size, len(spans)) - 1][1] if spans else len(text) - 1
        # Isolated slices may tokenize differently from their original context.
        while end > 0 and not fits(text[:end]):
            end -= 1
        if end <= 0:
            raise ValueError("切片上限不足以容纳单个字符。")
        yield text[:end]
        text = text[end:]


def semantic_chunks(text: str, size: int, offsets: Offsets, *, overlap: int) -> Iterator[str]:
    """Keep semantic units whole; only continuations of oversized units may overlap."""
    if not 0 <= overlap < size:
        raise ValueError("正文切片 Token 上限必须大于非负 overlap。")

    title = ""
    for kind, parts in _semantic_blocks(text):
        if kind == "title":
            title += parts[0]
            continue
        yield from _split_semantic_block(kind, title, parts, size, overlap, offsets)
        title = ""
    if title:
        yield from _split_semantic_block("paragraph", "", [title], size, overlap, offsets)


def _split_semantic_block(kind: str, title: str, parts: list[str], size: int, overlap: int,
                          offsets: Offsets) -> Iterator[str]:
    def clean(value):
        return value.strip() if kind == "paragraph" else value.strip("\r\n")

    def fits(value):
        return len(offsets(clean(value))) <= size

    block = title + "".join(parts)
    if fits(block):
        yield clean(block)
        return

    def pieces():
        for index, part in enumerate([title, *parts]):
            if not part:
                continue
            # A paragraph that fits alone may still need splitting to keep its title with the opening sentence.
            needs_title_space = kind == "paragraph" and index == 1 and title and not fits(title + part)
            if fits(part) and not needs_title_space:
                yield part
                continue
            # Keep a multi-line list item or header intact unless it is itself too large.
            smaller = _sentences(part) if kind == "paragraph" else part.splitlines(keepends=True)
            for piece in smaller:
                if fits(piece):
                    yield piece
                else:
                    room = size - overlap
                    yield from _hard_parts(piece, room, offsets, lambda part: len(offsets(clean(part))) <= room)

    buffered = ""
    for piece in pieces():
        if buffered and not fits(buffered + piece):
            if buffered.strip():
                yield clean(buffered)
            # Keep as much of the previous tail as fits without breaking the next semantic piece.
            tail = offsets(buffered)[-overlap:] if overlap else ()
            buffered = next((buffered[start:] for start, _ in tail if fits(buffered[start:] + piece)), "")
        buffered += piece
    if buffered.strip():
        yield clean(buffered)
