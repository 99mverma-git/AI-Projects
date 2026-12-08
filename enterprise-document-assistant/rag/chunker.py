"""
=========================================================
STRUCTURE-AWARE CHUNKING
=========================================================

The old chunker cut text every 500 characters, often in the
middle of a word or sentence. This one respects structure:

1. Find headings (Markdown "#", ALL CAPS lines, numbered
   titles like "2.1 Leave policy", short Title Case lines).
2. Group lines into paragraphs; bullets start a new one.
3. Pack whole paragraphs into chunks of up to CHUNK_SIZE
   characters. A paragraph that is too long is split by
   sentences, and a sentence that is too long by words.
4. Start each new chunk with the last sentences of the
   previous one (CHUNK_OVERLAP characters), so an answer
   that spans a boundary is still found. Overlap never
   crosses into a different section.

Each chunk remembers its section heading ("Benefits >
Remote work"). The heading is stored as metadata, shown in
citations, and added in front of the text that is embedded
("contextual chunk headers"), which helps search a lot for
short chunks like table rows.
=========================================================
"""

import re


BULLET = re.compile(r"^\s*(?:[-*•▪◦●]|\(?\d{1,3}[.)]|\(?[a-z][.)])\s+")
NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+){0,4})\.?\s+[A-Z][^.!?]*$")
SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[A-Z0-9\"'(\[])")


def heading_level(line):
    """Return a heading level (1-6) if `line` looks like a heading, else 0."""

    line = line.strip()

    if not line or len(line) > 90:
        return 0

    match = re.match(r"^(#{1,6})\s+\S", line)
    if match:
        return len(match.group(1))

    if line[-1] in ".,;:!?" or BULLET.match(line) and not NUMBERED_HEADING.match(line):
        return 0

    words = line.split()
    if len(words) > 10:
        return 0

    match = NUMBERED_HEADING.match(line)
    if match and len(words) <= 10:
        return min(match.group(1).count(".") + 1, 6)

    letters = [c for c in line if c.isalpha()]
    if len(letters) >= 3 and line.upper() == line:
        return 1

    if len(words) <= 8 and line[0].isupper():
        long_words = [w for w in words if len(w) > 3]
        capitalised = [w for w in long_words if w[0].isupper()]
        if long_words and len(capitalised) / len(long_words) >= 0.75:
            return 2

    return 0


def _clean_heading(line):
    return re.sub(r"^#{1,6}\s+", "", line.strip())


def iter_blocks(text):
    """Yield ("heading", level, text) and ("para", 0, text) blocks."""

    paragraph = []

    def flush():
        if paragraph:
            joined = "\n".join(paragraph).strip()
            paragraph.clear()
            if joined:
                return ("para", 0, joined)
        return None

    for raw in (text or "").replace("\r\n", "\n").split("\n"):
        line = raw.rstrip()

        if not line.strip():
            block = flush()
            if block:
                yield block
            continue

        level = heading_level(line)
        if level:
            block = flush()
            if block:
                yield block
            yield ("heading", level, line.strip())
            continue

        if BULLET.match(line) and paragraph:
            block = flush()
            if block:
                yield block

        paragraph.append(line)

    block = flush()
    if block:
        yield block


def split_sentences(text):
    return [s for s in SENTENCE_END.split(text) if s.strip()]


def _split_long(text, chunk_size):
    """Split one paragraph into units that each fit in a chunk."""

    if len(text) <= chunk_size:
        return [text]

    units = []
    for sentence in split_sentences(text):
        if len(sentence) <= chunk_size:
            units.append(sentence)
            continue
        # A huge "sentence" (tables, lists without punctuation): cut by words.
        words, current = sentence.split(), ""
        for word in words:
            if current and len(current) + 1 + len(word) > chunk_size:
                units.append(current)
                current = word
            else:
                current = f"{current} {word}" if current else word
        if current:
            units.append(current)
    return units


def _overlap_tail(units, overlap):
    """The last whole units of a chunk that fit in `overlap` characters."""

    if overlap <= 0 or not units:
        return []

    tail, size = [], 0
    for unit in reversed(units):
        if size + len(unit) > overlap:
            break
        tail.insert(0, unit)
        size += len(unit) + 1

    if tail:
        return tail

    # The last unit alone is bigger than the overlap: keep its end.
    text = units[-1][-overlap:]
    cut = text.find(" ")
    return [text[cut + 1:] if 0 <= cut < len(text) - 1 else text]


def _pack(units, chunk_size, overlap):
    chunks, current, size = [], [], 0
    fresh = 0  # units in `current` that are not overlap

    for unit in units:
        if current and size + len(unit) + 1 > chunk_size and fresh:
            chunks.append(current)
            current = _overlap_tail(current, overlap)
            if sum(len(u) + 1 for u in current) + len(unit) > chunk_size:
                current = []
            size = sum(len(u) + 1 for u in current)
            fresh = 0
        current.append(unit)
        size += len(unit) + 1
        fresh += 1

    if current and fresh:
        chunks.append(current)

    return chunks


def chunk_document(pages, chunk_size=800, chunk_overlap=150):
    """
    Chunk every page of a document.

    Returns a list of dicts:
        {"text", "section", "page_number", "chunk_index"}
    chunk_index restarts at 0 on every page.
    Sections carry over from one page to the next.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be non-negative and smaller than chunk size")

    results = []
    stack = []  # [(level, heading)] for "Parent > Child" section paths

    for page_number, text in enumerate(pages, start=1):
        sections = []           # [(section_path, [units])]
        units, carry = [], []   # carry: headings waiting for body text

        def close_section():
            if units:
                sections.append((" > ".join(h for _, h in stack), list(units)))
                units.clear()

        for kind, level, block in iter_blocks(text):
            if kind == "heading":
                close_section()
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, _clean_heading(block)))
                carry.append(block)
                continue

            if carry:
                units.append("\n".join(carry))
                carry = []
            units.extend(_split_long(block, chunk_size))

        if carry:
            units.append("\n".join(carry))
        close_section()

        index = 0
        for section, section_units in sections:
            for chunk_units in _pack(section_units, chunk_size, chunk_overlap):
                results.append({
                    "text": "\n".join(chunk_units).strip(),
                    "section": section,
                    "page_number": page_number,
                    "chunk_index": index,
                })
                index += 1

    return results


def contextual_text(chunk, filename=""):
    """Text that gets embedded: a short header + the chunk itself."""

    header = " | ".join(part for part in (filename, chunk.get("section")) if part)
    return f"{header}\n{chunk['text']}" if header else chunk["text"]
