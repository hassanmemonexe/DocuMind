import io
import re
from pathlib import Path

from markitdown import MarkItDown, StreamInfo

converter = MarkItDown()


def extract_markdown(file_bytes, filename):
    if not file_bytes:
        return ""
    ext = Path(filename).suffix.lower()
    if ext == ".txt":
        return file_bytes.decode("utf-8", errors="replace")
    result = converter.convert_stream(
        io.BytesIO(file_bytes),
        stream_info=StreamInfo(extension=ext, filename=filename),
    )
    return result.text_content or ""


def clean_markdown(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "").replace("\x0c", "\n\n")
    text = re.sub(r"<!--\s*Slide number:\s*(\d+)\s*-->", r"\n## Slide \1\n", text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if (stripped.isdigit() and len(stripped) <= 3) or re.fullmatch(
            r"page\s+\d+(?:\s*(?:of|/)\s*\d+)?", stripped, re.I
        ):
            continue
        lines.append(line.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def split_sections(markdown_text):
    sections = []
    heading = "General"
    lines = []
    for line in markdown_text.splitlines():
        match = re.match(r"^#{1,6}\s+(.+)", line.strip())
        if match:
            if lines:
                sections.append((heading, "\n".join(lines).strip()))
                lines = []
            heading = match.group(1).strip("#*_` ") or "General"
        else:
            lines.append(line)
    if lines:
        sections.append((heading, "\n".join(lines).strip()))
    return [(h, body) for h, body in sections if body]


def chunk_markdown(markdown_text, filename, chunk_size=160, overlap=30):
    chunks = []
    for section, body in split_sections(markdown_text):
        paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
        current = []
        word_count = 0
        for para in paragraphs:
            words = para.split()
            if len(words) > chunk_size:
                if current:
                    chunks.append({"filename": filename, "section": section, "text": "\n\n".join(current)})
                    current = []
                    word_count = 0
                step = max(chunk_size - overlap, 1)
                for i in range(0, len(words), step):
                    piece = " ".join(words[i : i + chunk_size])
                    chunks.append({"filename": filename, "section": section, "text": piece})
                continue
            if current and word_count + len(words) > chunk_size:
                chunks.append({"filename": filename, "section": section, "text": "\n\n".join(current)})
                tail = " ".join(" ".join(current).split()[-overlap:]) if overlap else ""
                if tail and len(tail.split()) + len(words) <= chunk_size:
                    current = [tail, para]
                else:
                    current = [para]
                word_count = sum(len(p.split()) for p in current)
            else:
                current.append(para)
                word_count += len(words)
        if current:
            chunks.append({"filename": filename, "section": section, "text": "\n\n".join(current)})
    return chunks
