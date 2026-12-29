import time
import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from langchain_core.tools import tool
import re

from youtube_transcript_api import YouTubeTranscriptApi, YouTubeTranscriptApiException
from pathlib import Path

import openpyxl
import subprocess
import sys
from keel.models import ROOT_DIR

ATTACHMENTS_DIR = ROOT_DIR / "data" / "attachments"
MAX_PAGE_CHARS = 8000
USER_AGENT = "keel/0.1 (https://github.com/moazzamaliakamonad-byte/keel)"


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web for URLs and short snippets. Follow up with fetch_webpage to read full page content."""
    results = []
    last_err = None
    for attempt in range(3):
        try:
            results = DDGS(timeout=10).text(query, max_results=max_results)
            if results:
                break
        except DDGSException as exc:
            last_err = exc
        if attempt < 2:
            time.sleep(1.0)

    if not results:
        detail = str(last_err).rstrip(".") if last_err else "No results found"
        return (
            f"Search failed: {detail}. Avoid quotes or site: operators, "
            "or call fetch_webpage directly on a URL already returned."
        )

    lines = []
    for i, item in enumerate(results, 1):
        lines.append(
            f"{i}. {item.get('title', '')}\n"
            f"   URL: {item.get('href', '')}\n"
            f"   {item.get('body', '')}"
        )
    lines.append(
        "\n(Snippets are incomplete. Call fetch_webpage(url=..., find_text=...) "
        "on the best URL above instead of repeating web_search.)"
    )
    return "\n".join(lines)


@tool
def fetch_webpage(url: str, start_char: int = 0, find_text: str = "") -> str:
    """Fetch a webpage as plain text. Use find_text to jump to a section (e.g. 'Discography') or start_char to read further."""
    try:
        response = httpx.get(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout=15.0,
            follow_redirects=True,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        return f"Failed to fetch {url}: {exc}"

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer"]):
        tag.decompose()

    text = "\n".join(
        line.strip() for line in soup.get_text("\n").splitlines() if line.strip()
    )
    total = len(text)

    if find_text:
        idx = text.lower().find(find_text.lower())
        if idx == -1:
            return f"Text {find_text!r} not found in {url} ({total} chars)."
        start_char = max(0, idx - 400)

    start_char = max(0, start_char)
    if start_char >= total:
        return f"start_char={start_char} is past end of page ({total} chars)."

    end_char = min(total, start_char + MAX_PAGE_CHARS)
    chunk = text[start_char:end_char]
    if end_char < total or start_char > 0:
        return (
            f"{chunk}\n"
            f"...[showing chars {start_char}:{end_char} of {total}; "
            f"call fetch_webpage(url, start_char={end_char}) or pass find_text=...]"
        )
    return chunk


_YT_ID_RE = re.compile(r"(?:v=|youtu\.be/|shorts/|live/|embed/)([\w-]{11})")


def _extract_video_id(url_or_id: str) -> str | None:
    text = url_or_id.strip()
    if re.fullmatch(r"[\w-]{11}", text):
        return text
    match = _YT_ID_RE.search(text)
    return match.group(1) if match else None


@tool
def get_youtube_transcript(url: str) -> str:
    """Fetch the English caption transcript for a YouTube URL or 11-character video ID."""
    video_id = _extract_video_id(url)
    if not video_id:
        return f"Could not extract a YouTube video ID from: {url}"

    try:
        transcript = YouTubeTranscriptApi().fetch(video_id)
    except YouTubeTranscriptApiException as exc:
        return f"Transcript unavailable for {video_id}: {exc}"

    text = "\n".join(snippet.text for snippet in transcript)
    if len(text) > MAX_PAGE_CHARS:
        return text[:MAX_PAGE_CHARS] + "\n...[truncated]"
    return text


@tool
def read_attachment(file_name: str) -> str:
    """Read text, code (.py, .txt, .csv), or Excel (.xlsx) files from data/attachments/."""
    path = ATTACHMENTS_DIR / Path(file_name).name
    if not path.exists():
        return f"Attachment not found: {path.name}"

    suffix = path.suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg", ".webp", ".mp3", ".wav", ".m4a"}:
        return (
            f"{path.name} is a binary media file ({suffix}). "
            "It is already attached directly to the prompt for multimodal inspection."
        )

    if suffix == ".xlsx":
        wb = openpyxl.load_workbook(path, data_only=True)
        sections = []
        for sheet in wb.sheetnames:
            ws = wb[sheet]
            rows = [
                "\t".join("" if cell is None else str(cell) for cell in row)
                for row in ws.iter_rows(values_only=True)
            ]
            sections.append(f"## Sheet: {sheet}\n" + "\n".join(rows))
        text = "\n\n".join(sections)
    else:
        text = path.read_text(encoding="utf-8", errors="replace")

    if len(text) > MAX_PAGE_CHARS:
        return text[:MAX_PAGE_CHARS] + "\n...[truncated]"
    return text


@tool
def run_python(code: str) -> str:
    """Execute a short Python snippet in a subprocess and return stdout and stderr."""
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=15,
            cwd=str(ATTACHMENTS_DIR.parent),
        )
    except subprocess.TimeoutExpired:
        return "Execution timed out after 15 seconds."

    parts = []
    if result.stdout.strip():
        parts.append(result.stdout.strip())
    if result.stderr.strip():
        parts.append(f"STDERR:\n{result.stderr.strip()}")
    if not parts:
        return "(no output)"

    output = "\n".join(parts)
    if len(output) > MAX_PAGE_CHARS:
        return output[:MAX_PAGE_CHARS] + "\n...[truncated]"
    return output


ALL_TOOLS = [
    web_search,
    fetch_webpage,
    get_youtube_transcript,
    read_attachment,
    run_python,
]