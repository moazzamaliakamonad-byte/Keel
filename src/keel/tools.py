from pypdf import PdfReader
from urllib.parse import urljoin, urlparse
import io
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
MAX_PAGE_CHARS = 20000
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


def _extract_links(soup: BeautifulSoup, base_url: str, max_links: int = 20) -> list[str]:
    priority_hints = (
        "arxiv.org",
        "doi.org",
        ".pdf",
        "libretexts.org",
        "archive.org",
        "olympedia.org",
        "baseball-reference.com",
        "statmuse.com",
        "npb.jp",
    )
    skip_hints = (
        "action=edit",
        "Special:",
        "wikipedia.org/w/index.php",
        "facebook.com/sharer",
        "twitter.com/intent",
        "linkedin.com/share",
    )
    seen: list[str] = []
    seen_set: set[str] = set()
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith(("#", "mailto:", "javascript:")):
            continue
        full = urljoin(base_url, href).split("#", 1)[0]
        if urlparse(full).scheme not in {"http", "https"}:
            continue
        if any(s in full for s in skip_hints) or full in seen_set:
            continue
        seen_set.add(full)
        seen.append(full)

    prioritized = [u for u in seen if any(h in u.lower() for h in priority_hints)]
    tail = [u for u in seen[-8:] if u not in prioritized]
    combined = (prioritized + tail)[:max_links]
    if len(combined) < max_links:
        for u in seen:
            if u not in combined:
                combined.append(u)
            if len(combined) >= max_links:
                break
    return combined


@tool
def fetch_webpage(url: str, start_char: int = 0, find_text: str = "") -> str:
    """Fetch a webpage or PDF as plain text, including relevant links. Use find_text to jump to a section or start_char to paginate."""
    try:
        response = httpx.get(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout=25.0,
            follow_redirects=True,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        return (
            f"Failed to fetch {url}: {exc}. "
            "Try an alternate source or find_archived_snapshot(url, target_date=...)."
        )

    content_type = response.headers.get("content-type", "").lower()
    is_pdf = (
        "application/pdf" in content_type
        or urlparse(str(response.url)).path.lower().endswith(".pdf")
        or response.content[:5] == b"%PDF-"
    )

    links_block = ""
    if is_pdf:
        try:
            reader = PdfReader(io.BytesIO(response.content))
            pages = []
            for idx, page in enumerate(reader.pages, 1):
                pages.append(
                    f"--- Page {idx} ---\n{(page.extract_text() or '').strip()}"
                )
            text = "\n\n".join(pages)
        except Exception as exc:
            return f"Failed to parse PDF at {url}: {exc}"
    else:
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "nav", "footer"]):
            tag.decompose()
        links = _extract_links(soup, str(response.url))
        if links:
            links_block = "\n\nRelevant links:\n" + "\n".join(f"- {u}" for u in links)
        for table in soup.find_all("table"):
            if table.find("table") is not None:
                continue
            rows = []
            for tr in table.find_all("tr"):
                cells = [
                    " ".join(cell.get_text(" ", strip=True).split())
                    for cell in tr.find_all(["th", "td"])
                ]
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                table.replace_with(soup.new_string("\n" + "\n".join(rows) + "\n"))
        text = "\n".join(
            line.strip() for line in soup.get_text("\n").splitlines() if line.strip()
        )

    total = len(text)
    if find_text:
        idx = text.lower().find(find_text.lower())
        if idx == -1:
            return f"Text {find_text!r} not found in {url} ({total} chars).{links_block}"
        start_char = max(0, idx - 400)

    start_char = max(0, start_char)
    if start_char >= total:
        return f"start_char={start_char} is past end of page ({total} chars).{links_block}"

    end_char = min(total, start_char + MAX_PAGE_CHARS)
    chunk = text[start_char:end_char]
    nav_note = ""
    if end_char < total or start_char > 0:
        nav_note = (
            f"\n...[showing chars {start_char}:{end_char} of {total}; "
            f"call fetch_webpage(url, start_char={end_char}) or pass find_text=...]"
        )
    return f"{chunk}{nav_note}{links_block}"


@tool
def find_archived_snapshot(url: str, target_date: str = "") -> str:
    """Look up historical Wayback Machine snapshots for a URL (target_date as YYYY, YYYYMM, or YYYYMMDD)."""
    params = {"url": url, "output": "json"}
    if target_date.strip():
        params["timestamp"] = target_date.strip()
    try:
        resp = httpx.get(
            "https://archive.org/wayback/available",
            params=params,
            headers={"User-Agent": USER_AGENT},
            timeout=15.0,
        )
        resp.raise_for_status()
        closest = resp.json().get("archived_snapshots", {}).get("closest")
        if closest and closest.get("available"):
            ts = closest["timestamp"]
            orig = closest["url"].split(f"/{ts}/", 1)[-1]
            raw_url = f"https://web.archive.org/web/{ts}id_/{orig}"
            return f"Closest snapshot ({ts}): {raw_url}\n(Archived view: {closest['url']})"
    except httpx.HTTPError:
        pass

    cdx_params = {
        "url": url,
        "output": "json",
        "fl": "timestamp,original,statuscode",
        "filter": "statuscode:200",
        "limit": "-3" if target_date.strip() else "3",
    }
    if target_date.strip():
        cdx_params["to"] = target_date.strip().ljust(8, "9")[:8]
    try:
        resp = httpx.get(
            "https://web.archive.org/cdx/search/cdx",
            params=cdx_params,
            headers={"User-Agent": USER_AGENT},
            timeout=20.0,
        )
        resp.raise_for_status()
        rows = resp.json()
        if len(rows) > 1:
            lines = [
                f"- ({ts}) https://web.archive.org/web/{ts}id_/{orig}"
                for ts, orig, _ in rows[1:]
            ]
            return "Archived snapshots:\n" + "\n".join(lines)
        return f"No archived snapshots found for {url}."
    except Exception as exc:
        return f"Wayback lookup failed for {url}: {exc}"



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




@tool
def analyze_chess_fen(fen: str, depth: int = 4) -> str:
    """Validate a chess FEN and run a deterministic alpha-beta + quiescence search to return the top legal moves and principal variations."""
    import chess

    try:
        board = chess.Board(fen.strip())
    except ValueError as exc:
        return f"Invalid FEN: {exc}"

    if not board.is_valid():
        return f"FEN parsed but position is illegal/invalid: {board.status()}"

    VAL = {
        chess.PAWN: 100,
        chess.KNIGHT: 320,
        chess.BISHOP: 330,
        chess.ROOK: 500,
        chess.QUEEN: 900,
        chess.KING: 0,
    }
    EXACT, LOWER, UPPER = 0, 1, 2
    tt: dict = {}
    search_depth = max(2, min(depth, 5))

    def key_of(b: chess.Board):
        return (
            b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings,
            b.occupied_co[chess.WHITE], b.occupied_co[chess.BLACK],
            b.turn, b.castling_rights, b.ep_square,
        )

    def eval_stm(b: chess.Board) -> int:
        s = sum(
            VAL[p.piece_type] if p.color == chess.WHITE else -VAL[p.piece_type]
            for p in b.piece_map().values()
        )
        return s if b.turn == chess.WHITE else -s

    def order_moves(b: chess.Board, moves, tt_move=None):
        def score(m):
            if m == tt_move:
                return -10**9
            s = 0
            if b.is_capture(m):
                vic = b.piece_at(m.to_square)
                att = b.piece_at(m.from_square)
                s += 100000 + (VAL[vic.piece_type] if vic else 100) * 10 - (VAL[att.piece_type] if att else 0)
            if m.promotion:
                s += 80000
            if b.gives_check(m):
                s += 5000
            return -s
        return sorted(moves, key=score)

    def qsearch(b: chess.Board, alpha: int, beta: int, ply: int, max_ply: int) -> int:
        in_check = b.is_check()
        if in_check:
            moves = list(b.legal_moves)
            if not moves:
                return -100000 + ply
            if ply >= max_ply:
                return eval_stm(b)
        else:
            stand = eval_stm(b)
            if stand >= beta:
                return beta
            if stand > alpha:
                alpha = stand
            if ply >= max_ply:
                return stand
            moves = [m for m in b.legal_moves if b.is_capture(m) or m.promotion]
        for m in order_moves(b, moves):
            b.push(m)
            sc = -qsearch(b, -beta, -alpha, ply + 1, max_ply)
            b.pop()
            if sc >= beta:
                return beta
            if sc > alpha:
                alpha = sc
        return alpha

    def negamax(b: chess.Board, d: int, alpha: int, beta: int, ply: int, ext_left: int) -> int:
        if ply > 0 and b.is_repetition(2):
            return 0
        in_check = b.is_check()
        if in_check and ext_left > 0:
            d += 1
            ext_left -= 1
        if d <= 0:
            return qsearch(b, alpha, beta, ply, ply + 8)
        k, orig_alpha = key_of(b), alpha
        entry = tt.get(k)
        tt_move = entry[3] if entry else None
        if entry and entry[0] >= d and ply > 0:
            ed, ef, es, _ = entry
            if ef == EXACT or (ef == LOWER and es >= beta) or (ef == UPPER and es <= alpha):
                return es
        moves = list(b.legal_moves)
        if not moves:
            return -100000 + ply if in_check else 0
        best, best_m = -10**9, None
        for m in order_moves(b, moves, tt_move):
            b.push(m)
            sc = -negamax(b, d - 1, -beta, -alpha, ply + 1, ext_left)
            b.pop()
            if sc > best:
                best, best_m = sc, m
            if sc > alpha:
                alpha = sc
            if alpha >= beta:
                break
        tt[k] = (d, UPPER if best <= orig_alpha else (LOWER if best >= beta else EXACT), best, best_m)
        return best

    def pv_str(b: chess.Board, first_move: chess.Move, max_len: int = 6) -> str:
        tmp = b.copy()
        sans = []
        m = first_move
        for _ in range(max_len):
            if m is None or m not in tmp.legal_moves:
                break
            sans.append(tmp.san(m))
            tmp.push(m)
            entry = tt.get(key_of(tmp))
            m = entry[3] if entry else None
        return " ".join(sans)

    base_depth = min(search_depth, 4)
    results = []
    for m in order_moves(board, list(board.legal_moves)):
        san = board.san(m)
        board.push(m)
        sc = -negamax(board, base_depth - 1, -10**9, 10**9, 1, 2)
        board.pop()
        results.append((sc, m, san, pv_str(board, m)))
    results.sort(key=lambda x: -x[0])

    if search_depth >= 5:
        refined = []
        for _, m, san, _ in results[:10]:
            board.push(m)
            sc = -negamax(board, search_depth - 1, -10**9, 10**9, 1, 2)
            board.pop()
            refined.append((sc, m, san, pv_str(board, m)))
        refined.sort(key=lambda x: -x[0])
        results = refined + results[10:]

    results = [(sc, san, pv) for sc, _, san, pv in results]

    side = "White" if board.turn == chess.WHITE else "Black"
    lines = [
        f"Valid FEN ({side} to move). Top 5 legal moves (depth {search_depth}, + = better for {side}):"
    ]
    for sc, san, pv in results[:5]:
        lines.append(f"- {san}: {sc:+d} cp | PV: {pv}")
    return "\n".join(lines)


ALL_TOOLS = [
    analyze_chess_fen,
    find_archived_snapshot,
    web_search,
    fetch_webpage,
    get_youtube_transcript,
    read_attachment,
    run_python,
]