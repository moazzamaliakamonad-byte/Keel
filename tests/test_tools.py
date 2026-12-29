import openpyxl
import pytest

from keel.tools import _extract_video_id, read_attachment, run_python


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?t=42", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/shorts/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://example.com/not-a-video", None),
    ],
)
def test_extract_video_id(raw, expected):
    assert _extract_video_id(raw) == expected


def test_read_attachment_text_xlsx_and_media(tmp_path, monkeypatch):
    monkeypatch.setattr("keel.tools.ATTACHMENTS_DIR", tmp_path)

    (tmp_path / "note.txt").write_text("hello keel", encoding="utf-8")
    assert read_attachment.invoke({"file_name": "../note.txt"}) == "hello keel"

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sales"
    ws.append(["Item", "Qty"])
    ws.append(["Apples", 5])
    wb.save(tmp_path / "sales.xlsx")

    sheet_out = read_attachment.invoke({"file_name": "sales.xlsx"})
    assert "## Sheet: Sales" in sheet_out
    assert "Apples\t5" in sheet_out

    (tmp_path / "clip.mp3").write_bytes(b"fake-audio")
    media_out = read_attachment.invoke({"file_name": "clip.mp3"})
    assert "binary media file" in media_out


def test_run_python_stdout_and_stderr(tmp_path, monkeypatch):
    monkeypatch.setattr("keel.tools.ATTACHMENTS_DIR", tmp_path / "attachments")
    (tmp_path / "attachments").mkdir()

    assert run_python.invoke({"code": "print(6 * 7)"}) == "42"
    err_out = run_python.invoke({"code": "1 / 0"})
    assert "STDERR:" in err_out
    assert "ZeroDivisionError" in err_out