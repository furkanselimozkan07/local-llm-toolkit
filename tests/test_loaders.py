import pytest

from llm_toolkit.loaders import (
    LoaderError,
    iter_files,
    load_directory,
    load_file,
    load_markdown,
    load_pdf,
    load_text,
)


def make_pdf(pages: list[str]) -> bytes:
    """Build a minimal valid PDF whose pages each show one line of text."""
    objs: list[bytes] = []
    n = len(pages)
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    font_id = 3 + 2 * n
    for i, text in enumerate(pages):
        content_id = 4 + 2 * i
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents {content_id} 0 R "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode()
        )
        stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode()
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = b"%PDF-1.4\n"
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return out


def test_load_text_normalises_newlines(tmp_path):
    f = tmp_path / "a.txt"
    f.write_bytes(b"line1\r\n\r\n\r\n\r\nline2\r\n")
    (doc,) = load_text(f)
    assert doc.text == "line1\n\nline2"
    assert doc.metadata["source"] == str(f)


def test_empty_file_gives_no_documents(tmp_path):
    f = tmp_path / "e.txt"
    f.write_text("  \n\n")
    assert load_text(f) == []


def test_turkish_cp1254_fallback(tmp_path):
    f = tmp_path / "tr.txt"
    f.write_bytes("Işık çok güzel, şğ".encode("cp1254"))
    assert load_text(f)[0].text == "Işık çok güzel, şğ"


def test_utf8_bom_is_removed(tmp_path):
    f = tmp_path / "bom.txt"
    f.write_bytes(b"\xef\xbb\xbfhello")
    assert load_text(f)[0].text == "hello"


def test_markdown_front_matter_and_title(tmp_path):
    f = tmp_path / "n.md"
    f.write_text("---\ntags: [a]\n---\n\n# My Notes\n\nBody text.\n", encoding="utf-8")
    (doc,) = load_markdown(f)
    assert "tags" not in doc.text
    assert doc.metadata["title"] == "My Notes"
    assert doc.text.startswith("# My Notes")


def test_markdown_without_heading_has_no_title(tmp_path):
    f = tmp_path / "n.md"
    f.write_text("just text")
    assert "title" not in load_markdown(f)[0].metadata


def test_pdf_pages(tmp_path):
    pytest.importorskip("pypdf")
    f = tmp_path / "d.pdf"
    f.write_bytes(make_pdf(["Hello page one", "Second page here"]))
    docs = load_pdf(f)
    assert [d.metadata["page"] for d in docs] == [1, 2]
    assert "Hello page one" in docs[0].text
    assert "Second page" in docs[1].text


def test_broken_pdf_raises(tmp_path):
    pytest.importorskip("pypdf")
    f = tmp_path / "bad.pdf"
    f.write_bytes(b"not a pdf")
    with pytest.raises(LoaderError):
        load_pdf(f)


def test_load_file_dispatch_and_errors(tmp_path):
    (tmp_path / "x.md").write_text("# T\nhi")
    assert load_file(tmp_path / "x.md")[0].metadata["type"] == "markdown"
    (tmp_path / "x.exe").write_text("zzz")
    with pytest.raises(LoaderError):
        load_file(tmp_path / "x.exe")
    with pytest.raises(LoaderError):
        load_file(tmp_path / "missing.txt")


def test_directory_recursive_skips_hidden_and_unsupported(tmp_path):
    (tmp_path / "a.txt").write_text("alpha")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.md").write_text("# B\nbeta")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "c.txt").write_text("hidden")
    (tmp_path / "img.png").write_bytes(b"\x89PNG")
    names = [p.name for p in iter_files(tmp_path)]
    assert names == ["a.txt", "b.md"]
    docs = load_directory(tmp_path)
    assert {d.text for d in docs} == {"alpha", "# B\nbeta"}
    assert [d.text for d in load_directory(tmp_path, recursive=False)] == ["alpha"]


def test_directory_skip_errors_flag(tmp_path):
    pytest.importorskip("pypdf")
    (tmp_path / "bad.pdf").write_bytes(b"junk")
    (tmp_path / "ok.txt").write_text("fine")
    assert [d.text for d in load_directory(tmp_path)] == ["fine"]
    with pytest.raises(LoaderError):
        load_directory(tmp_path, skip_errors=False)


def test_load_directory_accepts_single_file(tmp_path):
    f = tmp_path / "one.txt"
    f.write_text("solo")
    assert load_directory(f)[0].text == "solo"
