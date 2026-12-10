from parse_pdf import select_pdfs


def test_select_pdfs_whole_directory(tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"")
    (tmp_path / "b.pdf").write_bytes(b"")
    assert [pdf.name for pdf in select_pdfs(tmp_path)] == ["a.pdf", "b.pdf"]


def test_select_pdfs_only_stem(tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"")
    (tmp_path / "b.pdf").write_bytes(b"")
    assert [pdf.name for pdf in select_pdfs(tmp_path, "a")] == ["a.pdf"]
    assert [pdf.name for pdf in select_pdfs(tmp_path, "a.pdf")] == ["a.pdf"]


def test_select_pdfs_missing_stem_is_empty(tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"")
    assert select_pdfs(tmp_path, "missing") == []


def test_select_pdfs_keeps_dots_in_arxiv_stems(tmp_path):
    (tmp_path / "1706.03762v7.pdf").write_bytes(b"")
    (tmp_path / "1706.03762v7 (2).pdf").write_bytes(b"")
    assert [pdf.name for pdf in select_pdfs(tmp_path, "1706.03762v7")] == [
        "1706.03762v7.pdf"
    ]
    assert [pdf.name for pdf in select_pdfs(tmp_path, "1706.03762v7.pdf")] == [
        "1706.03762v7.pdf"
    ]
    assert [pdf.name for pdf in select_pdfs(tmp_path, "1706.03762v7 (2)")] == [
        "1706.03762v7 (2).pdf"
    ]
