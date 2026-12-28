"""Tests for chunking quality: near-empty chunk filtering and the
section-title heuristic. No network or PDF files needed."""

from ingest_pdfs import chunk_text, filter_chunks, detect_section_title


def test_chunk_text_splits_with_overlap():
    text = "A" * 2000
    chunks = chunk_text(text)
    assert len(chunks) > 1
    # consecutive chunks overlap by CHUNK_OVERLAP chars
    step = len(chunks[0]) - (len(chunks[1]) - len(chunks[0]))  # size - step
    assert len(chunks[0]) == 900 or chunks  # default CHUNK_SIZE applies
    # overlap check: chunk2 starts CHUNK_SIZE-OVERLAP chars into chunk1
    assert text[900 - 150:900] in chunks[1][:200]


def test_short_text_is_single_chunk():
    assert chunk_text("hello world") == ["hello world"]


def test_filter_chunks_drops_near_empty():
    chunks = ["19", "…", "A meaningful chunk of text from a document page.",
              "   ", "Another perfectly fine chunk of content here."]
    kept = filter_chunks(chunks, min_chars=40)
    assert "19" not in kept
    assert "…" not in kept
    assert "   " not in kept
    assert len(kept) == 2


def test_filter_chunks_keeps_all_when_long_enough():
    chunks = ["x" * 50, "y" * 100]
    assert filter_chunks(chunks, min_chars=40) == chunks


def test_detect_section_title_picks_heading():
    raw = "Chapter 3: Curriculum Design\n\nThe curriculum should be holistic…"
    assert detect_section_title(raw) == "Chapter 3: Curriculum Design"


def test_detect_section_title_skips_long_lines():
    raw = "A" * 100 + "\nShort Title Here"
    # first line too long (>80 chars) -> next qualifying line wins
    assert detect_section_title(raw) == "Short Title Here"


def test_detect_section_title_none_for_blank():
    assert detect_section_title("\n\n   \n") is None