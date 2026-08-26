from findocgpt.security.provenance_wrapper import wrap_chunk, wrap_chunks, strip_provenance


def test_wrap_chunk_format_exact():
    chunk = {"chunk_id": "c1", "text": "Risk factor text."}
    wrapped = wrap_chunk(chunk)
    assert wrapped == (
        '<retrieved_data source="10-K" untrusted="true" chunk_id="c1">\n'
        'Risk factor text.\n</retrieved_data>'
    )


def test_wrap_chunks_joins_with_newline():
    chunks = [{"chunk_id": "a", "text": "one"}, {"chunk_id": "b", "text": "two"}]
    wrapped = wrap_chunks(chunks)
    assert wrapped.count("<retrieved_data") == 2
    assert "one" in wrapped and "two" in wrapped


def test_strip_provenance_round_trips():
    chunks = [{"chunk_id": "x1", "text": "some risk text"}]
    wrapped = wrap_chunks(chunks)
    stripped = strip_provenance(wrapped)
    assert len(stripped) == 1
    assert stripped[0].chunk_id == "x1"
    assert stripped[0].text == "some risk text"


def test_strip_provenance_handles_multiline_chunk_text():
    chunks = [{"chunk_id": "m1", "text": "line one\nline two\nline three"}]
    wrapped = wrap_chunks(chunks)
    stripped = strip_provenance(wrapped)
    assert stripped[0].text == "line one\nline two\nline three"