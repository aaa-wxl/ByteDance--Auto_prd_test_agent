from io import BytesIO

from core.pdf_parser import extract_pdf_text


def test_extract_pdf_text_returns_error_marker_for_invalid_pdf():
    result = extract_pdf_text(BytesIO(b"not a pdf"))
    assert result.startswith("[PDF解析失败]")
