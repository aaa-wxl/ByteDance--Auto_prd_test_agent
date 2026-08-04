from pypdf import PdfReader


def extract_pdf_text(file_obj, max_chars=20000):
    try:
        file_obj.seek(0)
        reader = PdfReader(file_obj)
        parts = []
        for page in reader.pages:
            text = page.extract_text() or ""
            if text.strip():
                parts.append(text.strip())
            if sum(len(part) for part in parts) >= max_chars:
                break
        content = "\n\n".join(parts).strip()
        return content[:max_chars] if content else "[PDF解析为空] 当前 PDF 可能是扫描件或图片型 PDF"
    except Exception as e:
        return f"[PDF解析失败] {str(e)}"
