import hashlib
import re
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class PDFExtractionError(Exception):
    pass


def validate_pdf_bytes(data: bytes) -> None:
    if not data or len(data) < 8:
        raise PDFExtractionError("Uploaded file is empty or corrupted.")
    if data[:5] != b"%PDF-":
        raise PDFExtractionError("Invalid file format. Only valid PDF files (%PDF-) are accepted.")


def _clean_cell(cell: Any) -> str:
    txt = str(cell or "").replace("\r", " ").replace("\n", " ")
    return re.sub(r"\s+", " ", txt).strip()


def _format_table_markdown(raw_rows: List[List[Any]]) -> Tuple[str, List[str], List[List[str]]]:
    """Normalize PyMuPDF extracted table rows into clean Markdown table + header/body rows."""
    cleaned_rows = [[_clean_cell(c) for c in row] for row in raw_rows if row]
    if not cleaned_rows:
        return "", [], []

    max_cols = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]

    # Drop completely empty columns caused by adjacent cell borders
    keep_cols = [
        c_idx
        for c_idx in range(max_cols)
        if any(row[c_idx] for row in padded)
    ]
    if not keep_cols:
        return "", [], []

    norm_rows = [[row[c_idx] for c_idx in keep_cols] for row in padded]
    norm_rows = [r for r in norm_rows if any(cell for cell in r)]
    if not norm_rows:
        return "", [], []

    headers = norm_rows[0]
    body = norm_rows[1:]
    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in body:
        md_lines.append("| " + " | ".join(row) + " |")
    return "\n".join(md_lines), headers, body


def _refine_table_with_words(t: Any, page_words: List[tuple]) -> List[List[Any]]:
    """
    Re-align merged header/body cells using PyMuPDF word X-coordinates and body column spans
    so closely spaced column headers (like 'Salary / month' and 'Room') never merge into one column.
    """
    raw_rows = t.extract()
    if not raw_rows or len(raw_rows) < 2 or not page_words:
        return raw_rows

    # Only run coordinate splitting if row 0 has None/empty cells where body rows have values,
    # OR if any header cell is missing/merged relative to the body rows.
    t_rows = getattr(t, "rows", [])
    if not t_rows or len(t_rows) < 2:
        return raw_rows

    # Find a canonical body row with complete non-None column bboxes
    best_body_cells = None
    for tr in t_rows[1:]:
        cells = getattr(tr, "cells", [])
        if cells and all(c is not None for c in cells) and len(cells) >= len(raw_rows[0]):
            best_body_cells = cells
            break

    if not best_body_cells:
        return raw_rows

    # Check if row 0 has any merged/None cells or differs from body column count
    row0_has_gap = any(c is None or not str(c).strip() for c in raw_rows[0])
    if not row0_has_gap:
        return raw_rows

    tb = tuple(float(x) for x in t.bbox)
    row0_bbox = None
    for tr0_c in getattr(t_rows[0], "cells", []):
        if tr0_c is not None:
            row0_bbox = tr0_c
            break
    if not row0_bbox:
        return raw_rows

    ry0, ry1 = float(row0_bbox[1]) - 3.0, float(row0_bbox[3]) + 3.0
    header_words = [
        w for w in page_words
        if (tb[0] - 4.0) <= float(w[0]) <= (tb[2] + 4.0)
        and ry0 <= ((float(w[1]) + float(w[3])) / 2.0) <= ry1
    ]
    if not header_words:
        return raw_rows

    # Assign each header word to the column whose body cell X-range contains its left edge wx0
    # (or nearest col x0 if slightly outside bounds).
    num_cols = len(best_body_cells)
    col_buckets: List[List[tuple]] = [[] for _ in range(num_cols)]
    for w in sorted(header_words, key=lambda x: float(x[0])):
        wx0 = float(w[0])
        matched_idx = None
        for ci, cbox in enumerate(best_body_cells):
            if float(cbox[0]) - 6.0 <= wx0 < float(cbox[2]) - 2.0:
                matched_idx = ci
                break
        if matched_idx is None:
            # Pick column with closest left edge x0
            matched_idx = min(range(num_cols), key=lambda ci: abs(wx0 - float(best_body_cells[ci][0])))
        col_buckets[matched_idx].append(w)

    rebuilt_row0 = [
        " ".join(str(w[4]) for w in sorted(bkt, key=lambda x: (round(float(x[1]), 1), float(x[0]))))
        for bkt in col_buckets
    ]
    if any(rebuilt_row0):
        return [rebuilt_row0] + list(raw_rows[1:])
    return raw_rows


def _rect_contains(bbox: Tuple[float, float, float, float], inner: Tuple[float, float, float, float]) -> bool:
    cx = (inner[0] + inner[2]) / 2.0
    cy = (inner[1] + inner[3]) / 2.0
    return (bbox[0] - 2.0) <= cx <= (bbox[2] + 2.0) and (bbox[1] - 2.0) <= cy <= (bbox[3] + 2.0)


def _aligned_tables(words, existing):
    """Find borderless single-line cells using repeated left edges across rows."""
    lines = []
    for word in sorted(words, key=lambda w: (w[1], w[0])):
        if any(_rect_contains(box, word[:4]) for box in existing):
            continue
        if not lines or abs(lines[-1][0][1] - word[1]) > 2:
            lines.append([])
        lines[-1].append(word)
    for line in lines:
        line.sort(key=lambda w: w[0])

    def has_edge(row, x):
        return any(abs(w[0] - x) <= 2 for w in row)

    i = 0
    while i + 2 < len(lines):
        header, first, second = lines[i:i+3]
        # Infer boundaries from body rows, even when adjacent labels touch.
        anchors = [w[0] for w in header if has_edge(first, w[0]) and has_edge(second, w[0])]
        if (len(anchors) < 3 or anchors[0] != header[0][0]
                or min(b-a for a, b in zip(anchors, anchors[1:])) < 25
                or second[0][1] - header[0][1] > 90):
            i += 1
            continue
        rows = []
        j = i
        while j < len(lines):
            row = lines[j]
            if j > i and row[0][1] - lines[j-1][0][1] > 45:
                break
            if abs(row[0][0]-anchors[0]) > 2 or not all(has_edge(row, x) for x in anchors):
                break
            cells = [[] for _ in anchors]
            for w in row:
                column = max(k for k,x in enumerate(anchors) if w[0] >= x-2)
                cells[column].append(w[4].replace('|', '¦'))
            rows.append([' '.join(cell) for cell in cells])
            j += 1
        if len(rows) < 3:
            i += 1
            continue
        group = [w for row in lines[i:j] for w in row]
        box = (min(w[0] for w in group), min(w[1] for w in group),
               max(w[2] for w in group), max(w[3] for w in group))
        md, labels, body = _format_table_markdown(rows)
        yield dict(bbox=box, markdown=md, headers=labels, body=body)
        i = j


def _order_column_blocks(blocks: List[Dict[str, Any]], page_width: float) -> List[Dict[str, Any]]:
    """Order blocks cleanly, preserving two-column academic/report layouts when detected."""
    if len(blocks) < 4 or page_width <= 0:
        return sorted(blocks, key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1)))

    mid = page_width * 0.48
    narrow_left = [b for b in blocks if b["bbox"][2] <= page_width * 0.56 and b["bbox"][0] < mid]
    narrow_right = [b for b in blocks if b["bbox"][0] >= page_width * 0.44]
    spanning = [b for b in blocks if b not in narrow_left and b not in narrow_right]

    if len(narrow_left) >= 2 and len(narrow_right) >= 2:
        spanning_top = [b for b in spanning if b["bbox"][1] < min(x["bbox"][1] for x in narrow_left + narrow_right)]
        spanning_bottom = [b for b in spanning if b not in spanning_top]
        return (
            sorted(spanning_top, key=lambda b: b["bbox"][1])
            + sorted(narrow_left, key=lambda b: b["bbox"][1])
            + sorted(narrow_right, key=lambda b: b["bbox"][1])
            + sorted(spanning_bottom, key=lambda b: b["bbox"][1])
        )

    return sorted(blocks, key=lambda b: (round(b["bbox"][1] / 6.0), round(b["bbox"][0], 1)))


def _is_heading_line(text: str, avg_size: float, is_bold: bool, median_body_size: float) -> bool:
    clean = text.strip()
    if not clean or len(clean) > 110 or ":" in clean or re.match(r"^\d+\s*/\s*\d+$", clean):
        return False
    if re.match(r"^(?:chapter|section|unit|module|part|appendix)\s+[0-9ivx]+", clean, re.IGNORECASE):
        return True
    if avg_size >= median_body_size * 1.15:
        return True
    if is_bold and len(clean.split()) <= 10 and not clean.endswith((".", ",")):
        return True
    if re.match(r"^\d+(?:\.\d+)*\s+[A-Z][A-Za-z\s\-]{2,60}$", clean):
        return True
    return False


def _try_ocr_pages(doc: Any) -> List[Dict[str, Any]]:
    """Optional local OCR fallback when PDF contains scanned images only."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return []

    ocr_pages: List[Dict[str, Any]] = []
    for page_idx, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=200)
        mode = "RGB" if pix.n < 4 else "RGBA"
        img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
        try:
            text = pytesseract.image_to_string(img) or ""
        except Exception:
            return []
        ocr_pages.append({"page_number": page_idx, "text": text.strip(), "headings": [], "tables": []})
    return ocr_pages


def _strip_repeated_headers_footers(pages: List[Dict[str, Any]]) -> None:
    if len(pages) < 3:
        return

    first_lines: Dict[str, int] = {}
    last_lines: Dict[str, int] = {}
    for p in pages:
        lines = [ln.strip() for ln in str(p["text"]).splitlines() if ln.strip()]
        if not lines:
            continue
        first_norm = re.sub(r"\b\d+\b", "#", lines[0])
        last_norm = re.sub(r"\b\d+\b", "#", lines[-1])
        first_lines[first_norm] = first_lines.get(first_norm, 0) + 1
        last_lines[last_norm] = last_lines.get(last_norm, 0) + 1

    threshold = max(3, int(len(pages) * 0.6))
    rep_first = {k for k, v in first_lines.items() if v >= threshold and len(k) < 100}
    rep_last = {k for k, v in last_lines.items() if v >= threshold and len(k) < 100}

    for p in pages:
        lines = str(p["text"]).splitlines()
        if lines:
            fn = re.sub(r"\b\d+\b", "#", lines[0].strip())
            if fn in rep_first:
                lines = lines[1:]
        if lines:
            ln = re.sub(r"\b\d+\b", "#", lines[-1].strip())
            if ln in rep_last:
                lines = lines[:-1]
        p["text"] = "\n".join(lines).strip()


def _extract_facts_from_text_and_tables(
    text: str,
    tables: List[Dict[str, Any]],
    page_num: int,
    section_hint: str,
) -> List[Dict[str, str]]:
    facts: List[Dict[str, str]] = []
    seen = set()

    def _add(field: str, value: str) -> None:
        f = field.strip()
        v = value.strip()
        if not f or not v:
            return
        key = (f.lower(), v.lower(), page_num)
        if key not in seen:
            seen.add(key)
            facts.append(
                {
                    "field": f,
                    "value": v,
                    "page": str(page_num),
                    "section": section_hint,
                }
            )

    for line in text.splitlines():
        if line.strip().startswith("|"):
            continue
        clean_line = re.sub(r"^\s*(?:[-•*]|\d+[\.\)])\s*", "", line)
        # Handle multi-KV segments separated by ' | '
        for seg in re.split(r"\s+\|\s+", clean_line):
            m = re.match(r"^\s*([A-Za-z0-9\s\-_/\u0900-\u097F]{2,48})\s*:\s*(.+?)\s*$", seg)
            if m:
                _add(m.group(1), m.group(2))

    for tbl in tables:
        headers = tbl.get("headers") or []
        body = tbl.get("body") or []
        # 2-column KV table (header might itself be first row if 1st row looks like KV)
        if len(headers) == 2:
            if headers[0] and headers[1] and not headers[0].lower() in {"field", "attribute", "key", "item", "metric", "parameter", "name"}:
                _add(headers[0], headers[1])
            for row in body:
                if len(row) >= 2 and row[0] and row[1]:
                    _add(row[0], row[1])
        elif len(headers) >= 3:
            for row in body:
                entity_prefix = row[0] if row and row[0] else ""
                for idx, hdr in enumerate(headers):
                    if idx < len(row) and hdr and row[idx] and idx > 0:
                        label = f"{entity_prefix} {hdr}".strip() if entity_prefix else hdr
                        _add(label, row[idx])
                        _add(hdr, row[idx])

    return facts


def extract_pdf_pages(file_path: Path) -> Tuple[List[Dict[str, object]], List[Dict[str, str]], str]:
    """
    Extract structured text, font-detected headings, multi-column layout order,
    Markdown tables, and key-value/table facts using PyMuPDF.
    Returns (pages, structured_facts, sha256_hash).
    """
    raw_bytes = file_path.read_bytes()
    validate_pdf_bytes(raw_bytes)
    file_hash = hashlib.sha256(raw_bytes).hexdigest()

    try:
        import pymupdf as fitz
    except ImportError:
        try:
            import fitz
        except ImportError as exc:
            raise PDFExtractionError("PyMuPDF (pymupdf) is not installed.") from exc

    pages: List[Dict[str, object]] = []
    structured_facts: List[Dict[str, str]] = []
    total_chars = 0
    current_section = ""

    try:
        with fitz.open(str(file_path)) as doc:
            # First pass: estimate median body font size across document spans
            span_sizes: List[float] = []
            for page in doc:
                pdict = page.get_text("dict")
                for b in pdict.get("blocks", []):
                    if b.get("type") != 0:
                        continue
                    for ln in b.get("lines", []):
                        for sp in ln.get("spans", []):
                            if (sp.get("text") or "").strip():
                                span_sizes.append(float(sp.get("size", 11.0)))
            median_size = statistics.median(span_sizes) if span_sizes else 11.0

            for page_idx, page in enumerate(doc, start=1):
                page_width = float(page.rect.width or 595.0)
                page_tables: List[Dict[str, Any]] = []
                table_bboxes: List[Tuple[float, float, float, float]] = []

                page_words = page.get_text("words") or []
                try:
                    tf = page.find_tables()
                    for t in getattr(tf, "tables", []):
                        raw_rows = _refine_table_with_words(t, page_words)
                        md, headers, body = _format_table_markdown(raw_rows)
                        if md and headers:
                            bbox = tuple(float(x) for x in t.bbox)
                            table_bboxes.append(bbox)
                            page_tables.append(
                                {
                                    "bbox": bbox,
                                    "markdown": md,
                                    "headers": headers,
                                    "body": body,
                                }
                            )
                except Exception:
                    pass

                for table in _aligned_tables(page_words, list(table_bboxes)):
                    page_tables.append(table)
                    table_bboxes.append(table["bbox"])

                pdict = page.get_text("dict")
                text_blocks = [
                    b for b in pdict.get("blocks", [])
                    if b.get("type") == 0 and b.get("lines")
                ]
                ordered_blocks = _order_column_blocks(text_blocks, page_width)

                items_with_y: List[Tuple[float, str, bool]] = []
                page_headings: List[str] = []

                for b in ordered_blocks:
                    bbox = tuple(float(x) for x in b.get("bbox", (0, 0, 0, 0)))
                    if any(_rect_contains(tb, bbox) for tb in table_bboxes):
                        continue

                    block_lines: List[str] = []
                    for ln in b.get("lines", []):
                        spans = ln.get("spans", [])
                        ln_text = "".join(sp.get("text", "") for sp in spans).strip()
                        if not ln_text:
                            continue
                        sizes = [float(sp.get("size", median_size)) for sp in spans if (sp.get("text") or "").strip()]
                        avg_sz = sum(sizes) / len(sizes) if sizes else median_size
                        is_bold = any(bool(sp.get("flags", 0) & 16) for sp in spans)
                        if _is_heading_line(ln_text, avg_sz, is_bold, median_size):
                            current_section = ln_text
                            page_headings.append(ln_text)
                            block_lines.append(f"## {ln_text}")
                        else:
                            block_lines.append(ln_text)

                    if block_lines:
                        joined_blk = "\n".join(block_lines)
                        # Rejoin soft hyphenations across line wraps
                        joined_blk = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", joined_blk)
                        items_with_y.append((bbox[1], joined_blk, False))

                for pt in page_tables:
                    items_with_y.append((pt["bbox"][1], pt["markdown"], True))

                items_with_y.sort(key=lambda x: x[0])
                page_text = "\n\n".join(item[1] for item in items_with_y).strip()

                # Fallback to simple text if dict extraction yielded nothing while text exists
                if not page_text:
                    page_text = (page.get_text("text") or "").strip()

                total_chars += len(page_text)
                pages.append(
                    {
                        "page_number": page_idx,
                        "text": page_text,
                        "headings": page_headings,
                        "section_heading": current_section,
                        "tables": page_tables,
                    }
                )
                structured_facts.extend(
                    _extract_facts_from_text_and_tables(page_text, page_tables, page_idx, current_section)
                )

            if total_chars == 0:
                ocr_pages = _try_ocr_pages(doc)
                if ocr_pages and any(len(op["text"]) > 0 for op in ocr_pages):
                    pages = ocr_pages
                    total_chars = sum(len(op["text"]) for op in pages)
                    for op in pages:
                        structured_facts.extend(
                            _extract_facts_from_text_and_tables(
                                op["text"], [], int(op["page_number"]), ""
                            )
                        )
    except PDFExtractionError:
        raise
    except Exception as exc:
        raise PDFExtractionError(f"Could not read PDF document: {exc}") from exc

    if total_chars == 0:
        raise PDFExtractionError(
            "No selectable text was found in this PDF. It appears to be a scanned image PDF, and local OCR is currently unavailable."
        )

    _strip_repeated_headers_footers(pages)
    return pages, structured_facts, file_hash
