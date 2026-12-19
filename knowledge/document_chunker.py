import re
from typing import Dict, List


def _split_large_table(table_block: str, max_chars: int) -> List[str]:
    """Split an oversized Markdown table by row boundaries while preserving table headers on every chunk."""
    lines = [ln for ln in table_block.splitlines() if ln.strip()]
    if len(lines) <= 2 or len(table_block) <= max_chars:
        return [table_block]

    header_prefix = ""
    data_start = 0
    if len(lines) >= 2 and lines[0].strip().startswith("|") and re.match(r"^\|\s*---", lines[1].strip()):
        header_prefix = f"{lines[0]}\n{lines[1]}"
        data_start = 2

    parts: List[str] = []
    cur_lines: List[str] = [header_prefix] if header_prefix else []
    cur_len = len(header_prefix)

    for ln in lines[data_start:]:
        if cur_len + len(ln) + 1 > max_chars and len(cur_lines) > (1 if header_prefix else 0):
            parts.append("\n".join(cur_lines))
            cur_lines = [header_prefix] if header_prefix else []
            cur_len = len(header_prefix)
        cur_lines.append(ln)
        cur_len += len(ln) + 1

    if cur_lines:
        parts.append("\n".join(cur_lines))
    return parts


def _split_text_blocks(text: str) -> List[str]:
    """Split page text into cohesive semantic blocks (sections, tables, bullet groups, paragraphs)."""
    raw_blocks = re.split(r"\n{2,}", text.strip())
    units: List[str] = []
    for blk in raw_blocks:
        blk_s = blk.strip()
        if not blk_s:
            continue
        # Keep heading attached to following paragraph if short standalone '## Heading'
        if units and not blk_s.startswith("|") and re.match(r"^##\s+.+$", units[-1]) and "\n" not in units[-1]:
            units[-1] = units[-1] + "\n" + blk_s
        else:
            units.append(blk_s)
    return units


def chunk_pages(
    pages: List[Dict[str, object]],
    *,
    max_chars: int = 2000,
    overlap_chars: int = 260,
) -> List[Dict[str, object]]:
    """
    Structure-aware chunking (~450-650 tokens target with ~65-80 tokens overlap).
    Preserves section headings, table headers across splits, bullet lists, and
    page boundaries cleanly.
    """
    chunks: List[Dict[str, object]] = []
    chunk_idx = 0
    active_section = ""
    prev_page_tail = ""

    for page in pages:
        page_num = int(page["page_number"])
        page_section = str(page.get("section_heading") or "").strip()
        if page_section:
            active_section = page_section

        text = str(page["text"] or "").strip()
        if not text:
            continue

        blocks = _split_text_blocks(text)
        expanded_blocks: List[str] = []
        for blk in blocks:
            if blk.lstrip().startswith("|") and len(blk) > max_chars:
                expanded_blocks.extend(_split_large_table(blk, max_chars - 120))
            elif len(blk) > max_chars:
                # Split oversized prose block cleanly along line boundaries
                cur: List[str] = []
                cur_len = 0
                for ln in blk.splitlines():
                    if cur_len + len(ln) + 1 > max_chars and cur:
                        expanded_blocks.append("\n".join(cur))
                        tail = cur[-1] if overlap_chars > 0 else ""
                        cur = [tail] if tail else []
                        cur_len = len(tail)
                    cur.append(ln)
                    cur_len += len(ln) + 1
                if cur:
                    expanded_blocks.append("\n".join(cur))
            else:
                expanded_blocks.append(blk)

        buf: List[str] = []
        buf_len = 0

        # Bridge page boundary with trailing overlap context if current page doesn't start with a new heading
        if prev_page_tail and not (expanded_blocks and expanded_blocks[0].startswith("## ")):
            buf.append(prev_page_tail)
            buf_len = len(prev_page_tail)

        for blk in expanded_blocks:
            heading_m = re.match(r"^##\s+(.+)$", blk.splitlines()[0].strip())
            if heading_m:
                active_section = heading_m.group(1).strip()

            if buf_len + len(blk) + 2 > max_chars and buf:
                joined = "\n\n".join(buf)
                header_tag = f"[Page {page_num}" + (f" | Section: {active_section}]" if active_section else "]")
                chunks.append(
                    {
                        "page_number": page_num,
                        "chunk_index": chunk_idx,
                        "section_heading": active_section,
                        "text": f"{header_tag}\n{joined}",
                    }
                )
                chunk_idx += 1

                # Keep overlap tail from the last block without duplicating tables unnecessarily
                last_blk = buf[-1]
                if overlap_chars > 0 and not last_blk.lstrip().startswith("|"):
                    tail_lines = last_blk.splitlines()
                    tail = "\n".join(tail_lines[-2:])[-overlap_chars:].strip()
                    buf = [tail] if tail else []
                    buf_len = len(tail)
                else:
                    buf = []
                    buf_len = 0

            buf.append(blk)
            buf_len += len(blk) + 2

        if buf:
            joined = "\n\n".join(buf)
            header_tag = f"[Page {page_num}" + (f" | Section: {active_section}]" if active_section else "]")
            chunks.append(
                {
                    "page_number": page_num,
                    "chunk_index": chunk_idx,
                    "section_heading": active_section,
                    "text": f"{header_tag}\n{joined}",
                }
            )
            chunk_idx += 1

            # Carry cross-page prose overlap into the next page
            last_text = buf[-1]
            if overlap_chars > 0 and not last_text.lstrip().startswith("|"):
                prev_page_tail = last_text[-min(overlap_chars, 200):].strip()
                # Snap to word boundary
                if " " in prev_page_tail and len(last_text) > len(prev_page_tail):
                    prev_page_tail = prev_page_tail.split(" ", 1)[1].strip()
            else:
                prev_page_tail = ""

    return chunks
