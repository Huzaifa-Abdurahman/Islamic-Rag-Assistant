"""
ui/format_answer.py — Turn LLM markdown / box-drawing into clean HTML.
"""
from __future__ import annotations

import html
import re


_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_DIVIDER_RE = re.compile(r"^[━─═\-_]{4,}\s*$")
_CODE_FENCE_RE = re.compile(r"```[\w]*\n?|```")
_HEADING_RE = re.compile(
    r"^(?:\*\*)?(Hadith|Arabic(?: Text)?|Translation|Transliteration|"
    r"Source|Reference|Narrator|Occasion|Ruling from Retrieved Sources|"
    r"Supporting Evidence|Verse|Tafseer(?: \(Ibn Kathir\))?|English)"
    r"(?:\*\*)?\s*:?\s*$",
    re.IGNORECASE,
)


def _is_arabic_heavy(line: str) -> bool:
    chars = _ARABIC_RE.findall(line)
    return len(chars) >= 8


def _inline_md(text: str) -> str:
    """Escape HTML then apply light markdown (bold/italic)."""
    t = html.escape(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<em>\1</em>", t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    return t


def format_answer_html(raw: str) -> str:
    """Convert assistant answer text into polished HTML bubbles."""
    if not raw or not str(raw).strip():
        return ""

    text = str(raw).replace("\r\n", "\n").strip()
    text = _CODE_FENCE_RE.sub("", text)

    # Not-found soft box
    low = text.lower()
    if low.startswith("no ") or "not found in" in low[:120] or "not found" in low[:80]:
        return f'<div class="not-found-box">{_inline_md(text)}</div>'

    lines = text.split("\n")
    blocks: list[list[str]] = [[]]
    for line in lines:
        if _DIVIDER_RE.match(line.strip()) or re.match(r"^={5,}\s*$", line.strip()):
            if blocks[-1]:
                blocks.append([])
            continue
        blocks[-1].append(line)
    # Drop empty blocks
    blocks = [b for b in blocks if any(x.strip() for x in b)]

    parts = []
    for block in blocks:
        parts.append(_format_block(block))

    return "".join(parts) if parts else f"<p>{_inline_md(text)}</p>"


def _format_block(lines: list[str]) -> str:
    html_parts = ['<div class="ans-card">']
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        # Markdown ## / ### headings
        hm = re.match(r"^#{1,3}\s+(.+)$", stripped)
        if hm:
            html_parts.append(
                f'<div class="ans-label">{_inline_md(hm.group(1))}</div>'
            )
            i += 1
            continue

        # **Label:** value on same line
        same = re.match(r"^\*\*(.+?)\*\*\s*:\s*(.+)$", stripped)
        if same:
            label, val = same.group(1), same.group(2)
            if label.lower() in ("source", "reference", "ref", "grade", "narrator"):
                html_parts.append(
                    f'<div class="ref-line">'
                    f'<span class="ref-badge"><strong>{html.escape(label)}</strong>: '
                    f'{_inline_md(val)}</span></div>'
                )
            else:
                html_parts.append(
                    f'<div class="ans-label">{html.escape(label)}</div>'
                    f'<div class="ans-text">{_inline_md(val)}</div>'
                )
            i += 1
            continue

        # **Label:** alone, content follows
        if _HEADING_RE.match(stripped) or re.match(r"^\*\*.+\*\*\s*:?\s*$", stripped):
            label = re.sub(r"^\*\*|\*\*:?\s*$|:$", "", stripped).strip()
            i += 1
            body_lines = []
            while i < len(lines):
                nxt = lines[i].rstrip()
                ns = nxt.strip()
                if not ns:
                    if body_lines:
                        break
                    i += 1
                    continue
                if (
                    _HEADING_RE.match(ns)
                    or re.match(r"^\*\*.+\*\*\s*:?\s*$", ns)
                    or re.match(r"^\*\*.+\*\*\s*:.+", ns)
                    or _DIVIDER_RE.match(ns)
                ):
                    break
                body_lines.append(nxt)
                i += 1
            body = "\n".join(body_lines).strip()
            html_parts.append(_section(label, body))
            continue

        # Plain line(s)
        if _is_arabic_heavy(stripped):
            html_parts.append(
                f'<div class="arabic-text">{html.escape(stripped)}</div>'
            )
        else:
            html_parts.append(f'<div class="ans-text">{_inline_md(stripped)}</div>')
        i += 1

    html_parts.append("</div>")
    return "".join(html_parts)


def _section(label: str, body: str) -> str:
    lab = label.strip().lower()
    if not body:
        return f'<div class="ans-label">{html.escape(label)}</div>'

    if lab.startswith("arabic"):
        return (
            f'<div class="ans-label">{html.escape(label)}</div>'
            f'<div class="arabic-text">{html.escape(body)}</div>'
        )
    if lab.startswith("transliteration"):
        return (
            f'<div class="ans-label">{html.escape(label)}</div>'
            f'<div class="transliteration">{_inline_md(body)}</div>'
        )
    if lab in ("translation", "hadith", "english", "ruling from retrieved sources",
               "supporting evidence", "tafseer", "tafseer (ibn kathir)"):
        cls = "translation-text" if lab == "translation" else "ans-text"
        # Preserve paragraphs
        paras = [p.strip() for p in body.split("\n\n") if p.strip()]
        inner = "".join(
            f'<div class="{cls}">{_inline_md(p).replace(chr(10), "<br>")}</div>'
            for p in (paras or [body])
        )
        return f'<div class="ans-label">{html.escape(label)}</div>{inner}'

    if lab in ("source", "reference", "ref", "narrator", "occasion", "verse"):
        return (
            f'<div class="ref-line"><span class="ref-badge">'
            f'<strong>{html.escape(label)}</strong>: {_inline_md(body)}'
            f"</span></div>"
        )

    return (
        f'<div class="ans-label">{html.escape(label)}</div>'
        f'<div class="ans-text">{_inline_md(body).replace(chr(10), "<br>")}</div>'
    )


def escape_user_html(text: str) -> str:
    return html.escape(str(text or "")).replace("\n", "<br>")
