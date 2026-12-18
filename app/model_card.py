"""The model card in the application (O5: "model card in the interface"). DERM-29.

docs/model_card.md is the single source. GET /model-card renders it to HTML with the small subset of Markdown the
card uses (headings, paragraphs, bullet lists, pipe tables, bold, inline code, links), so the page and the
repository can never disagree. The page also says which model the server is running, and warns when that is not
the model the card describes (for example, the mock in development).
"""
from __future__ import annotations

import html
import re
from pathlib import Path

CARD_PATH = Path(__file__).resolve().parents[1] / "docs" / "model_card.md"
DESCRIBES = re.compile(r"Card describes model_version: `([^`]+)`")


def _inline(text: str) -> str:
    out = html.escape(text, quote=True)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", out)
    return re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r'<a href="\2" rel="noopener">\1</a>', out)


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def render_markdown(md: str) -> str:
    """Markdown subset -> HTML. Every piece of text is escaped before any tag is added."""
    lines, out, i = md.splitlines(), [], 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif m := re.match(r"^(#{1,4})\s+(.*)$", line):
            level = len(m.group(1))
            slug = re.sub(r"[^a-z0-9]+", "-", m.group(2).lower()).strip("-")
            out.append(f'<h{level} id="{slug}">{_inline(m.group(2))}</h{level}>')
            i += 1
        elif line.lstrip().startswith("|"):
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                rows.append(lines[i])
                i += 1
            head, body = rows[0], [r for r in rows[1:] if not re.match(r"^\s*\|[\s:|-]+\|\s*$", r)]
            out.append('<div class="table-wrap"><table><thead><tr>'
                       + "".join(f'<th scope="col">{_inline(c)}</th>' for c in _cells(head)) + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in _cells(r)) + "</tr>" for r in body)
                       + "</tbody></table></div>")
        elif re.match(r"^\s*- ", line):
            items = []
            while i < len(lines) and (re.match(r"^\s*- ", lines[i]) or (lines[i].startswith("  ") and lines[i].strip())):
                if re.match(r"^\s*- ", lines[i]):
                    items.append(lines[i].split("- ", 1)[1])
                else:
                    items[-1] += " " + lines[i].strip()
                i += 1
            out.append("<ul>" + "".join(f"<li>{_inline(t)}</li>" for t in items) + "</ul>")
        else:
            para = []
            while i < len(lines) and lines[i].strip() and not re.match(r"^(#{1,4}\s|\s*\||\s*- )", lines[i]):
                para.append(lines[i].strip())
                i += 1
            out.append(f"<p>{_inline(' '.join(para))}</p>")
    return "\n".join(out)


def card_page(served_model_version: str, card_path: Path = CARD_PATH) -> str:
    md = card_path.read_text(encoding="utf-8")
    m = DESCRIBES.search(md)
    describes = m.group(1) if m else None
    if describes == served_model_version:
        status = (f'<p class="mc-ok" role="status">This server is running <code>{html.escape(served_model_version)}</code>, '
                  "the model this card describes.</p>")
    else:
        status = (f'<p class="mc-warn" role="alert">This server is running <code>{html.escape(served_model_version)}</code>, '
                  f"but this card describes <code>{html.escape(describes or 'an unnamed model')}</code>. "
                  "The figures below do not apply to the running model.</p>")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>DermaScan model card</title>
  <link rel="stylesheet" href="/style.css">
</head>
<body>
  <header class="top">
    <div><p class="h1">DermaScan</p><p class="sub">Model card</p></div>
    <a href="/" class="nav">Back to the review screen</a>
  </header>
  <p class="banner" role="note">Decision support only, not a diagnosis. The clinician makes and owns every decision.</p>
  <main class="card mc">
    {status}
    {render_markdown(md)}
  </main>
</body>
</html>
"""
