"""Turning Markdown into the web pages the bot links to.

Saved pages are static files, so a change here affects only future pages.
"""

from __future__ import annotations

import html
import re
from typing import TYPE_CHECKING

import markdown
import nh3
from pygments.formatters import HtmlFormatter

if TYPE_CHECKING:
    from collections.abc import Sequence

# Pre-generated Pygments CSS for a light syntax theme (constant across calls).
# Light to match the reading-friendly page background; "friendly" is soft on the
# eyes while keeping good token contrast on an off-white code block.
_PYGMENTS_CSS = HtmlFormatter(style="friendly").get_style_defs(".highlight")

# Head/CSS blocks for generated HTML pages. Two themes: the storybook parchment
# for @story pages and a plain readable default for answers and code pastes.
# Saved pages are baked static files — a theme change only affects future pages.

_STORYBOOK_FONTS_HEAD = """\
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Cinzel+Decorative:wght@700;900&family=Playfair+Display:ital,wght@0,600;0,800;1,600&family=EB+Garamond:ital,wght@0,400;0,500;1,400;1,500&display=swap">"""

_STORYBOOK_CSS = r"""
:root {
  --ink: #3a2c1c; --ink-soft: #5c4a35; --accent: #8a2b2b; --gold: #9a7b3f;
  --parchment: #f4e8cf; --parchment-deep: #ecdcb8; --desk: #271d15;
}
* { box-sizing: border-box; }
html {
  background: var(--desk);
  background-image:
    radial-gradient(ellipse at 50% 18%, rgba(120,90,55,0.45), transparent 60%),
    radial-gradient(ellipse at 50% 120%, rgba(0,0,0,0.55), transparent 70%);
  min-height: 100%;
}
body {
  max-width: 720px; margin: 44px auto; padding: 60px 64px;
  background-color: var(--parchment);
  background-image:
    radial-gradient(ellipse at 50% 0%, rgba(255,250,235,0.55), transparent 55%),
    url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='160' height='160'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='2'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='0.05'/%3E%3C/svg%3E");
  color: var(--ink);
  font-family: 'EB Garamond', Georgia, 'Times New Roman', serif;
  font-size: 1.24rem; line-height: 1.78; text-align: justify; hyphens: auto;
  text-rendering: optimizeLegibility; font-feature-settings: "liga", "kern";
  border: 1px solid rgba(122,45,45,0.35);
  box-shadow:
    0 0 0 7px var(--parchment), 0 0 0 9px rgba(154,123,63,0.55),
    0 26px 60px rgba(0,0,0,0.55), inset 0 0 130px rgba(120,80,40,0.18);
  animation: pageIn 0.8s ease both;
}
@keyframes pageIn { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
::selection { background: rgba(154,123,63,0.32); }
p { margin: 1em 0; }
body > p:first-of-type::first-letter {
  font-family: 'Cinzel Decorative', serif; font-weight: 700;
  font-size: 4.4rem; line-height: 0.74; float: left;
  margin: 0.06em 0.1em -0.04em 0; color: var(--accent);
  text-shadow: 1px 1px 0 rgba(154,123,63,0.45);
}
strong { color: var(--accent); font-weight: 600; }
em { font-style: italic; }
a { color: var(--accent); text-decoration: underline; text-decoration-color: rgba(154,123,63,0.6); text-underline-offset: 2px; }
h1, h2, h3, h4 { color: var(--ink); line-height: 1.25; margin-top: 1.6em; }
h1 {
  font-family: 'Cinzel Decorative', serif; font-weight: 900;
  font-size: 2.5rem; text-align: center; letter-spacing: 0.5px;
  margin: 0.1em 0 0.2em;
}
h1::after { content: "\2766"; display: block; text-align: center; color: var(--gold); font-size: 1.1rem; margin-top: 0.35em; }
h2, h3, h4 { font-family: 'Playfair Display', Georgia, serif; }
h2 { font-size: 1.7rem; font-weight: 800; border-bottom: 1px solid rgba(154,123,63,0.4); padding-bottom: 0.18em; }
h3 { font-size: 1.4rem; }
hr { border: 0; margin: 2.4em 0; text-align: center; }
hr::before { content: "\2766 \2059 \2766"; color: var(--gold); letter-spacing: 0.45em; font-size: 1rem; }
blockquote {
  margin: 1.3em 0; padding: 0.2em 1.2em; font-style: italic;
  color: var(--ink-soft); border-left: 3px solid var(--gold);
  background: rgba(154,123,63,0.08);
}
ul, ol { margin: 1em 0; padding-left: 2em; }
li { margin: 0.3em 0; }
li::marker { color: var(--gold); }
img { display: block; max-width: 100%; height: auto; margin: 1.6em auto; border: 1px solid rgba(154,123,63,0.55); border-radius: 4px; box-shadow: 0 6px 22px rgba(0,0,0,0.30); }
img + em { display: block; text-align: center; color: var(--ink-soft); font-size: 0.95rem; margin-top: -0.8em; }
pre {
  padding: 18px 20px; overflow-x: auto; margin: 1.4em 0;
  background: var(--parchment-deep); border: 1px solid rgba(154,123,63,0.5);
  border-radius: 3px; box-shadow: inset 0 1px 5px rgba(90,60,30,0.2);
  text-align: left; hyphens: none;
}
code { font-family: 'SF Mono', 'Fira Code', Consolas, 'Liberation Mono', monospace; font-size: 0.92em; }
p > code, li > code { background: rgba(154,123,63,0.16); border: 1px solid rgba(154,123,63,0.3); color: var(--accent); padding: 1px 5px; border-radius: 4px; }
.highlight { border-radius: 3px; padding: 0; box-shadow: inset 0 1px 5px rgba(90,60,30,0.2); }
.highlight pre { margin: 0; padding: 18px 20px; background: transparent; border: 0; box-shadow: none; }
/* Storybook overrides: warm code panels instead of the Pygments default gray.
   !important so this wins over the generated Pygments rules appended later. */
pre, .highlight { background: var(--parchment-deep) !important; }
"""

_PLAIN_CSS = r"""
:root {
  --ink: #1f2328; --ink-soft: #59636e; --accent: #0a5bb5;
  --paper: #ffffff; --panel: #f6f8fa; --line: #d1d9e0;
}
* { box-sizing: border-box; }
body {
  max-width: 860px; margin: 40px auto; padding: 0 24px 48px;
  background: var(--paper); color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;
  font-size: 1rem; line-height: 1.6;
}
p { margin: 1em 0; }
a { color: var(--accent); }
h1, h2, h3, h4 { line-height: 1.25; margin-top: 1.6em; }
h1 { font-size: 1.7rem; border-bottom: 1px solid var(--line); padding-bottom: 0.3em; }
h2 { font-size: 1.4rem; border-bottom: 1px solid var(--line); padding-bottom: 0.25em; }
h3 { font-size: 1.15rem; }
hr { border: 0; border-top: 1px solid var(--line); margin: 2em 0; }
blockquote { margin: 1.3em 0; padding: 0.2em 1.2em; color: var(--ink-soft); border-left: 4px solid var(--line); }
ul, ol { margin: 1em 0; padding-left: 2em; }
li { margin: 0.3em 0; }
table { border-collapse: collapse; margin: 1.2em 0; }
th, td { border: 1px solid var(--line); padding: 6px 13px; }
img { display: block; max-width: 100%; height: auto; margin: 1.6em auto; border-radius: 6px; }
pre {
  padding: 16px; overflow-x: auto; margin: 1.4em 0;
  background: var(--panel); border: 1px solid var(--line); border-radius: 6px;
}
code { font-family: ui-monospace, 'SF Mono', 'Fira Code', Consolas, 'Liberation Mono', monospace; font-size: 0.9em; }
p > code, li > code { background: var(--panel); border: 1px solid var(--line); padding: 1px 5px; border-radius: 4px; }
.highlight { border: 1px solid var(--line); border-radius: 6px; margin: 1.4em 0; }
.highlight pre { margin: 0; border: 0; }
"""

# KaTeX math rendering — answer pages only; story pages don't need it and
# skip the three CDN fetches.
_KATEX_HEAD = """\
<!-- KaTeX CSS -->
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.21/dist/katex.min.css" integrity="sha384-zh0CIslj+VczCZtlzBcjt5ppRcsAmDnRem7ESsYwWwg3m/OaJ2l4x7YBZl9Kxxib" crossorigin="anonymous">"""

_KATEX_BODY = r"""
<!-- KaTeX JS + auto-render -->
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.21/dist/katex.min.js" integrity="sha384-Rma6DA2IPUwhNxmrB/7S3Tno0YY7sFu9WSYMCuulLhIqYSGZ2gKCJWIqhBWqMQfh" crossorigin="anonymous"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.21/dist/contrib/auto-render.min.js" integrity="sha384-hCXGrW6PitJEwbkoStFjeJxv+fSOOQKOPbJxSfM6G5sWZjAyWhXiTIIAmQqnlLlh" crossorigin="anonymous"
    onload="renderMathInElement(document.body, {
        delimiters: [
            {left: '$$', right: '$$', display: true},
            {left: '\\[', right: '\\]', display: true},
            {left: '$', right: '$', display: false},
            {left: '\\(', right: '\\)', display: false}
        ]
    });"></script>"""


def render_page(content: str, *, title: str, style: str, image_bases: Sequence[str]) -> str:
    """Markdown to a complete page. ``style`` is ``"answer"`` or ``"story"``."""
    # The title may come from a model, so it must not be able to close the tag.
    safe_title = html.escape(" ".join(title.split())[:120] or "Answer", quote=True)

    # Protect LaTeX delimiters from markdown escaping
    # Markdown treats \[ as escaped [, stripping the backslash
    protected = content.replace("\\[", "\x00DISPLAY_OPEN\x00")
    protected = protected.replace("\\]", "\x00DISPLAY_CLOSE\x00")
    protected = protected.replace("\\(", "\x00INLINE_OPEN\x00")
    protected = protected.replace("\\)", "\x00INLINE_CLOSE\x00")

    # Convert markdown to HTML with syntax highlighting. guess_lang off:
    # fenced blocks still highlight via their language tag, but plain text
    # and unfenced blocks no longer get speculatively (mis)colourized.
    md = markdown.Markdown(
        extensions=[
            "fenced_code",
            "codehilite",
        ],
        extension_configs={
            "codehilite": {
                "css_class": "highlight",
                "guess_lang": False,
                "use_pygments": True,
            }
        },
    )
    rendered = md.convert(protected)

    # Restore LaTeX delimiters
    rendered = rendered.replace("\x00DISPLAY_OPEN\x00", "\\[")
    rendered = rendered.replace("\x00DISPLAY_CLOSE\x00", "\\]")
    rendered = rendered.replace("\x00INLINE_OPEN\x00", "\\(")
    rendered = rendered.replace("\x00INLINE_CLOSE\x00", "\\)")

    rendered = sanitize_html(rendered)
    rendered = keep_own_images(rendered, image_bases)

    # Theme selection: storybook parchment for @story pages, plain readable
    # theme elsewhere. KaTeX only on answer pages (math never appears in
    # stories); Google Fonts only on story pages.
    if style == "story":
        fonts_head = "\n<!-- Storybook typography -->\n" + _STORYBOOK_FONTS_HEAD
        page_css = _STORYBOOK_CSS
    else:
        fonts_head = ""
        page_css = _PLAIN_CSS
    katex_head = "\n" + _KATEX_HEAD if style == "answer" else ""
    katex_body = _KATEX_BODY if style == "answer" else ""

    # Pastebin-style HTML with syntax highlighting
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe_title}</title>{fonts_head}
<style>
{page_css}
{_PYGMENTS_CSS}
</style>{katex_head}
</head>
<body>
{rendered}{katex_body}
</body>
</html>"""


def title_from_markdown(content: str | None, *, fallback: str = "Answer") -> str:
    """Derive a useful page title from Markdown content, deterministically.

    Prefers the first ATX heading (e.g. ``# versedump #chan``); otherwise the
    first non-empty line, stripped of Markdown emphasis. No LLM call, so it is
    safe on background/deferred paths. Callers that already have an LLM summary
    should pass it as ``title`` instead.
    """
    for raw in (content or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        heading = re.match(r"^#{1,6}\s+(.*)$", line)
        if heading:
            line = heading.group(1)
        # A <title> is plain text: drop any inline HTML/Markdown markup so the
        # tag can't be polluted with raw tags or stray syntax.
        line = re.sub(r"<[^>]*>", " ", line)
        line = " ".join(line.strip("`*_# ").split())
        if line:
            return line[:120]
    return fallback


def sanitize_html(html: str) -> str:
    """Keep the tags a page needs and drop everything else, scripts included."""
    return nh3.clean(
        html,
        tags={
            "p",
            "br",
            "hr",
            "div",
            "span",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "ul",
            "ol",
            "li",
            "pre",
            "code",
            "strong",
            "em",
            "b",
            "i",
            "u",
            "s",
            "del",
            "ins",
            "a",
            "table",
            "thead",
            "tbody",
            "tr",
            "th",
            "td",
            "blockquote",
            "img",
        },
        attributes={
            "a": {"href", "title"},
            "code": {"class"},
            "pre": {"class"},
            "span": {"class"},
            "div": {"class"},
            "td": {"align"},
            "th": {"align"},
            "img": {"src", "alt", "title"},
        },
        url_schemes={"http", "https", "mailto"},
    )


def keep_own_images(html: str, bases: Sequence[str]) -> str:
    """Drop every <img> that is neither a bare filename nor under ``bases``.

    An image hosted elsewhere is a tracking pixel waiting for a reader. A
    storybook's own pictures are bare filenames beside the page, or absolute
    links to the network's file host.
    """

    def _ok(src: str) -> bool:
        s = src.strip()
        if "://" in s or s.startswith("//"):
            return any(s.startswith(base) for base in bases)
        if s.startswith("/"):
            return False
        return "/" not in s.split("?", 1)[0]

    def _sub(m):
        tag = m.group(0)
        src_m = re.search(r'src\s*=\s*"([^"]*)"', tag)
        return tag if (src_m and _ok(src_m.group(1))) else ""

    return re.sub(r"<img\b[^>]*>", _sub, html)


def strip_images(story_markdown: str) -> str:
    """Remove model-echoed raw image syntax so only server-placed markers
    (re-inserted from validated structured fields) are honored."""
    return re.sub(r"!\[[^\]]*\]\([^)]*\)", "", story_markdown)


def embed_illustrations(
    story_markdown: str, illos: dict[int, tuple[str, str]]
) -> tuple[str, set[int]]:
    """Replace [[illustration:N]] with ![caption](url) + emphasised caption.

    Single regex pass (no 1-vs-11 substring collision). First marker per id
    wins; later duplicates and orphan markers are removed. Returns
    (markdown, used_ids).
    """
    used: set[int] = set()

    def repl(m: re.Match[str]) -> str:
        n = int(m.group(1))
        if n in illos and n not in used:
            used.add(n)
            caption, url = illos[n]
            return f"![{caption}]({url})\n\n*{caption}*"
        return ""

    out = re.sub(r"\[\[illustration:(\d+)\]\]", repl, story_markdown)
    return out, used
