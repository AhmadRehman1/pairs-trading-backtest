"""
Build the PDF research notes in docs/ from their Markdown sources.

    python docs/build_note.py

Needs pandoc (https://pandoc.org) and Playwright with Chromium
(pip install playwright && playwright install chromium). The Markdown file is the
source of truth and reads fine on GitHub without building.
"""

import subprocess
from pathlib import Path

DOCS = Path(__file__).resolve().parent
NOTES = ["paper", "research_note", "research_note_study2", "research_note_study3"]

CSS = """
@page { size: A4; margin: 16mm 17mm 16mm 17mm; }
body { font-family: "Source Serif 4", "Georgia", serif; font-size: 9.6pt; line-height: 1.38;
       color: #191919; max-width: none; margin: 0; }
h1 { font-size: 16pt; margin: 0 0 2pt 0; line-height: 1.2; }
h2 { font-size: 11pt; margin: 11pt 0 3pt 0; border-bottom: 0.6pt solid #ccc; padding-bottom: 1pt; }
h3 { font-size: 10pt; margin: 8pt 0 2pt 0; }
h2, h3 { break-after: avoid; }
p { margin: 0 0 5pt 0; text-align: justify; hyphens: auto; }
.byline { color: #666; font-size: 9pt; margin-bottom: 6pt; }
.abstract { background: #f5f7fa; padding: 6pt 9pt; border-left: 2.5pt solid #257de0;
            margin: 4pt 0 8pt 0; }
table { border-collapse: collapse; font-size: 8pt; margin: 3pt auto 4pt auto; width: auto;
        font-family: "Inter", "Helvetica Neue", Arial, sans-serif; break-inside: avoid; }
td { white-space: nowrap; }
td:last-child { white-space: normal; }
th, td { padding: 1.1pt 6pt; text-align: right; border-bottom: 0.4pt solid #e2e2e2; }
th { border-bottom: 0.9pt solid #666; font-weight: 600; }
td:first-child, th:first-child { text-align: left; }
.cap { font-size: 8.2pt; color: #555; text-align: left; margin: 1pt 0 7pt 0; }
.figrow { display: flex; gap: 10pt; align-items: flex-start; justify-content: center;
          margin: 4pt 0 0 0; break-inside: avoid; }
.figrow img { width: 100%; }
.figrow > div { flex: 1; }
img.full { width: 70%; display: block; margin: 4pt auto 0 auto; }
ul, ol { margin: 0 0 5pt 0; padding-left: 15pt; }
li { margin-bottom: 1.5pt; }
code { font-size: 8.6pt; }
.refs p { font-size: 8.4pt; padding-left: 12pt; text-indent: -12pt; margin-bottom: 2pt; text-align: left; }
.keep { break-inside: avoid; }
"""


def main():
    for name in NOTES:
        build(DOCS / f"{name}.md", DOCS / f"{name}.html", DOCS / f"{name}.pdf")


def build(SRC, HTML, PDF):
    (DOCS / "note.css").write_text(CSS)
    subprocess.run(["pandoc", str(SRC), "-o", str(HTML), "--standalone",
                    "--css", "note.css", "--embed-resources",
                    "--metadata", "pagetitle=Research note", "--columns=400",
                    "--resource-path", str(DOCS)], check=True, cwd=DOCS)
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception:
            # Fall back to a system-wide Chromium if Playwright's own isn't installed.
            import os
            b = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH", "/opt/pw-browsers/chromium"))
        page = b.new_page()
        page.goto(HTML.as_uri())
        page.pdf(path=str(PDF), format="A4", print_background=True,
                 margin={"top": "16mm", "bottom": "16mm", "left": "17mm", "right": "17mm"},
                 display_header_footer=True, header_template="<span></span>",
                 footer_template='<div style="font-size:7pt;color:#888;width:100%;text-align:center">'
                                 '<span class="pageNumber"></span> / <span class="totalPages"></span></div>')
        b.close()
    (DOCS / "note.css").unlink()
    HTML.unlink()
    print("Wrote", PDF)


if __name__ == "__main__":
    main()
