"""Render report/REPORT.md to report/REPORT.pdf (Markdown -> HTML -> headless Chrome)."""

import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
md = (ROOT / "report/REPORT.md").read_text()
body = markdown.markdown(md, extensions=["tables", "fenced_code", "sane_lists"])
css = """
@page { size: Letter; margin: 0.8in 0.75in; }
body { font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; font-size: 10.5pt;
       line-height: 1.45; color: #191919; }
h1 { font-size: 20pt; margin: 0 0 4pt; }
h2 { font-size: 14pt; margin-top: 18pt; border-bottom: 1px solid #ddd; padding-bottom: 3pt; }
h3 { font-size: 12pt; margin-top: 14pt; }
h2, h3 { break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0; font-size: 9pt; break-inside: avoid; }
th, td { border: 1px solid #ccc; padding: 3pt 5pt; text-align: left; vertical-align: top; }
th { background: #f3f3f3; }
img { max-width: 92%; display: block; margin: 8pt auto; break-inside: avoid; }
code { font-family: Menlo, monospace; font-size: 8.8pt; background: #f5f5f5; padding: 0 2px; }
pre { background: #f5f5f5; padding: 6pt; font-size: 8.5pt; white-space: pre-wrap; }
a { color: #1a5fb4; text-decoration: none; }
"""
html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{body}</body></html>"
out_html = ROOT / "report/REPORT.html"
out_html.write_text(html)
chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={ROOT / 'report/REPORT.pdf'}", out_html.as_uri()],
               check=True, capture_output=True)
out_html.unlink()
print(ROOT / "report/REPORT.pdf")
