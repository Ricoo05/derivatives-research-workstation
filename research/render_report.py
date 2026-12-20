"""Render the report's Markdown source with local browser print."""
import base64
import os
from pathlib import Path
from markdown_it import MarkdownIt
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent / "reports"
STYLE = """
body { color: #182737; font: 11pt/1.46 Georgia, serif; margin: 0; }
h1,h2,h3,header,table { font-family: Arial, sans-serif; }
h1 { font-size: 30pt; margin: 10pt 0 0; color: #163751; }
h2 { font-size: 17pt; line-height: 1.21; margin: 4pt 0 15pt; }
h3 { color: #16586b; font-size: 12pt; margin: 13pt 0 4pt; }
p,ol { margin: 0 0 8pt; }
a { color: #16586b; text-decoration: none; }
ol { padding-left: 23pt; }
li { padding: 2pt 0; }
blockquote { border-left: 2px solid #378899; margin: 10pt 0; padding-left: 12pt; }
section + section { break-before: page; }
img { width: 100%; height: auto; display: block; }
table { width: 100%; font-size: 9pt; border-collapse: collapse; }
td,th { padding: 4pt 7pt; border-bottom: 1px solid #c8d7de; text-align: left; }
th { background: #e9f1f4; }
"""

def main():
    renderer=MarkdownIt("commonmark",{"breaks":True}).enable("table")
    source=(ROOT/"derivatives-workstation.md").read_text(encoding="utf-8")
    sections=[renderer.render(fragment) for fragment in source.split("<!-- page -->")]
    body="".join(f"<section>{section}</section>" for section in sections)
    for image in (ROOT/"figures").glob("*.png"):
        inline=base64.b64encode(image.read_bytes()).decode("ascii")
        body=body.replace(f'src="figures/{image.name}"',f'src="data:image/png;base64,{inline}"')
    html=f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Derivatives Research Workstation research report</title><style>{STYLE}</style>{body}</html>'
    with sync_playwright() as playwright:
        browser=playwright.chromium.launch(channel=os.environ.get("DERIVWS_BROWSER_CHANNEL"))
        page=browser.new_page()
        page.set_content(html)
        page.pdf(path=ROOT/"derivatives-workstation.pdf",format="A4",print_background=True,display_header_footer=True,
                 header_template="<span></span>",
                 footer_template='<div style="width:100%;padding:0 18mm;color:#536979;font:9px Arial;display:flex;justify-content:space-between"><span>DERIVATIVES RESEARCH WORKSTATION · RESEARCH</span><span class="pageNumber"></span></div>',
                 margin=dict(top="15mm",bottom="17mm",left="18mm",right="18mm"))
        browser.close()

if __name__=="__main__":
    main()
