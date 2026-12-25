"""Write REPORT.html and REPORT.pdf: the pilot's results page as one self-contained file that
opens offline, and the same page printed to a letter-size PDF.

The published page (claude.ai artifact 088ae88e-c553-49c5-a754-03e94eebcf3f) is a fragment for an
artifact runtime: data/page/index.html and app.js call `dash.data` / `dash.draw` and use the
runtime's CSS tokens and d3. This script inlines the same fragment, script and data tables
(data/page/*.json, written by make_page_data.py), the vendored d3 (data/page/d3.v7.9.0.min.js),
a stand-in for the two runtime calls and plain values for the tokens. The text and numbers are
the published page's; only fonts and colours follow the stand-in tokens.

    ~/Documents/py_venv/bin/python make_report_html.py      # -> REPORT.html, REPORT.pdf

The PDF is printed by headless Chrome from REPORT.html#print. In that mode the page opens every
collapsed section and draws its charts at the printed width (PRINT_WIDTH_PX: letter paper less two
0.5-inch margins), so they are not rescaled on paper.

Page 1 is the executive summary; the supporting sections (key, S1-S8) follow. The summary links to
every section. Chrome keeps each linked id as a named destination in the PDF, so a first print gives
each section's page range; the build writes "p. N" / "pp. N-M" into the summary's links (shown in
print only) and prints again, then checks that no section moved.
"""
import json
import os
import re
import shutil
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "data", "page")
D3 = "d3.v7.9.0.min.js"

TOKENS = """
:root { --color-fg: #1b1b1b; --color-fg-muted: #5f5f5f; --color-bg: #fff; --color-panel: #fafaf7;
  --color-border-line: #ddd; --color-ok: #2a7; --color-warn: #c90; --color-bad: #c33;
  --font-anthropic-sans: system-ui, -apple-system, "Segoe UI", sans-serif; --font-anthropic-serif: Georgia, serif;
  --cds-font-size-caption: 12px; --cds-font-size-body: 14px; --cds-font-size-heading: 18px; --cds-font-size-title: 28px;
  --cds-font-weight-medium: 600; --cds-gap-xs: 4px; --cds-gap-sm: 8px; --cds-gap-md: 12px; --cds-gap-lg: 16px;
  --cds-gap-xl: 24px; --cds-pad-xs: 4px; --cds-pad-sm: 8px; --cds-pad-md: 12px; --cds-pad-lg: 16px; --cds-pad-xl: 24px;
  --cds-radius: 8px; --cds-chart-muted: #b9b4a8; --cds-chart-grid: #eee; --cds-chart-axis: #ccc;
  --cds-chart-reference: #999; --cds-text-secondary: #5f5f5f; --cds-surface-popover: #fff;
  --cds-shadow-popover: 0 2px 8px rgba(0, 0, 0, .15); }
body { margin: 24px; background: var(--color-bg); font-size: var(--cds-font-size-body); }
.evu { margin: 0 auto; }
"""
# after the page's own <style> (same selectors, so the later rule wins)
PRINT_CSS = """
@media screen { .evu-pg { display: none; } }
@media print {
  @page { size: letter; margin: 0.5in;
    @bottom-left { content: "Ensemble vs union pilot, run 2026-12-17"; font: 8px system-ui, sans-serif; color: #888; }
    @bottom-right { content: "Page " counter(page) " of " counter(pages); font: 8px system-ui, sans-serif; color: #888; } }
  html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  .evu-fig, .evu-key, tr, li { break-inside: avoid; }
  .evu h2, .evu h3, .evu figcaption, .evu summary { break-after: avoid; }
  .evu-tablewrap { overflow: visible; }
  .evu table { font-size: 9px; width: 100%; min-width: 0; }
  .evu th, .evu td { white-space: normal; padding: 2px 4px; }
  .evu thead { display: table-header-group; }
  .evu details > summary { list-style: none; font-size: var(--cds-font-size-heading); }
  .evu details > summary::-webkit-details-marker { display: none; }
  /* page 1: the executive summary, on one page */
  #summary { break-after: page; gap: 7px; }
  #summary .evu-eyebrow { margin: 0; font-size: 9px; }
  #summary .evu-title { font-size: 20px; }
  #summary .evu-scope { font-size: 9.5px; }
  #summary .evu-bottom { padding: 5px 9px; font-size: 10.5px; line-height: 1.4; }
  .evu .evu-xt { font-size: 8.9px; }
  .evu .evu-xt th, .evu .evu-xt td { padding: 1.5px 3px; }
  .evu .evu-xt td.evu-see, .evu .evu-xt th:last-child { padding-left: 8px; }
  .evu .evu-xt td.evu-m { min-width: 0; }
  .evu .evu-xt td:not(.evu-m):not(.evu-span), .evu .evu-xt th:not(.evu-left) { white-space: nowrap; width: 1%; }
  .evu .evu-xt tr.evu-grp td { white-space: normal; width: auto; }
  #summary .evu-scope { max-width: none; }
  .evu-take h2 { font-size: 11px; }
  .evu-take ol { font-size: 10.2px; line-height: 1.38; }
  .evu-take li { margin: 0 0 2px; }
  .evu-caveat { font-size: 9.3px; line-height: 1.38; }
  .evu-ref { font-size: 9.3px; }
}
body.evu-print { margin: 0; }
"""
# the supporting sections, in page order; the summary must link to each
SI_IDS = ["key", "effects", "disagreement", "probability", "hard-calls", "overprediction",
          "communities", "units", "methods"]
PG_SPAN = re.compile(r'<span class="evu-pg" data-pg="([\w-]+)"></span>')
PRINT_WIDTH_PX = 720        # 8.5 in less 2 x 0.5 in, at 96 CSS px per inch
COLORS = ["#2a6fdb", "#d9622b", "#2f9e6e", "#8e5bd0"]


def main():
    data = {}
    for f in sorted(os.listdir(PAGE)):
        if f.endswith(".json"):
            data[f[:-5]] = json.load(open(os.path.join(PAGE, f)))["rows"]
    fragment = open(os.path.join(PAGE, "index.html")).read()
    fragment = fragment.replace('<script src="app.js"></script>', "")
    fragment = "\n".join(line for line in fragment.splitlines() if not line.startswith("<meta name=\"dash-"))
    check_links(fragment)
    out = os.path.join(HERE, "REPORT.html")
    pdf = os.path.join(HERE, "REPORT.pdf")
    # pass 1: find each section's pages; pass 2: print them in the summary and check nothing moved
    write_page(out, fragment, data)
    print_pdf(out, pdf)
    ranges = section_pages(pdf)
    write_page(out, PG_SPAN.sub(lambda m: f'<span class="evu-pg" data-pg="{m.group(1)}">'
                                          f'\u00a0{ranges[m.group(1)]}</span>', fragment), data)
    print_pdf(out, pdf)
    again = section_pages(pdf)
    if again != ranges:
        raise RuntimeError(f"sections moved between passes: {ranges} -> {again}")
    for sid in SI_IDS:
        print(f"  {sid}: {ranges[sid]}")


def check_links(fragment):
    """Every link in the summary resolves to an id, and every supporting section is linked from it."""
    summary = fragment[fragment.index('id="summary"'):fragment.index('id="key"')]
    targets = set(re.findall(r'href="#([\w-]+)"', summary))
    ids = set(re.findall(r'\bid="([\w-]+)"', fragment))
    if targets - ids:
        raise RuntimeError(f"summary links to missing ids: {sorted(targets - ids)}")
    if set(SI_IDS) - targets:
        raise RuntimeError(f"supporting sections the summary never cites: {sorted(set(SI_IDS) - targets)}")


def section_pages(pdf):
    """Page range of each supporting section, from the named destinations Chrome writes for links."""
    from pypdf import PdfReader
    r = PdfReader(pdf)
    top = float(r.pages[0].mediabox.top)
    start = {}
    for name, dest in r.named_destinations.items():
        start[name.lstrip("/")] = (r.get_destination_page_number(dest) + 1, float(dest.top or top))
    missing = [s for s in SI_IDS if s not in start]
    if missing:
        raise RuntimeError(f"no PDF destination for {missing}")
    last = len(r.pages)
    while last > 1 and not re.sub(r"Page \d+ of \d+|Ensemble vs union pilot, run [\d-]+", "",
                                   r.pages[last - 1].extract_text()).strip():
        last -= 1                                       # a trailing page with only the footer
    if start["key"][0] != 2:
        raise RuntimeError(f"the summary is not one page: the supporting information starts on p. {start['key'][0]}")
    ranges = {}
    for i, sid in enumerate(SI_IDS):
        first = start[sid][0]
        if i + 1 < len(SI_IDS):
            page, y = start[SI_IDS[i + 1]]
            end = page - 1 if y >= top - 12 else page     # the next section opens its page, or shares it
        else:
            end = last
        end = max(end, first)
        ranges[sid] = f"p.\u00a0{first}" if end == first else f"pp.\u00a0{first}\u2013{end}"
    return ranges


def write_page(out, fragment, data):
    app = open(os.path.join(PAGE, "app.js")).read()
    d3 = open(os.path.join(PAGE, D3)).read()
    data_js = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ensemble vs union community modeling pilot</title>
<style>{TOKENS}</style></head><body>
{fragment}
<style>{PRINT_CSS}</style>
<script>{d3}</script>
<script>
// stand-in for the artifact runtime: dash.data(name) gives a data table, dash.draw(name, fn) a renderer
window.EVU_DATA = {data_js};
window.dash = {{ colors: {json.dumps(COLORS)}, _draw: {{}},
  draw: function (name, fn) {{ this._draw[name] = fn; }},
  data: function (name) {{ return EVU_DATA[name] ? {{ status: 'ok', data: EVU_DATA[name] }} : {{ status: 'missing', data: [] }}; }} }};
</script>
<script>{app}</script>
<script>
(function () {{
  if (location.hash === '#print') {{
    // printing: no page margin of our own, every section open, charts drawn at the printed width
    document.body.classList.add('evu-print');
    document.querySelectorAll('details').forEach(function (d) {{ d.open = true; }});
  }}
  function drawAll() {{
    document.querySelectorAll('[data-draw]').forEach(function (el) {{
      var fn = dash._draw[el.getAttribute('data-draw')];
      if (fn) fn(el);
      el.classList.remove('dash-skeleton');
    }});
  }}
  drawAll();
  var t; window.addEventListener('resize', function () {{ clearTimeout(t); t = setTimeout(drawAll, 150); }});
}})();
</script>
</body></html>
"""
    with open(out, "w") as fh:
        fh.write(page)
    print(out, len(page), "bytes")


def print_pdf(html_path, pdf_path):
    """Print html_path#print to pdf_path with headless Chrome; raise unless the PDF has pages."""
    from pypdf import PdfReader
    chrome = next(filter(None, map(shutil.which, ("google-chrome", "chromium", "chromium-browser"))), None)
    if chrome is None:
        raise RuntimeError("no Chrome or Chromium binary found")
    with tempfile.TemporaryDirectory(prefix="evu_pdf_") as tmp:
        tmp_pdf = os.path.join(tmp, "report.pdf")
        cmd = [chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
               f"--user-data-dir={os.path.join(tmp, 'profile')}", f"--window-size={PRINT_WIDTH_PX},1000",
               "--virtual-time-budget=5000", f"--print-to-pdf={tmp_pdf}", "file://" + html_path + "#print"]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if res.returncode != 0 or not os.path.exists(tmp_pdf) or os.path.getsize(tmp_pdf) == 0:
            raise RuntimeError(f"Chrome failed (exit {res.returncode}): {res.stderr[-500:]}")
        pages = len(PdfReader(tmp_pdf).pages)
        if pages < 1:
            raise RuntimeError("the PDF has no pages")
        shutil.copyfile(tmp_pdf, pdf_path)
    print(pdf_path, pages, "pages")


if __name__ == "__main__":
    main()
