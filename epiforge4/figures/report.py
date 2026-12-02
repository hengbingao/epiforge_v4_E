"""Bundle every figure and table in the output directory into one
self-contained HTML report."""
import os
import re
import glob
import base64
import datetime

CSS = """
*{box-sizing:border-box}
body{margin:0;padding:0 0 60px;font:15px/1.6 -apple-system,BlinkMacSystemFont,
 "Segoe UI",Roboto,"Helvetica Neue",Arial,"Noto Sans CJK SC","PingFang SC",sans-serif;
 color:#1a202c;background:#f7fafc}
header{background:#1a365d;color:#fff;padding:26px 32px}
header h1{margin:0 0 6px;font-size:21px;font-weight:600}
header p{margin:0;font-size:13px;opacity:.8}
main{max-width:1180px;margin:0 auto;padding:0 20px}
nav{background:#fff;border:1px solid #e2e8f0;border-radius:8px;
 padding:14px 20px;margin:22px 0}
nav h2{margin:0 0 8px;font-size:13px;text-transform:uppercase;
 letter-spacing:.06em;color:#4a5568}
nav ol{margin:0;padding-left:20px;columns:2;font-size:14px}
nav a{color:#2b6cb0;text-decoration:none}
nav a:hover{text-decoration:underline}
section{background:#fff;border:1px solid #e2e8f0;border-radius:8px;
 padding:20px 24px;margin:0 0 22px}
section h2{margin:0 0 4px;font-size:17px;color:#1a365d}
section .sub{margin:0 0 14px;font-size:13px;color:#718096}
img{max-width:100%;height:auto;display:block;border:1px solid #edf2f7;
 border-radius:4px}
details{margin-top:14px}
summary{cursor:pointer;font-size:13.5px;color:#2b6cb0;user-select:none}
table{border-collapse:collapse;margin-top:10px;font-size:12.5px;width:100%}
th,td{border:1px solid #e2e8f0;padding:4px 9px;text-align:right;
 white-space:nowrap}
th{background:#edf2f7;font-weight:600;position:sticky;top:0}
td:first-child,th:first-child{text-align:left}
tbody tr:nth-child(even){background:#f9fafb}
.wrap{max-height:460px;overflow:auto;border-radius:4px}
pre{background:#1a202c;color:#e2e8f0;padding:14px 16px;border-radius:6px;
 overflow-x:auto;font-size:12px;line-height:1.5}
.note{font-size:12.5px;color:#718096;margin-top:10px}
footer{max-width:1180px;margin:0 auto;padding:16px 20px;font-size:12px;
 color:#a0aec0}
"""

# Figure title and one-line caption. Anything not listed falls back to the file name.
CAPTIONS = {
    "fig0_architecture": (
        "Model architecture",
        "Three training stages; BEP identity enters through FiLM modulation "
        "of every layer."),
    "fig1_performance_by_distance": (
        "Performance vs distance to the dCas9 site",
        "V4 against the gradient-boosted-tree baseline and the "
        "replicate-derived ceiling."),
    "fig2_performance_by_mark": ("Performance per mark", "Test chromosomes only."),
    "fig3_performance_by_bep": ("Performance per BEP", "Test chromosomes only."),
    "fig4_effect_vs_distance": (
        "Effect size vs distance",
        "Centred and uncentred labels shown side by side."),
    "fig5_mark_bep_heatmap": (
        "Mark x BEP effect matrix",
        "Uncentred labels: comparable across BEPs within a row, not between "
        "rows."),
    "fig6_bep_similarity": (
        "BEP similarity",
        "Centred effects. Centring imposes a structural offset of -1/(B-1); "
        "read relative, not absolute."),
    "fig7_predicted_vs_observed": ("Predicted vs observed", "By distance stratum."),
    "fig8_precision_recall": (
        "Precision-recall and ROC, peak layer",
        "Positives defined by |log2FC| thresholds; dotted = random baseline."),
    "fig9_per_mark": (
        "Per-mark performance by distance",
        "Top: auPRC. Bottom: Pearson r. Error bars = sd across BEPs."),
    "fig10_mark_contrib": (
        "Per-mark contribution to expression change",
        "Left: Shapley/LMG share across all expressed genes. Right: marginal "
        "r, restricted to genes where the mark is measured. "
        "Contribution ~ effect size x coverage."),
    "fig11_bep_mark": (
        "Mark-expression coupling per BEP",
        "Normalised by each BEP's own signal strength."),
    "fig12_gene_per_bep": (
        "Gene-layer performance per BEP",
        "Computed within BEP. Grey bars = that BEP's own replicate ceiling."),
    "fig13_gene_pr": (
        "Gene layer: precision-recall and ROC",
        "Pooled across BEPs. Dotted = random baseline."),
    "fig14_bep_mark_effect": (
        "Matched recruitment effect per BEP and mark",
        "Measurement only, no model. Near (<1 kb) vs far (>50 kb) peaks "
        "matched on mark x baseline signal x width x promoter x CpG; "
        "errors from a leave-one-chromosome-out jackknife. "
        "H3K27me3 is measured at only ~3% of sites, so its cells are "
        "underpowered."),
}


def _b64(path):
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode("ascii")


def _table(path, max_rows=400):
    rows = [l.rstrip("\n").split("\t")
            for l in open(path, encoding="utf-8", errors="replace")
            if l.strip()]
    if not rows:
        return ""
    head, body = rows[0], rows[1:]
    cut = len(body) > max_rows
    body = body[:max_rows]
    h = "<tr>" + "".join("<th>%s</th>" % c for c in head) + "</tr>"
    b = "".join("<tr>" + "".join("<td>%s</td>" % c for c in r) + "</tr>"
                for r in body)
    extra = ("<p class='note'>Showing first %d rows; see %s for the "
             "full table.</p>"
             % (max_rows, os.path.basename(path))) if cut else ""
    return ("<details><summary>Data table &mdash; %s (%d rows)</summary>"
            "<div class='wrap'><table><thead>%s</thead><tbody>%s</tbody>"
            "</table></div>%s</details>"
            % (os.path.basename(path), len(rows) - 1, h, b, extra))


def make_report(outdir, title="EpiForge V4 - results", extra_txt=()):
    pngs = sorted(glob.glob(os.path.join(outdir, "*.png")),
                  key=lambda p: [int(t) if t.isdigit() else t
                                 for t in re.split(r"(\d+)",
                                                   os.path.basename(p))])
    if not pngs:
        raise FileNotFoundError("no figures in " + outdir)

    toc, secs = [], []
    for i, p in enumerate(pngs):
        stem = os.path.splitext(os.path.basename(p))[0]
        name, sub = CAPTIONS.get(stem, (stem, ""))
        aid = "f%d" % i
        toc.append("<li><a href='#%s'>%s</a></li>" % (aid, name))
        tsv = os.path.join(outdir, stem + ".tsv")
        pdf = os.path.join(outdir, stem + ".pdf")
        links = []
        if os.path.exists(pdf):
            links.append("<a href='%s'>PDF</a>" % os.path.basename(pdf))
        if os.path.exists(tsv):
            links.append("<a href='%s'>TSV</a>" % os.path.basename(tsv))
        secs.append(
            "<section id='%s'><h2>%s</h2><p class='sub'>%s%s</p>"
            "<img src='data:image/png;base64,%s' alt='%s'>%s</section>"
            % (aid, name, sub,
               (" &middot; " + " &middot; ".join(links)) if links else "",
               _b64(p), stem,
               _table(tsv) if os.path.exists(tsv) else ""))

    for i, t in enumerate(extra_txt):
        if not os.path.exists(t):
            continue
        aid = "t%d" % i
        nm = os.path.basename(t)
        toc.append("<li><a href='#%s'>%s</a></li>" % (aid, nm))
        body = open(t, encoding="utf-8", errors="replace").read()
        body = (body.replace("&", "&amp;").replace("<", "&lt;")
                    .replace(">", "&gt;"))
        secs.append("<section id='%s'><h2>%s</h2><pre>%s</pre></section>"
                    % (aid, nm, body))

    when = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    html = ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<title>%s</title><style>%s</style></head><body>"
            "<header><h1>%s</h1><p>Generated %s &middot; %d figures "
            "&middot; %s</p></header>"
            "<main><nav><h2>Contents</h2><ol>%s</ol></nav>%s</main>"
            "<footer>Images are embedded, so this file can be copied and "
            "opened on its own. PDF / TSV links need the original files in "
            "the same directory.</footer></body></html>"
            % (title, CSS, title, when, len(pngs), outdir,
               "".join(toc), "".join(secs)))

    path = os.path.join(outdir, "index.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    mb = os.path.getsize(path) / 1e6
    print("[report] wrote %s  (%d figs, %.1f MB)" % (path, len(pngs), mb))
    return path
