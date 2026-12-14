"""
Poster draft (A1 portrait, KU Leuven Group T course template sections) + its figures.

    python poster/make_poster.py

Writes poster/figures/*.png (300 dpi) and poster/poster_draft.pptx (editable in PowerPoint).
With PowerPoint installed (Windows) it also exports poster/poster_draft.pdf and poster/preview.png.

All numbers are read from poster/numbers/comparison_*.csv (written by 08_evaluate.py): SmallCNN
(lr 3e-4, seed 0) and pretrained AST (lr 1e-5, seed 42), both trained on the RTX 5060 PC.
"""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from PIL import ImageFont  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.util import Emu, Inches, Pt  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"

# --- results: {model: {protocol: row of the test split (unseen generator + human music)}}
MODELS = {"CNN": "comparison_small_cnn_lr3e-4_seed0.csv", "AST": "comparison_ast_rtx5060.csv"}
GENS = [("mustango", "Mustango"), ("audioldm2", "AudioLDM2"), ("musicldm", "MusicLDM"),
        ("stable_audio_open", "Stable Audio Open"), ("MusicGen_medium", "MusicGen")]


def load_results():
    res = {}
    for m, f in MODELS.items():
        with open(HERE / "numbers" / f, encoding="utf-8") as fh:
            res[m] = {r["protocol"].replace("gen_heldout__", ""): r for r in csv.DictReader(fh)
                      if r["split"] == "test"}
        assert set(res[m]) == {"in_domain"} | {g for g, _ in GENS}, (m, sorted(res[m]))
    return res


RES = load_results()


def val(model, protocol, col):
    return float(RES[model][protocol][col])


def mean_unseen(model, col):
    return sum(val(model, g, col) for g, _ in GENS) / len(GENS)


# --- style (template colours; Okabe-Ito pair for the data, colour-blind safe) ---
TEAL, NAVY, LIGHTBLUE = "1F8FB0", "00407A", "52BDEC"
BG, INK, MUTED, PANEL = "E3ECF3", "2E4A5C", "5B7080", "FFFFFF"
C_MODEL = {"CNN": "#D55E00", "AST": "#0072B2"}
C_TRAIN = "#D3E0E9"  # protocol figure: in training (unseen = NAVY)
FONT = "Arial"
ARIAL = {False: "C:/Windows/Fonts/arial.ttf", True: "C:/Windows/Fonts/arialbd.ttf"}


def rgb(h):
    return RGBColor.from_string(h)


# =============================================================================== figures
plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "none", "axes.edgecolor": "#" + MUTED,
                     "axes.labelcolor": "#" + INK, "xtick.color": "#" + INK, "ytick.color": "#" + INK,
                     "text.color": "#" + INK})


def fig_eer():
    """Grouped horizontal bars: EER of both models per held-out generator, in-domain on top."""
    rows = [("in_domain", "None (in-domain)")] + GENS
    fig, ax = plt.subplots(figsize=(9.1, 5.2))
    h = 0.36
    ys = [0.0] + [i + 1.35 for i in range(len(GENS))]  # gap between in-domain and the unseen rows
    for y, (key, _) in zip(ys, rows):
        for m, off in (("CNN", -h / 2 - 0.02), ("AST", h / 2 + 0.02)):
            e = 100 * val(m, key, "EER")
            lo, hi = (100 * v for v in json.loads(RES[m][key]["EER_ci95"]))
            ax.barh(y + off, e, h, color=C_MODEL[m], lw=0)
            ax.plot([lo, hi], [y + off] * 2, color="#" + INK, lw=2, solid_capstyle="butt")
            ax.text(hi + 0.45, y + off, f"{e:.1f}%", va="center", fontsize=17, fontweight="bold")
    ax.axhline(0.68, color="#" + MUTED, lw=1.5, ls=(0, (4, 3)))
    ax.set_yticks(ys, [n for _, n in rows], fontsize=17)
    ax.set_ylim(ys[-1] + 0.55, -0.55)
    ax.set_ylabel("Generator left out of training", fontsize=17)
    ax.set_xlabel("Equal error rate (%), lower is better", fontsize=17)
    ax.set_xlim(0, 30)
    ax.tick_params(axis="x", labelsize=15)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#C9D6E0", lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=C_MODEL["CNN"], label="SmallCNN"),
                        Patch(color=C_MODEL["AST"], label="AST (pretrained Transformer)")],
               fontsize=17, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "eer_per_generator.png", dpi=300, facecolor="white")
    plt.close(fig)


def _box(ax, x, y, w, h, text, fc, tc="white", fs=17, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.3)


def _arrow(ax, x0, x1, y):
    ax.annotate("", (x1, y), (x0, y), arrowprops=dict(arrowstyle="-|>", lw=2.5, color="#" + INK,
                                                      mutation_scale=22))


def fig_pipeline():
    """Shared preprocessing, then one branch per model."""
    fig, ax = plt.subplots(figsize=(9.1, 2.6))
    ax.set_xlim(0, 9.1)
    ax.set_ylim(0, 2.6)
    ax.axis("off")
    _box(ax, 0.0, 0.6, 1.25, 1.4, "10 s\naudio", "#" + MUTED, fs=19, bold=True)
    _box(ax, 1.75, 0.6, 1.45, 1.4, "unify\nformat", "#" + TEAL, fs=19, bold=True)
    _arrow(ax, 1.28, 1.72, 1.3)
    for y, feat, model, c in ((1.36, "log-STFT\n513 x 501", "SmallCNN\n98k parameters", C_MODEL["CNN"]),
                              (0.04, "log-mel\n128 x 998", "AST [4]\n86M parameters", C_MODEL["AST"])):
        _box(ax, 3.95, y, 1.95, 1.2, feat, "#" + TEAL, fs=18, bold=True)
        _box(ax, 6.4, y, 2.7, 1.2, model, c, fs=18, bold=True)
        ax.annotate("", (3.92, y + 0.6), (3.23, 1.3), arrowprops=dict(arrowstyle="-|>", lw=2.5, color="#" + INK,
                                                                     mutation_scale=22))
        _arrow(ax, 5.93, 6.37, y + 0.6)
    fig.savefig(FIG / "pipeline.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def fig_protocol():
    """Training vs held-out generators: the in-domain row and one example of the 5 held-out splits."""
    gens = ["Music-\nGen", "Audio-\nLDM2", "Music-\nLDM", "Mus-\ntango", "Stable\nAudio", "Human\nmusic"]
    rows = ["In-domain", "1 of 5 held-out splits"]
    fig, ax = plt.subplots(figsize=(9.1, 1.75))
    for r, label in enumerate(rows):
        y = 1 - r
        ax.text(-0.1, y + 0.5, label, ha="right", va="center", fontsize=16)
        for c in range(len(gens)):
            unseen = r == 1 and c == 0
            ax.add_patch(Rectangle((c + 0.04, y + 0.05), 0.92, 0.9, lw=0,
                                   color="#" + NAVY if unseen else "#E6E9EC" if c == 5 else C_TRAIN))
            ax.text(c + 0.5, y + 0.5, "unseen" if unseen else "train", ha="center", va="center", fontsize=14,
                    color="white" if unseen else "#" + INK, fontweight="bold" if unseen else "normal")
    for c, g in enumerate(gens):
        ax.text(c + 0.5, 2.08, g, ha="center", va="bottom", fontsize=16, linespacing=1.1)
    ax.set_xlim(-2.95, len(gens))
    ax.set_ylim(0, 3.4)
    ax.axis("off")
    fig.savefig(FIG / "protocol.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# =============================================================================== poster layout
W, H = 23.39, 33.11            # A1 portrait, inches
M = 1.1                        # outer margin
GAP = 0.9                      # between columns
COLW = (W - 2 * M - GAP) / 2
PAD = 0.4                     # inside a panel
BODY, HEAD, CAP = 26, 42, 21   # pt sizes (A1: readable from ~2 m)
LINE = 1.25                    # line spacing factor used for measuring


def text_height(paragraphs, width_in, size):
    """Wrapped height in inches of [(runs, bullet)] with runs = [(text, bold)], measured with Arial."""
    px_per_in = 72
    total_lines = 0
    for runs, bullet in paragraphs:
        avail = (width_in - (0.45 if bullet else 0)) * px_per_in
        words = [(w, b) for t, b in runs for w in t.split(" ") if w != ""]
        line_w, lines = 0.0, 1
        for w, b in words:
            f = ImageFont.truetype(ARIAL[b], size)
            ww = f.getlength(w + " ")
            if line_w + ww > avail and line_w > 0:
                lines += 1
                line_w = ww
            else:
                line_w += ww
        total_lines += lines
    n_par = len(paragraphs)
    return (total_lines * size * LINE + (n_par - 1) * size * 0.45) / 72


class Poster:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.s = self.prs.slides.add_slide(self.prs.slide_layouts[6])

    def rect(self, x, y, w, h, color, shape=MSO_SHAPE.RECTANGLE, name=None):
        sh = self.s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(color)
        sh.line.fill.background()
        sh.shadow.inherit = False
        if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            sh.adjustments[0] = min(0.25 / min(w, h), 0.5)
        if name:
            sh.name = name
        return sh

    def text(self, x, y, w, h, paragraphs, size, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             name=None):
        tb = self.s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = anchor
        for i, (runs, bullet) in enumerate(paragraphs):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            p.line_spacing = 1.08
            if i:
                p.space_before = Pt(size * 0.45)
            if bullet:
                _bullet(p, size)
            for t, b in runs:
                r = p.add_run()
                r.text = t
                r.font.size, r.font.bold, r.font.name = Pt(size), b, FONT
                r.font.color.rgb = rgb(color)
        if name:
            tb.name = name
        return tb

    def image(self, path, x, y, w):
        from PIL import Image
        iw, ih = Image.open(path).size
        h = w * ih / iw
        self.s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
        return h


def _bullet(p, size):
    """Real PowerPoint bullet (hanging indent) via the paragraph XML."""
    from pptx.oxml.ns import qn
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Emu(Inches(0.45)))))
    pPr.set("indent", str(-int(Emu(Inches(0.45)))))
    for tag in ("a:buFont", "a:buChar"):
        el = pPr.makeelement(qn(tag), {"typeface": FONT} if tag == "a:buFont" else {"char": "\u2022"})
        pPr.append(el)


def P(*runs, bullet=True):
    """Paragraph helper: P("plain ", ("bold", True), "plain")."""
    return ([(r, False) if isinstance(r, str) else r for r in runs], bullet)


def section(po, x, y, title, items, min_h=0.0):
    """White panel with a heading and a stack of items; returns the panel's bottom y."""
    inner = COLW - 2 * PAD
    cy = y + PAD
    placed = []
    head_h = HEAD * 1.15 / 72
    placed.append(("head", cy, head_h))
    cy += head_h + 0.3
    for it in items:
        kind = it[0]
        if kind == "text":
            h = text_height(it[1], inner, it[2] if len(it) > 2 else BODY)
        elif kind == "image":
            from PIL import Image
            iw, ih = Image.open(it[1]).size
            h = inner * ih / iw
        elif kind in ("stats", "table", "placeholder", "caption"):
            h = it[-1] if kind != "caption" else text_height([([(it[1], False)], False)], inner, CAP)
        placed.append((it, cy, h))
        cy += h + 0.35
    bottom = max(cy - 0.35 + PAD, y + min_h)
    po.rect(x, y, COLW, bottom - y, PANEL, MSO_SHAPE.ROUNDED_RECTANGLE, name=f"panel {title}")
    po.text(x + PAD, y + PAD, inner, head_h, [([(title, True)], False)], HEAD, color=TEAL, name=f"heading {title}")
    for it, cy, h in placed[1:]:
        kind = it[0]
        if kind == "text":
            po.text(x + PAD, cy, inner, h, it[1], it[2] if len(it) > 2 else BODY)
        elif kind == "image":
            po.image(it[1], x + PAD, cy, inner)
        elif kind == "caption":
            po.text(x + PAD, cy, inner, h, [([(it[1], False)], False)], CAP, color=MUTED)
        elif kind == "stats":
            stats(po, x + PAD, cy, inner, h, it[1])
        elif kind == "table":
            table(po, x + PAD, cy, inner, h)
        elif kind == "placeholder":
            po.rect(x + PAD, cy, inner, h, "EEF2F5", MSO_SHAPE.ROUNDED_RECTANGLE, name="spectrogram placeholder")
            po.text(x + PAD + 0.4, cy + 0.3, inner - 0.8, h - 0.6, [([(t, False)], False) for t in it[1]], CAP,
                    color=MUTED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    return bottom


def stats(po, x, y, w, h, items):
    n, g = len(items), 0.3
    tw = (w - g * (n - 1)) / n
    for i, (big, small, color) in enumerate(items):
        tx = x + i * (tw + g)
        po.rect(tx, y, tw, h, "EEF2F5", MSO_SHAPE.ROUNDED_RECTANGLE, name=f"stat {big}")
        po.text(tx + 0.2, y + 0.2, tw - 0.4, 0.95, [([(big, True)], False)], 50, color=color,
                align=PP_ALIGN.CENTER)
        po.text(tx + 0.2, y + 1.2, tw - 0.4, h - 1.3, [([(small, False)], False)], 20, color=INK,
                align=PP_ALIGN.CENTER)


def table(po, x, y, w, h):
    """Balanced accuracy on the test set, for the two ways of setting the decision threshold."""
    cols = [("CNN", "BalAcc@valthr"), ("CNN", "BalAcc@5%FPR"), ("AST", "BalAcc@valthr"), ("AST", "BalAcc@5%FPR")]
    head = ["Left out", "CNN, known", "CNN, human", "AST, known", "AST, human"]
    rows = [[n] + [f"{100 * val(m, g, c):.0f}%" for m, c in cols] for g, n in GENS]
    rows.append(["Mean, unseen"] + [f"{100 * mean_unseen(m, c):.0f}%" for m, c in cols])
    nr = len(rows) + 1
    shape = po.s.shapes.add_table(nr, len(head), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    widths = [0.30, 0.175, 0.175, 0.175, 0.175]
    for j, f in enumerate(widths):
        tbl.columns[j].width = Inches(w * f)
    for i in range(nr):
        tbl.rows[i].height = Inches(0.72 if i == 0 else (h - 0.72) / (nr - 1))
        for j in range(len(head)):
            cell = tbl.cell(i, j)
            txt = head[j] if i == 0 else rows[i - 1][j]
            cell.text = txt
            cell.margin_left = cell.margin_right = Inches(0.12)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
            r = p.runs[0]
            r.font.size, r.font.name = Pt(19 if i == 0 else 21), FONT
            r.font.bold = i in (0, nr - 1)
            r.font.color.rgb = rgb("FFFFFF" if i == 0 else INK)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(TEAL if i == 0 else ("F4F7F9" if i % 2 else "FFFFFF"))


def build():
    FIG.mkdir(parents=True, exist_ok=True)
    fig_eer()
    fig_pipeline()
    fig_protocol()

    po = Poster()
    po.rect(0, 0, W, H, BG, name="background")
    # header: template style (teal band, KU Leuven box, faculty line)
    po.rect(0, 1.25, W, 2.7, TEAL, name="header band")
    po.rect(1.15, 0.9, 6.3, 2.45, LIGHTBLUE, name="logo frame")
    po.rect(1.4, 1.15, 6.05, 2.2, NAVY, name="logo")
    po.text(1.4, 1.15, 6.05, 2.2, [([("KU LEUVEN", True)], False)], 60, color="FFFFFF", align=PP_ALIGN.CENTER,
            anchor=MSO_ANCHOR.MIDDLE, name="logo text (replace with the official logo)")
    po.text(9.0, 2.0, W - 9.0 - M, 1.2, [([("Faculty of Engineering Technology, Campus Group T", False)], False)],
            36, color="FFFFFF", align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    po.text(M, 4.15, W - 2 * M, 2.25,
            [([("Can a CNN or a Transformer detect AI music from generators it has never heard?", True)], False)],
            64, align=PP_ALIGN.CENTER)
    po.text(M, 6.45, W - 2 * M, 0.8, [([("Karl Nugent  \u00b7  Peteris Drengers", False)], False)], 44,
            color=MUTED, align=PP_ALIGN.CENTER)

    xl, xr, top = M, M + COLW + GAP, 7.45
    # ---------------- left column
    y = section(po, xl, top, "Introduction", [
        ("text", [
            P("Text-to-music models make realistic songs, and new ones appear all the time. Does a ",
              ("detector", True), " work on a generator it has ", ("never seen", True), "?"),
            P("We compare a small ", ("CNN", True), " with a pretrained ", ("audio Transformer", True), " (AST)."),
            P(("Input: ", True), "10 s audio excerpt.  ", ("Output: ", True), "P(AI)."),
        ]),
    ])
    y = section(po, xl, y + 0.45, "Dataset", [
        ("text", [
            P(("AI: ", True), "FakeMusicCaps [1], 27,605 clips from ", ("5 generators", True), ", same prompts."),
            P(("Human: ", True), "FMA-small [2] (8,000) + Song Describer [3] (706)."),
            P("10 s excerpts, split ", ("by caption / artist", True), " (70/15/15), training set 50/50."),
            P(("Shortcuts: ", True), "the raw format (sample rate, channels, codec) gives the class away, "
              "so all files are unified."),
        ]),
        ("placeholder", ["[Figure to add: example spectrograms, human vs AI]",
                         "made with 09_inspect_spectrograms_local.py"], 1.9),
    ])
    y = section(po, xl, y + 0.45, "Methods", [
        ("image", FIG / "pipeline.png"),
        ("text", [
            P(("Leave-one-generator-out: ", True), "train on 4 generators, test on the 5th."),
            P(("Decision threshold: ", True), "set on ", ("known", True), " generators (validation EER) or on ",
              ("human", True), " music only (5% false alarms)."),
        ]),
        ("image", FIG / "protocol.png"),
    ])
    left_bottom = y

    # ---------------- right column
    pct = {(m, c): 100 * mean_unseen(m, c) for m in MODELS for c in ("EER", "BalAcc@valthr", "BalAcc@5%FPR")}
    ind = {m: 100 * val(m, "in_domain", "EER") for m in MODELS}
    y = section(po, xr, top, "Results & discussion", [
        ("stats", [(f"{pct['CNN', 'EER']:.1f}%", f"CNN: mean EER, unseen (in-domain {ind['CNN']:.1f}%)",
                    C_MODEL["CNN"].lstrip("#")),
                   (f"{pct['AST', 'EER']:.1f}%", f"AST: mean EER, unseen (in-domain {ind['AST']:.1f}%)",
                    C_MODEL["AST"].lstrip("#")),
                   (f"{pct['AST', 'BalAcc@5%FPR']:.0f}%", "AST: balanced accuracy, human-only threshold",
                    C_MODEL["AST"].lstrip("#"))], 2.5),
        ("image", FIG / "eer_per_generator.png"),
        ("text", [
            P(("AST generalizes better", True), ", mainly on MusicGen. No clear gain on Mustango or MusicLDM."),
            P(("MusicGen and Stable Audio are hardest. ", True), "Likely reason: the other three share an "
              "AudioLDM-style decoder, so similar models stay in training."),
        ]),
        ("caption", "Balanced accuracy, threshold set on known AI or human music"),
        ("table", 3.3),
        ("text", [
            P(("The threshold does not transfer: ", True), "set on known generators, it misses most "
              "MusicGen clips."),
        ]),
        ("caption", "Bars: 95% bootstrap CI (test sampling only). One training seed per model. AST also differs in "
                    "pretraining, size and input features."),
    ])
    y = section(po, xr, y + 0.45, "Conclusion & future work", [
        ("text", [
            P("In-domain scores ", ("overstate", True), " real performance."),
            P("Set the threshold on ", ("human music", True), " only."),
            P("Next: more seeds, AST without pretraining."),
        ]),
    ])
    right_bottom = y

    refs = ("[1] L. Comanducci, P. Bestagini, S. Tubaro, FakeMusicCaps, arXiv:2409.10684, 2024.   [2] M. Defferrard et al., "
            "FMA: a dataset for music analysis, ISMIR 2017.   [3] I. Manco et al., The Song Describer Dataset, "
            "2023.   [4] Y. Gong, Y.-A. Chung, J. Glass, AST: Audio Spectrogram Transformer, Interspeech 2021.")
    ry = max(left_bottom, right_bottom) + 0.45
    rh = text_height([([(refs, False)], False)], W - 2 * M, 20)
    po.text(M, ry, W - 2 * M, rh, [([(refs, False)], False)], 20, color=MUTED, name="references")
    print(f"left column ends at {left_bottom:.2f} in, right at {right_bottom:.2f} in, references end at "
          f"{ry + rh:.2f} in (page height {H} in, keep >= {M} in margin)")
    po.prs.save(HERE / "poster_draft.pptx")
    export_pdf_png()


def export_pdf_png():
    """PDF (for printing) + PNG preview, rendered by PowerPoint itself. Skipped if it is not installed."""
    ps = f"""
$ErrorActionPreference = 'Stop'
$app = New-Object -ComObject PowerPoint.Application
$pres = $app.Presentations.Open('{HERE / "poster_draft.pptx"}', -1, 0, 0)
try {{
  $pres.SaveAs('{HERE / "poster_draft.pdf"}', 32)
  $pres.Slides.Item(1).Export('{HERE / "preview.png"}', 'PNG', 1400, 1982)
}} finally {{ $pres.Close(); if ($app.Presentations.Count -eq 0) {{ $app.Quit() }} }}
"""
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, capture_output=True, text=True)
        print("exported poster_draft.pdf and preview.png with PowerPoint")
    except (OSError, subprocess.CalledProcessError) as e:
        print("no PDF/preview (PowerPoint export failed):", getattr(e, "stderr", e))


if __name__ == "__main__":
    build()
