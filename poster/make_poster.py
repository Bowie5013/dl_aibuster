"""
Poster draft (A1 portrait, KU Leuven Group T course template sections) + its figures.

    python poster/make_poster.py

Writes poster/figures/*.png (300 dpi) and poster/poster_draft.pptx (editable in PowerPoint),
plus poster/preview.png (a rough render of the layout for checking, not for printing).

The numbers are the FIRST held-out batch (SmallCNN, lr 1e-3, seed 42), copied from
artifacts/results/comparison_small_cnn.md on the cluster. Update RESULTS when the
multi-seed reruns are in.
"""

from __future__ import annotations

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

# --- results (first batch: test = unseen generator + humans; test_seen = the 4 training generators) ---
# name, EER unseen, EER seen, AUROC unseen, balanced acc. unseen (val-EER threshold), valid run
RESULTS = [
    ("Mustango", 0.009, 0.019, 0.999, 0.990, True),
    ("MusicLDM", 0.092, 0.016, 0.970, 0.780, True),
    ("Stable Audio Open", 0.142, 0.039, 0.932, 0.762, True),
    ("MusicGen (medium)", 0.191, 0.010, 0.900, 0.588, True),
    ("AudioLDM2", 0.196, 0.139, 0.870, 0.696, False),  # best epoch 1 of 7: invalid, rerun pending
]
IN_DOMAIN = {"EER": 0.018, "AUROC": 0.998, "BalAcc": 0.983}

# --- style (template colours; Okabe-Ito pair for the data, colour-blind safe) ---
TEAL, NAVY, LIGHTBLUE = "1F8FB0", "00407A", "52BDEC"
BG, INK, MUTED, PANEL = "E3ECF3", "2E4A5C", "5B7080", "FFFFFF"
C_UNSEEN, C_SEEN, C_INVALID = "#D55E00", "#0072B2", "#9AA5AE"
FONT = "Arial"
ARIAL = {False: "C:/Windows/Fonts/arial.ttf", True: "C:/Windows/Fonts/arialbd.ttf"}


def rgb(h):
    return RGBColor.from_string(h)


# =============================================================================== figures
plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "none", "axes.edgecolor": "#" + MUTED,
                     "axes.labelcolor": "#" + INK, "xtick.color": "#" + INK, "ytick.color": "#" + INK,
                     "text.color": "#" + INK})


def fig_eer():
    """Grouped horizontal bars: EER on the unseen generator vs on the 4 seen ones."""
    rows = RESULTS[::-1]  # best at the top after barh
    fig, ax = plt.subplots(figsize=(9.1, 5.3))
    h = 0.36
    for i, (name, eu, es, _, _, ok) in enumerate(rows):
        cu = C_UNSEEN if ok else C_INVALID
        cs = C_SEEN if ok else C_INVALID
        ax.barh(i + h / 2 + 0.02, 100 * eu, h, color=cu, hatch=None if ok else "//", edgecolor="white", lw=0)
        ax.barh(i - h / 2 - 0.02, 100 * es, h, color=cs, hatch=None if ok else "//", edgecolor="white", lw=0)
        ax.text(max(100 * eu, 100 * IN_DOMAIN["EER"]) + 0.45, i + h / 2 + 0.02, f"{100 * eu:.1f} %", va="center", fontsize=17, fontweight="bold")
        ax.text(max(100 * es, 100 * IN_DOMAIN["EER"]) + 0.45, i - h / 2 - 0.02, f"{100 * es:.1f} %", va="center", fontsize=15, color="#" + MUTED)
    ax.axvline(100 * IN_DOMAIN["EER"], color="#" + INK, lw=2, ls=(0, (4, 3)))
    ax.text(100 * IN_DOMAIN["EER"] + 0.3, len(rows) - 0.32, f"in-domain {100 * IN_DOMAIN['EER']:.1f} %",
            fontsize=15, va="bottom")
    labels = [n if ok else f"{n}*" for n, *_, ok in rows]
    ax.set_yticks(range(len(rows)), labels, fontsize=17)
    ax.set_xlabel("Equal error rate (%)  -  lower is better", fontsize=17)
    ax.set_xlim(0, 24)
    ax.set_ylim(-0.6, len(rows) + 0.05)
    ax.tick_params(axis="x", labelsize=15)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#C9D6E0", lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=C_UNSEEN, label="unseen (held-out) generator"),
                        Patch(color=C_SEEN, label="seen (training) generators")],
               fontsize=16, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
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
    fig, ax = plt.subplots(figsize=(9.1, 1.9))
    ax.set_xlim(0, 9.1)
    ax.set_ylim(0, 1.9)
    ax.axis("off")
    boxes = [
        (0.0, 1.75, "10 s\naudio", "#" + MUTED),
        (2.25, 2.05, "unify\nformat", "#" + TEAL),
        (4.8, 1.85, "log-STFT\n513 x 501", "#" + TEAL),
        (7.15, 1.95, "SmallCNN\n-> P(AI)", "#" + NAVY),
    ]
    for x, w, t, c in boxes:
        _box(ax, x, 0.1, w, 1.7, t, c, fs=21, bold=True)
    for (x, w, *_), (x2, *__) in zip(boxes, boxes[1:]):
        _arrow(ax, x + w + 0.04, x2 - 0.04, 0.95)
    fig.savefig(FIG / "pipeline.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def fig_protocol():
    """Which generators are in training (blue) and which one is only seen at test (orange)."""
    gens = ["Music-\nGen", "Audio-\nLDM2", "Music-\nLDM", "Mus-\ntango", "Stable\nAudio"]
    fig, ax = plt.subplots(figsize=(9.1, 3.5))
    n = len(gens)
    for r in range(n + 1):  # row 0 = in-domain
        for c in range(n + 1):  # last column = human
            if c == n:
                col, txt = "#" + MUTED, "train"
            elif r and c == r - 1:
                col, txt = C_UNSEEN, "unseen"
            else:
                col, txt = C_SEEN, "train"
            ax.add_patch(Rectangle((c + 0.04, n - r + 0.04), 0.92, 0.92, color=col, lw=0))
            ax.text(c + 0.5, n - r + 0.5, txt, ha="center", va="center", color="white", fontsize=14,
                    linespacing=1.1, fontweight="bold")
    ax.set_xlim(-2.6, n + 1)
    ax.set_ylim(0, n + 1.95)
    for c, g in enumerate(gens + ["Human\nmusic"]):
        ax.text(c + 0.5, n + 1.12, g, ha="center", va="bottom", fontsize=15, linespacing=1.1)
    rows = ["In-domain"] + [f"held out: {g}" for g in
                             ["MusicGen", "AudioLDM2", "MusicLDM", "Mustango", "Stable Audio"]]
    for r, t in enumerate(rows):
        ax.text(-0.1, n - r + 0.5, t, ha="right", va="center", fontsize=15,
                fontweight="bold" if r == 0 else "normal")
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
LINE = 1.22                    # line spacing factor used for measuring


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
        self.boxes = []  # (kind, x, y, w, h, payload) for the preview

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
        self.boxes.append(("rect", x, y, w, h, color))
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
        self.boxes.append(("text", x, y, w, h, (paragraphs, size, color, align)))
        return tb

    def image(self, path, x, y, w):
        from PIL import Image
        iw, ih = Image.open(path).size
        h = w * ih / iw
        self.s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
        self.boxes.append(("image", x, y, w, h, path))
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
    head = ["Held-out generator", "EER unseen", "EER seen", "AUROC", "Bal. acc."]
    rows = [[n + ("*" if not ok else ""), f"{100 * eu:.1f} %", f"{100 * es:.1f} %", f"{au:.3f}", f"{ba:.2f}"]
            for n, eu, es, au, ba, ok in RESULTS]
    rows.append(["In-domain (all seen)", f"{100 * IN_DOMAIN['EER']:.1f} %", "-", f"{IN_DOMAIN['AUROC']:.3f}",
                 f"{IN_DOMAIN['BalAcc']:.2f}"])
    nr = len(rows) + 1
    shape = po.s.shapes.add_table(nr, len(head), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    widths = [0.37, 0.18, 0.16, 0.14, 0.15]
    for j, f in enumerate(widths):
        tbl.columns[j].width = Inches(w * f)
    for i in range(nr):
        tbl.rows[i].height = Inches(h / nr)
        for j in range(len(head)):
            cell = tbl.cell(i, j)
            val = head[j] if i == 0 else rows[i - 1][j]
            cell.text = val
            cell.margin_left = cell.margin_right = Inches(0.12)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
            r = p.runs[0]
            r.font.size, r.font.name = Pt(19 if i == 0 else 21), FONT
            r.font.bold = i == 0 or (j == 1 and i > 0)
            invalid = i > 0 and rows[i - 1][0].endswith("*")
            r.font.color.rgb = rgb("FFFFFF" if i == 0 else (MUTED if invalid else INK))
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(TEAL if i == 0 else ("F4F7F9" if i % 2 else "FFFFFF"))
    po.boxes.append(("table", x, y, w, h, (head, rows)))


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
    po.text(M, 4.3, W - 2 * M, 2.65,
            [([("Can a spectrogram CNN detect AI music", True)], False),
             ([("from generators it has never heard?", True)], False)], 64, align=PP_ALIGN.CENTER)
    po.text(M, 7.1, W - 2 * M, 0.8, [([("Karl Nugent  \u00b7  Peteris Drengers", False)], False)], 44,
            color=MUTED, align=PP_ALIGN.CENTER)

    xl, xr, top = M, M + COLW + GAP, 8.05
    # ---------------- left column
    y = section(po, xl, top, "Introduction", [
        ("text", [
            P("Text-to-music models make realistic songs, and new ones appear all the time. Does a ",
              ("detector", True), " work on a generator it has ", ("never seen", True), "?"),
            P(("Input: ", True), "10 s audio excerpt.  ", ("Output: ", True), "P(AI-generated)."),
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
                         "make on the cluster with 09_inspect_spectrograms_local.py"], 1.9),
    ])
    y = section(po, xl, y + 0.45, "Methods", [
        ("image", FIG / "pipeline.png"),
        ("text", [
            P(("SmallCNN: ", True), "4 conv blocks, 98k parameters; AdamW, early stopping."),
            P(("Leave-one-generator-out: ", True), "train on 4 generators, test on the 5th. Metrics: EER, "
              "AUROC, balanced accuracy."),
        ]),
        ("image", FIG / "protocol.png"),
    ])
    left_bottom = y

    # ---------------- right column
    y = section(po, xr, top, "Results & discussion", [
        ("stats", [("1.8%", "EER, all generators seen", C_SEEN.lstrip("#")),
                   ("10.9%", "mean EER, unseen generator", C_UNSEEN.lstrip("#")),
                   ("0.59", "balanced accuracy, unseen MusicGen", C_UNSEEN.lstrip("#"))], 2.3),
        ("image", FIG / "eer_per_generator.png"),
        ("table", 3.5),
        ("caption", "* invalid run (unstable training), rerun pending. One seed, lr 1e-3."),
        ("text", [
            P(("5 to 10x higher EER", True), " on an unseen generator (3 of 4 runs)."),
            P(("MusicGen is hardest: ", True), "the only autoregressive model; the other 4 are diffusion models."),
            P("AUROC stays >= 0.90, but the ", ("threshold does not transfer", True), "."),
        ]),
    ])
    y = section(po, xr, y + 0.45, "Conclusion & future work", [
        ("text", [
            P("In-domain scores ", ("overstate", True), " real-world performance."),
            P("Next: 3-seed reruns, an ", ("audio Transformer", True), ", a threshold set on human music only, "
              "augmentation."),
        ]),
    ])
    right_bottom = y

    refs = ("[1] L. Comanducci, P. Bestagini, S. Tubaro, FakeMusicCaps, 2024.   [2] M. Defferrard et al., "
            "FMA: a dataset for music analysis, ISMIR 2017.   [3] I. Manco et al., The Song Describer Dataset, "
            "2023.")
    ry = max(left_bottom, right_bottom) + 0.45
    rh = text_height([([(refs, False)], False)], W - 2 * M, 20)
    po.text(M, ry, W - 2 * M, rh, [([(refs, False)], False)], 20, color=MUTED, name="references")
    print(f"left column ends at {left_bottom:.2f} in, right at {right_bottom:.2f} in, references end at "
          f"{ry + rh:.2f} in (page height {H} in, keep >= {M} in margin)")
    po.prs.save(HERE / "poster_draft.pptx")
    preview(po)


def preview(po, dpi=40):
    """Rough render of what was placed (same Arial measurements), for checking layout only."""
    from PIL import Image
    fig = plt.figure(figsize=(W, H), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    for kind, x, y, w, h, pay in po.boxes:
        if kind == "rect":
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.25", fc="#" + pay,
                                        ec="none"))
        elif kind == "image":
            ax.imshow(Image.open(pay), extent=(x, x + w, y + h, y), aspect="auto", zorder=3)
        elif kind == "table":
            head, rows = pay
            ax.add_patch(Rectangle((x, y), w, h, fc="#F4F7F9", ec="#" + TEAL, zorder=3))
            rh = h / (len(rows) + 1)
            for i, r in enumerate([head] + rows):
                ax.text(x + 0.1, y + (i + 0.5) * rh, "   |   ".join(r), va="center", fontsize=20 * 0.9, zorder=4)
        elif kind == "text":
            pars, size, color, align = pay
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#FF00FF", lw=0.4, zorder=5))
            # draw wrapped lines using the same measurement as text_height
            cy = y
            for runs, bullet in pars:
                ind = 0.45 if bullet else 0
                words = [(wd, b) for t, b in runs for wd in t.split(" ") if wd]
                line, lw_, lines = [], 0.0, []
                for wd, b in words:
                    ww = ImageFont.truetype(ARIAL[b], size).getlength(wd + " ") / 72
                    if lw_ + ww > w - ind and line:
                        lines.append(line)
                        line, lw_ = [], 0.0
                    line.append((wd, b))
                    lw_ += ww
                lines.append(line)
                for k, ln in enumerate(lines):
                    s = " ".join(wd for wd, _ in ln)
                    bold = all(b for _, b in ln)
                    if bullet and k == 0:
                        ax.text(x, cy + size * LINE / 144, "\u2022", fontsize=size, va="center", color="#" + color)
                    hx = x + ind if align == PP_ALIGN.LEFT else (x + w / 2 if align == PP_ALIGN.CENTER else x + w)
                    ha = {PP_ALIGN.LEFT: "left", PP_ALIGN.CENTER: "center", PP_ALIGN.RIGHT: "right"}[align]
                    ax.text(hx, cy + size * LINE / 144, s, fontsize=size, va="center", ha=ha, color="#" + color,
                            fontweight="bold" if bold else "normal", zorder=6)
                    cy += size * LINE / 72
                cy += size * 0.45 / 72
            if cy - (size * 0.45 / 72) > y + h + 0.05:
                ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="red", lw=3, zorder=7))
    fig.savefig(HERE / "preview.png", dpi=dpi)
    plt.close(fig)


if __name__ == "__main__":
    build()
