"""Generates a realistic synthetic research-paper PDF for end-to-end pipeline testing.

Uses insert_textbox (auto word-wrap) so text blocks resemble genuine PDF
paragraph extraction, embeds a real raster image (for figure detection),
and draws a ruled table (for pdfplumber's line-based table detector).
"""
import io

import fitz
from PIL import Image, ImageDraw

doc = fitz.open()

TITLE = "Efficient Neural Retrieval for Long-Document Question Answering"
AUTHORS = "Jane A. Smith, Wei Chen, Amara Okafor"
ABSTRACT = (
    "Abstract: We present a novel retrieval architecture for long-document question "
    "answering that reduces inference latency by 42% while preserving accuracy. Our "
    "method combines a lightweight bi-encoder with a learned sparse index and achieves "
    "state-of-the-art results on three benchmark datasets, improving F1 score from "
    "71.2 to 76.8 on NaturalQuestions-Long."
)


def add_page():
    return doc.new_page(width=595, height=842)  # A4


def textbox(page, rect, text, size=9.5, bold=False, align=0):
    fname = "hebo" if bold else "helv"
    rc = page.insert_textbox(rect, text, fontsize=size, fontname=fname, align=align)
    if rc < 0:
        raise ValueError(f"Text did not fit in rect {rect}: {text[:50]!r} (rc={rc})")


def make_chart_png() -> bytes:
    img = Image.new("RGB", (600, 360), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 599, 359], outline="black", width=2)
    bars = [("BM25", 61), ("DPR", 71), ("Ours", 77)]
    x = 60
    for name, val in bars:
        h = val * 2.5
        d.rectangle([x, 340 - h, x + 100, 340], fill=(120, 140, 220), outline="black")
        d.text((x + 20, 345), name, fill="black")
        x += 160
    d.text((200, 20), "Latency vs F1 tradeoff", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---- Page 1: Title, authors, abstract, introduction ----
p1 = add_page()
textbox(p1, fitz.Rect(60, 55, 535, 100), TITLE, size=14, bold=True)
textbox(p1, fitz.Rect(60, 95, 535, 115), AUTHORS, size=11)
textbox(p1, fitz.Rect(60, 130, 535, 210), ABSTRACT, size=9.5)
textbox(p1, fitz.Rect(60, 215, 535, 235),
        "Keywords: information retrieval, question answering, neural search, sparse indexing",
        size=9)
textbox(p1, fitz.Rect(60, 252, 535, 278), "1. Introduction", size=13, bold=True)
intro_text = (
    "Long-document question answering remains a challenging problem because retrieval "
    "systems must locate relevant passages within documents that can exceed 10,000 "
    "tokens. Prior work such as DPR (Karpukhin et al., 2020) and ColBERT (Khattab and "
    "Zaharia, 2020) has shown strong results on short-passage benchmarks but degrades "
    "sharply as document length increases, especially for tightly-coupled multi-hop "
    "reasoning. We propose a hybrid retrieval method that addresses this gap directly by "
    "combining sparse lexical matching with a compact learned dense representation."
)
textbox(p1, fitz.Rect(60, 280, 535, 420), intro_text, size=9.5)
textbox(p1, fitz.Rect(280, 810, 320, 825), "1", size=8)

# ---- Page 2: Background / Related Work ----
p2 = add_page()
textbox(p2, fitz.Rect(60, 55, 535, 85), "2. Background and Related Work", size=13, bold=True)
bg_text = (
    "Dense retrieval methods encode queries and documents into a shared vector space "
    "[12]. Sparse methods such as BM25 remain competitive baselines due to their strong "
    "exact-match behavior. Recent hy-\nbrid approaches combine both signals but incur "
    "high computational cost at inference time, motivating the efficiency-focused design "
    "explored in this paper."
)
textbox(p2, fitz.Rect(60, 90, 535, 220), bg_text, size=9.5)
textbox(p2, fitz.Rect(280, 810, 320, 825), "2", size=8)

# ---- Page 3: Proposed Method with an equation ----
p3 = add_page()
textbox(p3, fitz.Rect(60, 55, 535, 85), "3. Proposed Method", size=13, bold=True)
textbox(p3, fitz.Rect(60, 88, 535, 112), "3.1 Architecture Overview", size=11, bold=True)
method_text = (
    "Our architecture consists of a shared transformer encoder followed by a learned "
    "sparse projection head. Given a query q and document chunk d, we compute a "
    "relevance score as follows:"
)
textbox(p3, fitz.Rect(60, 112, 535, 165), method_text, size=9.5)
textbox(p3, fitz.Rect(150, 175, 460, 195), "score(q, d) = sigma(W [E(q); E(d)]) + lambda BM25(q, d)   (1)", size=10)
textbox(p3, fitz.Rect(60, 205, 535, 240),
        "where E(.) denotes the shared encoder, W is a learned weight matrix, and lambda "
        "balances the dense and sparse contributions.", size=9.5)
textbox(p3, fitz.Rect(60, 253, 535, 277), "3.2 Technical Details", size=11, bold=True)
tech_text = (
    "The encoder is a 6-layer transformer with hidden size 384, trained with a "
    "contrastive loss over in-batch negatives. Training used 8 A100 GPUs for 48 hours on "
    "12M query-document pairs."
)
textbox(p3, fitz.Rect(60, 278, 535, 330), tech_text, size=9.5)
textbox(p3, fitz.Rect(280, 810, 320, 825), "3", size=8)

# ---- Page 4: Experimental Setup + real embedded figure ----
p4 = add_page()
textbox(p4, fitz.Rect(60, 55, 535, 85), "4. Experimental Setup", size=13, bold=True)
exp_text = (
    "We evaluate on three benchmarks: NaturalQuestions-Long, TriviaQA-Long, and a newly "
    "constructed long-document biomedical QA set. All models are trained with identical "
    "hyperparameters for fair comparison."
)
textbox(p4, fitz.Rect(60, 90, 535, 140), exp_text, size=9.5)

img_bytes = make_chart_png()
img_rect = fitz.Rect(150, 160, 445, 340)
p4.insert_image(img_rect, stream=img_bytes)
textbox(p4, fitz.Rect(90, 345, 505, 365),
        "Figure 1: Latency vs. F1 tradeoff across retrieval methods.", size=9)
textbox(p4, fitz.Rect(280, 810, 320, 825), "4", size=8)

# ---- Page 5: Results with a ruled table ----
p5 = add_page()
textbox(p5, fitz.Rect(60, 55, 535, 85), "5. Results", size=13, bold=True)
textbox(p5, fitz.Rect(60, 88, 535, 106), "Table 1: F1 scores across benchmark datasets.", size=9)

table_top = 110
row_h = 24
col_x = [60, 200, 320, 440, 535]
table_rows = [
    ["Method", "NQ-Long", "TriviaQA-Long", "BioQA"],
    ["BM25", "61.4", "58.2", "55.0"],
    ["DPR", "71.2", "68.9", "63.4"],
    ["Ours", "76.8", "73.1", "69.9"],
]
n_rows = len(table_rows)
table_bottom = table_top + n_rows * row_h

for r in range(n_rows + 1):
    y = table_top + r * row_h
    p5.draw_line(fitz.Point(col_x[0], y), fitz.Point(col_x[-1], y), width=0.75)
for c in col_x:
    p5.draw_line(fitz.Point(c, table_top), fitz.Point(c, table_bottom), width=0.75)

for r, row in enumerate(table_rows):
    for c, cell in enumerate(row):
        cell_rect = fitz.Rect(col_x[c] + 4, table_top + r * row_h + 3, col_x[c + 1] - 4, table_top + (r + 1) * row_h - 1)
        textbox(p5, cell_rect, cell, size=9)

results_text = (
    "Our method outperforms all baselines across every dataset, with the largest gain of "
    "5.6 F1 points observed on NaturalQuestions-Long, while reducing inference latency by "
    "42%."
)
textbox(p5, fitz.Rect(60, table_bottom + 15, 535, table_bottom + 70), results_text, size=9.5)
textbox(p5, fitz.Rect(280, 810, 320, 825), "5", size=8)

# ---- Page 6: Limitations, Future Work, References ----
p6 = add_page()
textbox(p6, fitz.Rect(60, 55, 535, 85), "6. Limitations", size=13, bold=True)
lim_text = (
    "Our method requires a two-stage training pipeline, which increases engineering "
    "complexity. Additionally, the sparse projection head has not been evaluated on "
    "multilingual corpora."
)
textbox(p6, fitz.Rect(60, 90, 535, 140), lim_text, size=9.5)

textbox(p6, fitz.Rect(60, 153, 535, 180), "7. Future Work", size=13, bold=True)
fut_text = "Future work includes extending this approach to multilingual and multimodal retrieval settings."
textbox(p6, fitz.Rect(60, 180, 535, 210), fut_text, size=9.5)

textbox(p6, fitz.Rect(60, 223, 535, 250), "References", size=13, bold=True)
textbox(p6, fitz.Rect(60, 250, 535, 265), "[1] Karpukhin, V. et al. Dense Passage Retrieval. EMNLP 2020.", size=8)
textbox(p6, fitz.Rect(60, 268, 535, 283), "[2] Khattab, O. and Zaharia, M. ColBERT. SIGIR 2020.", size=8)
textbox(p6, fitz.Rect(280, 810, 320, 825), "6", size=8)

# running footer to test header/footer stripping
for pg in doc:
    textbox(pg, fitz.Rect(60, 15, 535, 28), "Efficient Neural Retrieval - Preprint - Do Not Distribute", size=7)

doc.set_metadata({
    "title": "Microsoft Word - draft.doc",  # intentionally junk PDF metadata title
    "author": "",
})

doc.save("/home/claude/examples/sample_paper.pdf")
print("saved")
