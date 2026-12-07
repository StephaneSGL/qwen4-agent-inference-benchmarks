"""Render the four-page Elixir study with Python 3 and ReportLab.

Run python build_report.py in any directory. The adjacent paper-data.json
contains the aggregate scores and recorded observations used in the figures.
Install ReportLab 4.4.9 and Liberation Sans 2.1.5 (Debian package fonts-liberation
1:2.1.5-3). Set LIBERATION_FONT_DIR to the directory containing its .ttf files
on systems that use a different font directory. See FONT-NOTICE.txt.
"""
import hashlib
import json
import os
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "paper-data.json").read_text())
Q, D = (DATA["systems"][arm] for arm in ("Qwen4", "DavidAU"))
W, H = A4
LEFT, RIGHT = 55, W - 55
WIDTH = RIGHT - LEFT
INK = "#192d36"
MUTED = "#506069"
TEAL = "#075b64"
COPPER = "#92552f"
RULE = "#c1cac8"
GRID = "#e2e7e6"
FILL = "#f1f5f3"
TITLE = "Closing the warehouse shift"
REPO = "https://github.com/StephaneSGL/qwen4-agent-inference-benchmarks"
SCORES = "https://huggingface.co/datasets/StephaneGSL/elixir-agent-scores"
TARGET = "https://huggingface.co/miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF/tree/47573dd0a42e3e771d6e204a77ec04cb1ccdbb63"
DRAFT = "https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
GGUF = "https://huggingface.co/DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF/tree/bddf986b12012f60d85ae1b75b50a28342f06266"


def paint(code):
    return colors.HexColor(code)


class Report:
    def __init__(self, dest):
        self.cv = canvas.Canvas(str(dest), pagesize=A4, invariant=1, pageCompression=1)
        self.cv.setTitle(TITLE)
        self.cv.setAuthor(DATA["publisher"])
        self.cv.setCreator("Elixir benchmark study")
        self.cv.setSubject("Warehouse journal reconciliation and order allocation on one Blackwell GPU")
        self.cv.setKeywords("Elixir, Qwen4, DavidAU, warehouse, SGLang, llama.cpp, benchmark")
        self.page = 0

    def text(self, x, y, value, size=10.5, color=INK, face="LiberationSans", align="left"):
        self.cv.setFont(face, size)
        self.cv.setFillColor(paint(color))
        draw = {"left": self.cv.drawString, "right": self.cv.drawRightString,
                "center": self.cv.drawCentredString}[align]
        draw(x, H - y, value)

    def line(self, x1, y1, x2, y2, color=RULE, thickness=.7):
        self.cv.setStrokeColor(paint(color))
        self.cv.setLineWidth(thickness)
        self.cv.line(x1, H-y1, x2, H-y2)

    def para(self, x, top, value, width=WIDTH, size=11.1, leading=16.4, color=INK):
        style = ParagraphStyle("text", fontName="LiberationSans", fontSize=size,
                               leading=leading, textColor=paint(color), alignment=TA_LEFT)
        p = Paragraph(value, style)
        _, height = p.wrap(width, H)
        p.drawOn(self.cv, x, H - top - height)
        return top + height

    def begin(self, section, bookmark):
        if self.page:
            self.cv.showPage()
        self.page += 1
        self.cv.bookmarkPage(bookmark)
        self.cv.addOutlineEntry(section, bookmark)
        self.text(LEFT, 39, "ELIXIR  /  SYSTEMS EVALUATION", 8.3, TEAL, "LiberationSans-Bold")
        self.text(RIGHT, 39, section.upper(), 8.3, MUTED, align="right")
        self.line(LEFT, 49, RIGHT, 49)
        self.line(LEFT, 794, RIGHT, 794)
        self.text(LEFT, 811, "StephaneGSL  /  December 2026", 8.4, MUTED)
        self.text(RIGHT, 811, f"{self.page}  /  4", 8.4, MUTED, align="right")

    def heading(self, top, value):
        self.text(LEFT, top, value, 15.5, TEAL, "LiberationSans-Bold")
        return top + 12

    def page_title(self, label, title):
        self.text(LEFT, 87, label.upper(), 9, COPPER, "LiberationSans-Bold")
        self.text(LEFT, 130, title, 29, INK, "LiberationSans-Bold")

    def table(self, top, rows, headers, starts, widths, height=30, size=10):
        for i,row in enumerate([headers] + rows):
            if i == 0:
                self.cv.setFillColor(paint(FILL))
                self.cv.rect(LEFT, H-top-height, WIDTH, height, stroke=0, fill=1)
            for val,x,width in zip(row, starts, widths):
                face = "LiberationSans-Bold" if i == 0 else "LiberationSans"
                sty = ParagraphStyle("cell",fontName=face,fontSize=size,leading=size+2.6,
                                     textColor=paint(TEAL if i == 0 else INK))
                cell=Paragraph(str(val),sty)
                _,h=cell.wrap(width-8, height)
                assert h <= height-3, (row, h, height)
                cell.drawOn(self.cv,x+4,H-top-(height+h)/2)
            self.line(LEFT,top+height,RIGHT,top+height,GRID)
            top += height
        return top

    def source(self, y, label, dest):
        self.text(LEFT, y, label, 10, TEAL)
        w = self.cv.stringWidth(label, "LiberationSans", 10)
        self.line(LEFT, y+2, LEFT+w, y+2, RULE, .5)
        self.cv.linkURL(dest, (LEFT, H-y-4, LEFT+w, H-y+11), relative=0, thickness=0)

    def mark(self, x, y, arm, radius=2):
        col = TEAL if arm == "Qwen4" else COPPER
        self.cv.setStrokeColor(paint(col))
        self.cv.setFillColor(paint(col))
        self.cv.setLineWidth(.8)
        if arm == "Qwen4":
            self.cv.circle(x, H-y, radius, stroke=0, fill=1)
        else:
            self.cv.rect(x-radius,H-y-radius,2*radius,2*radius,stroke=1,fill=0)


def trajectory(r, top=552):
    left, right = LEFT+33, RIGHT-15
    low, high = top+124, top
    x = lambda minutes: left + (right-left)*minutes/65
    y = lambda rows: low - (low-high)*rows/576
    for value in (0,144,288,432,576):
        r.line(left,y(value),right,y(value), color=GRID)
        r.text(left-8,y(value)+3,str(value),8,MUTED,align="right")
    for value in (0,15,30,45,60,65):
        r.line(x(value),low,x(value),low+3)
        r.text(x(value),low+14,str(value),8,MUTED,align="center")
    for arm,sys in DATA["systems"].items():
        for p in sys["milestones"]:
            r.mark(x(p["seconds"]/60), y(p["exact"]), arm)
    r.text(left,top-11,"Exact journals",8.5,MUTED)
    r.text(right,low+29,"Elapsed mission time (min)",8.5,MUTED,align="right")
    r.mark(LEFT+9,top-33,"Qwen4",2.5)
    r.text(LEFT+18,top-30,"Qwen4 / SGLang",9,TEAL)
    r.mark(LEFT+115,top-33,"DavidAU",2.5)
    r.text(LEFT+125,top-30,"DavidAU / llama.cpp",9,COPPER)


def first(r):
    r.begin("Abstract", "abstract")
    r.text(LEFT,96,"BENCHMARK STUDY",9.2,COPPER,"LiberationSans-Bold")
    r.text(LEFT,161,"Closing the",45,INK,"LiberationSans-Bold")
    r.text(LEFT,215,"warehouse shift",45,INK,"LiberationSans-Bold")
    r.text(LEFT,251,"A long-horizon agent comparison on one Blackwell GPU",16.6,TEAL)
    r.text(LEFT,286,"StephaneGSL     /     7 December 2026",10,MUTED)
    r.line(LEFT,303,RIGHT,303)
    r.heading(338,"Abstract")
    r.para(LEFT,353,
       "Elixir asks an agent to reconstruct stock at eight depots and allocate priority orders. Two agents ran the shift on one NVIDIA RTX PRO 6000 Blackwell each. Qwen4-35B-A3B submitted all 576 journals and a release plan in 24 min 55 s. Independent replay found 560 exact journals and 140 exact orders out of 144. DavidAU Qwen3.8-27B submitted 436 journals, all correct, before its 65-minute deadline. It did not deliver an order plan. On the same 436 journals, Qwen4 got 424 right. Neither run met the exact release criterion.")
    trajectory(r,top=546)
    r.para(LEFT,724,"<b>Figure 1.</b> Exact journals at recorded checkpoints and at the end of each mission. The 65-minute allowance starts after setup.", size=9.5,leading=13.8,color=MUTED)


def second(r):
    r.begin("Experimental design","design")
    r.page_title("1  /  Methods","The warehouse and the two agents")
    y=r.para(LEFT,154,"Elixir is a synthetic warehouse shift with 576 product journals and 15,552 events. Each journal gives opening stock at eight depots and a sequence of receipts, dispatches, adjustments, transfers and counts. Retrosactive voids can cancel a previous entry, including a physical count.")
    y=r.para(LEFT,y+10,"The agent stages one manifest per product and then allocates pooled stock to 144 orders in priority order. The bill of materials links 48 kits to 96 modules and their component products. An independent evaluator checks every depot quantity, the voided events and the final order plan.")
    y=r.heading(y+37,"Serving configurations")
    y=r.table(y,[
        ("Target weights","35B-A3B FP8 safetensors","27B Q8_0 GGUF"),
        ("Runtime","SGLang","llama.cpp b13004"),
        ("Speculation","DFlash2, block size 8","Embedded MTP, up to 3 draft tokens"),
        ("Cache","BF16 attention cache, ReplaySSM","FP16 attention cache"),
        ("Reasoning and sampling","Native xhigh, greedy, seed 42","Native xhigh, greedy, seed 42"),
        ], ("Setting","Qwen4","DavidAU"),[LEFT,LEFT+125,LEFT+302],[125,177,184],height=33,size=9.8)
    y=r.para(LEFT,y+12,"<b>Table 1.</b> One active conversation on one 96 GB RTX PRO 6000 Blackwell Server Edition per run. Both services admitted a 262,144-token context.",size=9.5,leading=13.8,color=MUTED)
    y=r.heading(y+34,"Timing and scoring")
    y=r.para(LEFT,y,"Both agents received the same generated shift (seed 20261207), initial messages and tool schemas. The clock started after setup and stopped on release submission or at 65 minutes. A journal counts as exact only when all eight balances and its void list agree with the reference. A strict pass also requires the complete order allocation.")
    assert y<771, y


def third(r):
    r.begin("Measured results","results")
    r.page_title("2  /  Results","Coverage, accuracy and memory")
    y=r.para(LEFT,152,"At the final checkpoints before 15 minutes, Qwen4 had 541 exact journals out of 556 submitted (14 min 40 s). DavidAU had 112 out of 112 (14 min 32 s). The one-hour snapshot for DavidAU recorded 404 exact journals and 3,232 correct depot balances. Qwen4 had already delivered its release.")
    y=r.table(y+17,[
        ("Mission time","24 min 55 s","65 min 00 s"),
        ("Submitted journals / 576","576","436"),
        ("Exact journals / 576","560","436"),
        ("Exact on 436 shared journals","424","436"),
        ("Correct depot balances / 4,608","4,592","3,488"),
        ("Exact order rows / 144","140","No plan submitted"),
        ("Completed turns / tool calls","77 / 288","220 / 220"),
        ("Largest input / input + output","229,192 / 262,128","229,273 / 229,379"),
        ("History compactions","10","5"),
        ], ("Measure","Qwen4","DavidAU"),[LEFT,LEFT+222,LEFT+353],[222,131,132],height=26,size=9.7)
    y=r.para(LEFT,y+10,"<b>Table 2.</b> The shared set matches final journal identifiers. Maximum lengths are in tokens over completed calls. Each model uses its own tokenizer.",size=9.5,leading=13.5,color=MUTED)
    y=r.heading(y+34,"GPU memory during the mission")
    x0, x1=LEFT+83,RIGHT-55
    for i,(arm,sys,col) in enumerate([("Qwen4",Q,TEAL),("DavidAU",D,COPPER)]):
        top=y+i*26
        r.text(LEFT,top+8,arm,10)
        r.cv.setFillColor(paint(GRID))
        r.cv.rect(x0,H-top-9,x1-x0,8,fill=1,stroke=0)
        r.cv.setFillColor(paint(col))
        number=sys['peak_mib']/1024
        r.cv.rect(x0,H-top-9,(x1-x0)*number/100,8,fill=1,stroke=0)
        r.text(RIGHT,top+8,f"{number:.2f} GiB",10,col,"LiberationSans-Bold",align="right")
    for tick in (0,25,50,75,100):
        r.text(x0+(x1-x0)*tick/100,y+54,str(tick),8,MUTED,align="center")
    y=r.para(LEFT,y+69,"<b>Figure 2.</b> Peak device-wide memory sampled about every two seconds, including runtime reservations. Mean sampled GPU busy time was 86.55% for Qwen4 (736 samples) and 90.23% for DavidAU (1,920 samples).",size=9.5,leading=13.5,color=MUTED)
    assert y<771, y


def fourth(r):
    r.begin("Error analysis and sources","diagnostics")
    r.page_title("3  /  Discussion","What the release errors reveal")
    y=r.heading(171,"Inventory reconciliation")
    y=r.para(LEFT,y,"All 16 incorrect Qwen4 journals contained one wrong depot quantity. Every void list matched. An offline stock-conservation check found all 16 errors and raised no flags on the 560 correct journals. It sums stock across depots and accounts for external movements and physical counts. Two offsetting depot errors or an incorrect void list can leave the total unchanged.")
    y=r.heading(y+32,"Priority order allocation")
    y=r.para(LEFT,y,"A deterministic allocator reran the order plan using the stocks Qwen4 actually delivered, including the 16 wrong balances. All 144 order rows then matched the reference, four more than in the agent's delivery. The allocator ran after the episode. Its effect on elapsed time or later agent decisions has yet to be measured.")
    y=r.heading(y+32,"Interpretation and cost")
    y=r.para(LEFT,y,"The experiment gives one trajectory for each complete system. The models, tokenizers, weight formats and engines differ. DavidAU's MTP head proposed 245,256 tokens and the engine accepted 239,270 (97.56%). Isolating either speculative decoder's effect on task completion requires a within-system control under the same workload.")
    y=r.para(LEFT,y+10,"The scored jobs cost $1.466656 for Qwen4 (32 billed minutes) and $3.070811 for DavidAU (67 billed minutes), totaling $4.537467. A prior DavidAU startup stopped before model loading. No separate charge appeared at reconciliation. The corrected launcher retained the same task and scoring rules.")
    y=r.heading(y+33,"Data and source editions")
    for label,link in [("Benchmark code and study archive on GitHub",REPO),("Elixir agent scores on Hugging Face",SCORES),("Pinned Qwen4 target checkpoint",TARGET),("Pinned DFlash2 draft checkpoint",DRAFT),("Pinned DavidAU GGUF checkpoint",GGUF)]:
        y+=15
        r.source(y,label,link)
    assert y<770,y


def main():
    os.environ["SOURCE_DATE_EPOCH"] = "1796682180"  # 2026-12-07 22:23 UTC
    font_dir = Path(os.getenv("LIBERATION_FONT_DIR", "/usr/share/fonts/truetype/liberation"))
    fonts = [
        ("LiberationSans", "Regular", "4659bc0c58c5028dd488ec928d41d9265db43d9b669fc14ca8b0832daca7b144"),
        ("LiberationSans-Bold", "Bold", "3973aa5054fb467dd5627245d3dc82e37bf16fe075756156a570455871351582"),
    ]
    for name, weight, expected in fonts:
        path = font_dir / f"LiberationSans-{weight}.ttf"
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Font differs from the published edition: {path.name}")
        pdfmetrics.registerFont(TTFont(name, str(path)))
    pdfmetrics.registerFontFamily("LiberationSans", normal="LiberationSans", bold="LiberationSans-Bold")
    r=Report(ROOT/"elixir-warehouse-benchmark.pdf")
    for section in (first, second, third, fourth):
        section(r)
    r.cv.save()


if __name__ == "__main__":
    main()
