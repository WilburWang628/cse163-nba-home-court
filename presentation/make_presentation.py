"""
CSE 163 Final Project: NBA home-court advantage.

Builds the 3-minute class presentation, presentation/final_presentation.pptx
(16:9, 7 slides, with the spoken transcript in each slide's speaker
notes), the transcript file presentation/transcript.md, and the simple
bar chart figures/fig16_presentation_win_rates.png.

Every number on the slides is read from the files in results/. Run it
from the project folder after the analysis scripts:

    python -m presentation.make_presentation

Needs python-pptx (pip install python-pptx) in addition to the packages
in requirements.txt.
"""

import os
import re

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from PIL import Image, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from eda_games import set_plot_style, PERIOD_COLORS, MUTED_COLOR

OUT_DIR = "presentation"
PPTX_PATH = os.path.join(OUT_DIR, "final_presentation.pptx")
TRANSCRIPT_PATH = os.path.join(OUT_DIR, "transcript.md")
FIG16_PATH = "figures/fig16_presentation_win_rates.png"
FIG_DIR = "figures"
GAMES_RESULTS = "results/eda_games.txt"
DETAILS_RESULTS = "results/eda_details.txt"
RANKING_RESULTS = "results/eda_ranking.txt"
VALIDITY_RESULTS = "results/validity_checks.txt"

TITLE = "Does the Crowd Win the Game?"
SUBTITLE = "Measuring NBA Home-Court Advantage with the 2020 Bubble"
AUTHORS = "Wilbur Wang, Amber Yang, Zhexin Cai"
REPO_URL = "https://github.com/WilburWang628/cse163-nba-home-court"
WORDS_PER_MINUTE = 140
MAX_SECONDS = 170

# Slide size and layout (inches). 16:9.
SLIDE_W = 13.333
SLIDE_H = 7.5
MARGIN = 0.6
TITLE_SIZE = 34
BODY_SIZE = 22
FOOTER_SIZE = 14

BLUE = PERIOD_COLORS["normal"]
ORANGE = PERIOD_COLORS["covid_2021"]
GREEN = PERIOD_COLORS["bubble"]
TEXT = "#0b0b0b"
MUTED = "#52514e"
TINT = "#eef4fc"

ARIAL = "/System/Library/Fonts/Supplemental/Arial.ttf"
ARIAL_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
# Text box inner padding on each side (python-pptx default).
TEXT_PAD = 0.1


# ---------------------------------------------------------------- numbers


def read_table_row(path, pattern):
    """
    Returns the regular-expression match groups of the first line in the
    text file at path that matches pattern. Raises ValueError if no line
    matches, so a changed results file is noticed instead of ignored.
    """
    with open(path) as f:
        for line in f:
            match = re.match(pattern, line)
            if match:
                return match.groups()
    raise ValueError(f"No line matching {pattern!r} in {path}")


def load_numbers():
    """
    Reads every number the slides use from the results/ files and
    returns them in a dict.
    """
    rate = r"\s*{period}\s+{game_type}\s+(\d+)\s+(\d+)\s+([\d.]+)"
    numbers = {}
    for key, period, game_type in [("normal_regular", "normal", 2),
                                   ("normal_playoffs", "normal", 4),
                                   ("covid_regular", "covid_2021", 2),
                                   ("bubble_regular", "bubble", 2),
                                   ("bubble_playoffs", "bubble", 4)]:
        games, _, win_rate = read_table_row(
            GAMES_RESULTS, rate.format(period=period, game_type=game_type))
        numbers[key] = float(win_rate)
        numbers[key + "_games"] = int(games)
    numbers["season_2021"] = float(read_table_row(
        GAMES_RESULTS, r"\s+2021\s+\d+\s+\d+\s+([\d.]+)")[0])
    numbers["slope_per_decade"] = float(read_table_row(
        VALIDITY_RESULTS, r"Slope = .*\(([-\d.]+) percentage points")[0])

    for metric in ["FTA_DIFF", "PF_DIFF", "FGA_DIFF"]:
        mean, p_value = read_table_row(
            DETAILS_RESULTS,
            r"regular season\s+" + metric
            + r"\s+\d+\s+([-\d.]+)\s+[-\d.e+]+\s+([-\d.e+]+)")
        numbers[metric] = float(mean)
        numbers[metric + "_p"] = float(p_value)

    for team in ["Utah Jazz", "Denver Nuggets"]:
        numbers[team] = float(read_table_row(
            RANKING_RESULTS, team + r"\s+\d+\s+([\d.]+)")[0])
    numbers["altitude_gap"] = float(read_table_row(
        RANKING_RESULTS, r"Difference in means: \+([\d.]+)")[0])
    ranks = read_table_row(
        RANKING_RESULTS,
        r"Ranks of the team means .*Denver Nuggets: (\d+), Utah Jazz: (\d+)")
    numbers["denver_rank"], numbers["utah_rank"] = map(int, ranks)
    return numbers


def total_games(n):
    """
    Returns the number of regular-season games in the three periods,
    rounded to the nearest hundred.
    """
    games = (n["normal_regular_games"] + n["covid_regular_games"]
             + n["bubble_regular_games"])
    return int(round(games, -2))


def pct(rate):
    """
    Formats a rate such as 0.591 as a whole percent, e.g. "59%".
    """
    return f"{rate:.0%}"


# ---------------------------------------------------------------- figure


def plot_presentation_win_rates(numbers, path):
    """
    Saves a simple bar chart for a general audience: the home win rate
    in four groups (normal regular season, 2020-21 regular season,
    normal playoffs, bubble playoffs) with a 50% reference line and the
    value printed on each bar.
    """
    set_plot_style()
    groups = [("Normal seasons\nregular season", "normal_regular", BLUE),
              ("2020-21, few fans\nregular season", "covid_regular", ORANGE),
              ("Normal seasons\nplayoffs", "normal_playoffs", BLUE),
              ("2020 bubble\nplayoffs", "bubble_playoffs", GREEN)]
    labels = [g[0] for g in groups]
    rates = [numbers[g[1]] for g in groups]
    colors = [g[2] for g in groups]

    fig, ax = plt.subplots(figsize=(8, 5.2))
    bars = ax.bar(labels, rates, color=colors, width=0.62, zorder=2)
    for bar, value in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, value - 0.03,
                f"{value:.0%}", ha="center", va="top", fontsize=18,
                fontweight="bold", color="#ffffff")
    ax.axhline(0.5, color=MUTED_COLOR, linestyle="--", linewidth=1.5,
               zorder=1, label="50% = no home advantage")
    ax.legend(loc="upper right", fontsize=12)
    ax.set_ylim(0, 0.8)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Games won by the home team", fontsize=13)
    ax.set_title("How often the home team wins", fontsize=16)
    ax.tick_params(axis="x", labelsize=12)
    ax.grid(axis="x", visible=False)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- slides


def rgb(hex_color):
    """
    Converts a "#rrggbb" string to a python-pptx RGBColor.
    """
    return RGBColor.from_string(hex_color.lstrip("#"))


def add_text(slide, box, lines, size=BODY_SIZE, bold=False, color=TEXT,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=6):
    """
    Adds a text box at box = (left, top, width, height) in inches with
    one paragraph per string in lines (a string or a list of strings).
    Returns the shape.
    """
    if isinstance(lines, str):
        lines = [lines]
    shape = slide.shapes.add_textbox(*[Inches(v) for v in box])
    frame = shape.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    for i, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.space_after = Pt(spacing)
        run = paragraph.add_run()
        run.text = line
        run.font.name = "Arial"
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = rgb(color)
    return shape


def add_shape(slide, kind, box, fill, line=None):
    """
    Adds an auto shape of the given kind at box (inches) filled with the
    fill colour and no outline unless line is given. Returns the shape.
    """
    shape = slide.shapes.add_shape(kind, *[Inches(v) for v in box])
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = rgb(line)
    shape.shadow.inherit = False
    return shape


def add_points(slide, left, top, width, points, color=BLUE, gap=0.75):
    """
    Adds one row per string in points: a small coloured circle followed
    by one line of body text. Rows are gap inches apart. Returns the
    text shapes.
    """
    shapes = []
    for i, point in enumerate(points):
        y = top + i * gap
        add_shape(slide, MSO_SHAPE.OVAL, (left, y + 0.16, 0.22, 0.22), color)
        shapes.append(add_text(slide, (left + 0.4, y, width - 0.4, 0.6),
                               point))
    return shapes


def add_picture(slide, path, box):
    """
    Adds the image at path scaled to fit inside box = (left, top, width,
    height) in inches without changing its aspect ratio, centred in the
    box. Returns the picture shape.
    """
    left, top, width, height = box
    with Image.open(path) as image:
        ratio = image.width / image.height
    if width / height > ratio:
        w, h = height * ratio, height
    else:
        w, h = width, width / ratio
    x = left + (width - w) / 2
    y = top + (height - h) / 2
    return slide.shapes.add_picture(path, Inches(x), Inches(y),
                                    Inches(w), Inches(h))


def new_slide(prs, title, speaker, notes):
    """
    Adds a blank white slide with a conclusion title at the top, the
    speaker's name in the bottom-right corner and the transcript in the
    speaker notes. Returns the slide.
    """
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    if title:
        add_text(slide, (MARGIN, 0.4, SLIDE_W - 2 * MARGIN, 1.25), title,
                 size=TITLE_SIZE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, (SLIDE_W - 3.6, SLIDE_H - 0.6, 3.1, 0.4),
             f"Speaker: {speaker}", size=FOOTER_SIZE, color=MUTED,
             align=PP_ALIGN.RIGHT)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def slide_contents(n):
    """
    Returns the list of 7 slide definitions (title, speaker, transcript)
    using the numbers in n, in presentation order.
    """
    return [
        {"speaker": "Wilbur", "title": None, "notes": (
            "Hi everyone, I'm Wilbur, and with Amber and Zhexin we asked a "
            "simple question: when NBA teams play at home, does the crowd "
            "actually help them win?")},
        {"speaker": "Wilbur",
         "title": "Home teams usually win more, and the 2020 bubble "
                  "lets us test why",
         "notes": (
             "Everyone knows home teams win more often, but nobody's "
             "sure why. Is it the fans? The travel? The refs? In "
             "2020 the NBA finished its season in a bubble in Orlando, "
             "with no fans, no travel and one neutral court. That's "
             "basically a natural experiment. So we asked these four "
             "questions. Now Zhexin will explain how we did it.")},
        {"speaker": "Zhexin",
         "title": f"We compared about {total_games(n):,} regular-season "
                  "games across three periods",
         "notes": (
             "Thanks, Wilbur. We used a public NBA dataset from Kaggle, "
             "about twenty thousand regular-season games from 2004 to "
             "2022. We split them into three periods: normal seasons, the "
             "2020-21 season with almost no fans, and the bubble. Then we "
             "compared how often the home team won, and used statistical "
             "tests to check it wasn't just luck. Back to Wilbur.")},
        {"speaker": "Wilbur",
         "title": f"Home teams win about {pct(n['normal_regular'])} of "
                  "games, but not in the bubble playoffs",
         "notes": (
             "Here's the main result. In normal seasons, home teams win "
             "about 59 percent of games, and that's slowly dropping, a "
             "bit over two points per decade. In 2020-21, with almost no "
             "fans, it fell to 54 percent. In the bubble playoffs it was "
             "48 percent, so home court basically stopped mattering. But "
             "in 2021-22 the fans came back, and home teams still won "
             "only 54 percent. So fans matter, but they're not the whole "
             "story. Zhexin, over to you.")},
        {"speaker": "Zhexin",
         "title": "Referees may lean slightly toward the home team",
         "notes": (
             "Referees decide who gets free throws, so we checked. In "
             "normal seasons, home teams get about one extra free throw "
             "per game and about 0.7 fewer fouls called, but the same "
             "number of shots. So some of the home edge might come from "
             "the calls. Without fans these gaps shrank, but the evidence "
             "isn't strong. Now Amber will talk about altitude.")},
        {"speaker": "Amber",
         "title": "Most teams get a similar home edge, but Denver and "
                  "Utah get more",
         "notes": (
             "Thanks, Zhexin. Do some teams get more out of playing at "
             "home? For most teams the edge is pretty similar. But Utah "
             "ranks first and Denver fourth out of thirty. Both play high "
             "in the mountains, and their edge is about six points bigger "
             "than everyone else's.")},
        {"speaker": "Amber",
         "title": "Home advantage is real, shrinking, and only partly "
                  "about the crowd",
         "notes": (
             "So, three takeaways. Home advantage is real, but slowly "
             "shrinking. Without fans it got smaller, and in the bubble "
             "playoffs it basically disappeared. And referees and "
             "altitude might explain some of it. Next, we'd study crowd "
             "sizes in 2020-21, empty-stadium games in soccer and "
             "football, and travel and rest days. Thank you, we're happy "
             "to take questions!")},
    ]


def build_slides(prs, n, contents):
    """
    Adds the 7 slides described by contents to prs, using the numbers in
    n for the on-slide text. Returns a list of (shape, font size, is
    title) for every text box, for the fit check.
    """
    checked = []

    def track(shape, size=BODY_SIZE, title=False):
        checked.append((shape, size, title))

    defs = iter(contents)

    # 1. Title
    c = next(defs)
    s = new_slide(prs, None, c["speaker"], c["notes"])
    track(add_text(s, (MARGIN, 1.5, SLIDE_W - 2 * MARGIN, 1.1), TITLE,
                   size=48, bold=True, color=BLUE), 48, True)
    track(add_text(s, (MARGIN, 2.6, SLIDE_W - 2 * MARGIN, 0.8), SUBTITLE,
                   size=28, color=TEXT), 28)
    for i, color in enumerate([BLUE, ORANGE, GREEN]):
        add_shape(s, MSO_SHAPE.OVAL, (MARGIN + 0.1 + i * 0.5, 3.75, 0.3,
                                      0.3), color)
    track(add_text(s, (MARGIN, 4.4, SLIDE_W - 2 * MARGIN, 0.6), AUTHORS,
                   size=24, bold=True))
    track(add_text(s, (MARGIN, 5.0, SLIDE_W - 2 * MARGIN, 0.5),
                   "CSE 163 Final Project", size=20, color=MUTED), 20)
    track(add_text(s, (MARGIN, 5.5, SLIDE_W - 2 * MARGIN, 0.5), REPO_URL,
                   size=20, color=BLUE), 20)

    # 2. Motivation + research questions
    c = next(defs)
    s = new_slide(prs, c["title"], c["speaker"], c["notes"])
    track(s.shapes[0], TITLE_SIZE, True)
    add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE,
              (MARGIN, 1.85, SLIDE_W - 2 * MARGIN, 0.85), TINT)
    track(add_text(s, (MARGIN + 0.2, 1.85, SLIDE_W - 2 * MARGIN - 0.4,
                       0.85),
                   "2020 bubble: no fans, no travel, one neutral court",
                   anchor=MSO_ANCHOR.MIDDLE, bold=True, color=BLUE))
    questions = [("RQ1", "Do home teams really win more, and is it "
                         "changing?"),
                 ("RQ2", "Does the advantage shrink without fans?"),
                 ("RQ3", "Do referees favor the home team?"),
                 ("RQ4", "Do high-altitude teams get a bigger edge?")]
    for i, (label, text) in enumerate(questions):
        y = 3.05 + i * 0.85
        add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, (MARGIN, y, 1.1, 0.6),
                  BLUE)
        track(add_text(s, (MARGIN, y, 1.1, 0.6), label, bold=True,
                       color="#ffffff", align=PP_ALIGN.CENTER,
                       anchor=MSO_ANCHOR.MIDDLE))
        track(add_text(s, (MARGIN + 1.35, y, SLIDE_W - 2 * MARGIN - 1.35,
                           0.6), text, anchor=MSO_ANCHOR.MIDDLE))

    # 3. Methods
    c = next(defs)
    s = new_slide(prs, c["title"], c["speaker"], c["notes"])
    track(s.shapes[0], TITLE_SIZE, True)
    periods = [("Normal seasons", "Fans in the stands",
                f"{n['normal_regular_games']:,} games", BLUE),
               ("2020-21 season", "Almost no fans",
                f"{n['covid_regular_games']:,} games", ORANGE),
               ("2020 bubble", "No fans, no travel",
                f"{n['bubble_regular_games']} games", GREEN)]
    width = (SLIDE_W - 2 * MARGIN - 2 * 0.4) / 3
    for i, (name, detail, count, color) in enumerate(periods):
        x = MARGIN + i * (width + 0.4)
        add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, (x, 1.95, width, 2.6),
                  color)
        track(add_text(s, (x + 0.2, 2.1, width - 0.4, 0.6), name, size=26,
                       bold=True, color="#ffffff"), 26)
        track(add_text(s, (x + 0.2, 2.8, width - 0.4, 0.55), detail,
                       color="#ffffff"))
        track(add_text(s, (x + 0.2, 3.6, width - 0.4, 0.7), count,
                       size=30, bold=True, color="#ffffff"), 30)
    for shape in add_points(s, MARGIN, 4.95, SLIDE_W - 2 * MARGIN,
                            ["Data: NBA games on Kaggle, 2004-05 to "
                             "2021-22 (regular season)",
                             "Statistical tests check that the gaps are "
                             "not just luck"]):
        track(shape)

    # 4. RQ1 + RQ2 result
    c = next(defs)
    s = new_slide(prs, c["title"], c["speaker"], c["notes"])
    track(s.shapes[0], TITLE_SIZE, True)
    add_picture(s, FIG16_PATH, (MARGIN, 1.8, 7.4, 5.0))
    points = [f"Usually {pct(n['normal_regular'])}, slowly falling",
              f"Bubble playoffs: {pct(n['bubble_playoffs'])}",
              f"2021-22, fans back: {pct(n['season_2021'])}"]
    for shape in add_points(s, 8.3, 2.6, SLIDE_W - 8.3 - MARGIN, points,
                            gap=0.95):
        track(shape)

    # 5. RQ3 referees
    c = next(defs)
    s = new_slide(prs, c["title"], c["speaker"], c["notes"])
    track(s.shapes[0], TITLE_SIZE, True)
    add_picture(s, os.path.join(FIG_DIR, "fig14_Home_Away_Diff_CI.png"),
                (MARGIN, 1.7, SLIDE_W - 2 * MARGIN, 3.35))
    points = [f"Home teams: {n['FTA_DIFF']:+.1f} free throws, "
              f"{n['PF_DIFF']:+.1f} fouls per game",
              "Same number of shot attempts",
              "Gaps shrink without fans, but the evidence is weak"]
    for shape in add_points(s, MARGIN, 5.1, SLIDE_W - 2 * MARGIN - 3.2,
                            points, gap=0.6):
        track(shape)

    # 6. RQ4 altitude
    c = next(defs)
    s = new_slide(prs, c["title"], c["speaker"], c["notes"])
    track(s.shapes[0], TITLE_SIZE, True)
    add_picture(s, os.path.join(FIG_DIR, "fig10_mean_hca_by_team.png"),
                (MARGIN, 1.75, 6.4, 5.15))
    points = [f"Utah {ordinal(n['utah_rank'])}, Denver "
              f"{ordinal(n['denver_rank'])} of 30 teams",
              "Both play high in the mountains",
              f"Home edge {n['altitude_gap'] * 100:.0f} points above "
              "the rest"]
    for shape in add_points(s, 7.3, 2.7, SLIDE_W - 7.3 - MARGIN, points,
                            color=ORANGE, gap=0.95):
        track(shape)

    # 7. Takeaways + future work
    c = next(defs)
    s = new_slide(prs, c["title"], c["speaker"], c["notes"])
    track(s.shapes[0], TITLE_SIZE, True)
    col_w = (SLIDE_W - 2 * MARGIN - 0.4) / 2
    for i, (head, color, items) in enumerate([
            ("What we found", BLUE,
             ["Home edge is real but shrinking",
              "Without fans the edge shrank",
              "Refs and altitude may add to it"]),
            ("What we'd do next", GREEN,
             ["Crowd size per arena in 2020-21",
              "Empty stadiums: soccer, NFL",
              "Travel distance and rest days"])]):
        x = MARGIN + i * (col_w + 0.4)
        add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, (x, 1.85, col_w, 3.55),
                  TINT)
        track(add_text(s, (x + 0.3, 2.0, col_w - 0.6, 0.6), head, size=26,
                       bold=True, color=color), 26)
        for shape in add_points(s, x + 0.3, 2.8, col_w - 0.6, items,
                                color=color):
            track(shape)
    track(add_text(s, (MARGIN, 5.75, SLIDE_W - 2 * MARGIN, 0.8),
                   "Thank you! Questions?", size=32, bold=True, color=BLUE,
                   align=PP_ALIGN.CENTER), 32)
    return checked


def ordinal(k):
    """
    Returns k as an English ordinal, e.g. 1 -> "1st", 4 -> "4th".
    """
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")
    if 10 <= k % 100 <= 20:
        suffix = "th"
    return f"{k}{suffix}"


# ---------------------------------------------------------------- checks


def text_fit_problems(checked):
    """
    Measures each text box's paragraphs with the Arial font metrics.
    Body text must fit on one line; titles may wrap but must fit in the
    box's height. Returns a list of problem descriptions (empty if all
    text fits).
    """
    problems = []
    for shape, size, is_title in checked:
        width_pt = (shape.width.inches - 2 * TEXT_PAD) * 72
        height_pt = (shape.height.inches - 0.1) * 72
        lines = 0
        for paragraph in shape.text_frame.paragraphs:
            bold = paragraph.runs[0].font.bold
            font = ImageFont.truetype(ARIAL_BOLD if bold else ARIAL, size)
            words = paragraph.text.split()
            current, used = "", 1
            for word in words:
                trial = (current + " " + word).strip()
                if font.getlength(trial) > width_pt:
                    used += 1
                    current = word
                else:
                    current = trial
            lines += used
            if used > 1 and not is_title:
                problems.append(f"wraps to {used} lines: {paragraph.text}")
        if lines * size * 1.2 > height_pt:
            problems.append(f"too tall for its box: {shape.text_frame.text}")
    return problems


def layout_problems(prs):
    """
    Returns problems with shape positions: anything outside the slide,
    and any picture that overlaps a text box.
    """
    problems = []
    for number, slide in enumerate(prs.slides, start=1):
        boxes = []
        for shape in slide.shapes:
            left, top = shape.left.inches, shape.top.inches
            right = left + shape.width.inches
            bottom = top + shape.height.inches
            if left < 0 or top < 0 or right > SLIDE_W + 1e-6 \
                    or bottom > SLIDE_H + 1e-6:
                problems.append(f"slide {number}: shape off the slide")
            boxes.append((shape, left, top, right, bottom))
        pictures = [b for b in boxes if b[0].shape_type == 13]
        texts = [b for b in boxes if b[0].has_text_frame
                 and b[0].text_frame.text]
        for p in pictures:
            for t in texts:
                if overlaps(p, t):
                    problems.append(f"slide {number}: picture overlaps "
                                    f"'{t[0].text_frame.text[:30]}'")
        for i, a in enumerate(texts):
            for b in texts[i + 1:]:
                if overlaps(a, b):
                    problems.append(f"slide {number}: text boxes overlap: "
                                    f"'{a[0].text_frame.text[:30]}' and "
                                    f"'{b[0].text_frame.text[:30]}'")
    return problems


def overlaps(a, b):
    """
    Returns True if boxes a and b, each (shape, left, top, right,
    bottom) in inches, overlap by more than 0.01 inch.
    """
    eps = 0.01
    return (a[1] < b[3] - eps and b[1] < a[3] - eps
            and a[2] < b[4] - eps and b[2] < a[4] - eps)


def word_count(text):
    """
    Returns the number of words in text (runs of non-space characters).
    """
    return len(text.split())


def timing_table(contents):
    """
    Returns (rows, totals): one row per slide with its speaker, words
    and estimated seconds at WORDS_PER_MINUTE, and a dict of total words
    per speaker.
    """
    rows, totals = [], {}
    for number, c in enumerate(contents, start=1):
        words = word_count(c["notes"])
        rows.append((number, c["speaker"], words,
                     words / WORDS_PER_MINUTE * 60))
        totals[c["speaker"]] = totals.get(c["speaker"], 0) + words
    return rows, totals


def write_transcript(contents, path):
    """
    Writes the transcript of every slide, with its speaker, word count
    and estimated time, to a Markdown file at path.
    """
    rows, totals = timing_table(contents)
    total_words = sum(totals.values())
    lines = [f"# {TITLE} – presentation transcript", "",
             f"Estimated at {WORDS_PER_MINUTE} words per minute. Total: "
             f"{total_words} words, about "
             f"{seconds_text(total_words / WORDS_PER_MINUTE * 60)}.", "",
             "| Speaker | Slides | Words | Time |",
             "| --- | --- | --- | --- |"]
    for speaker, words in totals.items():
        slides = ", ".join(str(r[0]) for r in rows if r[1] == speaker)
        lines.append(f"| {speaker} | {slides} | {words} | "
                     f"{seconds_text(words / WORDS_PER_MINUTE * 60)} |")
    for (number, speaker, words, seconds), c in zip(rows, contents):
        heading = c["title"] or TITLE
        lines += ["", f"## Slide {number}: {heading}", "",
                  f"*{speaker} · {words} words · about {seconds:.0f} s*",
                  "", c["notes"]]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def seconds_text(seconds):
    """
    Formats a number of seconds as "m:ss", e.g. 165 -> "2:45".
    """
    seconds = round(seconds)
    return f"{seconds // 60}:{seconds % 60:02d}"


def main():
    """
    Draws figure 16, builds the presentation and transcript, and prints
    the timing per speaker and any text-fit or layout problems.
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    numbers = load_numbers()
    plot_presentation_win_rates(numbers, FIG16_PATH)

    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    contents = slide_contents(numbers)
    checked = build_slides(prs, numbers, contents)
    prs.save(PPTX_PATH)
    write_transcript(contents, TRANSCRIPT_PATH)

    rows, totals = timing_table(contents)
    for number, speaker, words, seconds in rows:
        print(f"Slide {number} ({speaker}): {words} words, {seconds:.0f} s")
    for speaker, words in totals.items():
        print(f"{speaker}: {words} words, "
              f"{seconds_text(words / WORDS_PER_MINUTE * 60)}")
    total = sum(totals.values()) / WORDS_PER_MINUTE * 60
    print(f"Total: {sum(totals.values())} words, {seconds_text(total)}")
    problems = text_fit_problems(checked) + layout_problems(prs)
    if total > MAX_SECONDS:
        problems.append(f"talk is {seconds_text(total)}, over 2:50")
    print("\n".join(problems) if problems else "No fit or layout problems.")
    print(f"Saved {PPTX_PATH}, {TRANSCRIPT_PATH} and {FIG16_PATH}")


if __name__ == "__main__":
    main()
