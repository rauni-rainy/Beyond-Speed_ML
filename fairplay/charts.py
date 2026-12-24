"""Small, reproducible PNGs for GitHub and notebook readers."""
from functools import lru_cache
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .analysis import duel_tables, post_error
from .data import ADULT, ROOT, SCHOOL, load_trials

INK = "#12253A"
MUTED = "#51677C"
GRID = "#DAE2E8"
PAPER = "#FAFBFC"
TEAL = "#00796B"
CORAL = "#C34D30"
BLUE = "#2B60BF"


@lru_cache(maxsize=None)
def font(size, bold):
    names = ["DejaVuSans-Bold.ttf", "arialbd.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"] if bold else [
        "DejaVuSans.ttf", "arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


class Chart:
    def __init__(self, height, tag, title, subtitle):
        self.image = Image.new("RGB", (1240, height), PAPER)
        self.draw = ImageDraw.Draw(self.image)
        self.text(56, 47, tag, 21, TEAL, True)
        self.text(56, 108, title, 40, INK, True)
        self.text(56, 164, subtitle, 24, MUTED)

    def text(self, x, y, msg, size=22, color=INK, bold=False, anchor="lm"):
        self.draw.text((x, y), str(msg), font=font(size, bold), fill=color, anchor=anchor)

    def dot(self, x, y, c, r=8):
        self.draw.ellipse((x-r, y-r, x+r, y+r), fill=c)

    def line(self, x, y, a, b, color=GRID, width=2):
        self.draw.line((x, y, a, b), fill=color, width=width)


def duels_chart(pairs):
    c = Chart(810, "01    /    GAME SUMMARIES", "Who had the larger share of fast answers?",
              "Zap + Rush as a percentage of each side's correct answers. Each line is one duel.")
    for i, (label, color) in enumerate([("My automated account", TEAL), ("Opponent (unverified)", CORAL)]):
        x = 62 + 330*i
        c.dot(x, 225, color)
        c.text(x+20, 225, label, 21, color, True)
    c.text(1050, 225, "Mine", 20, TEAL, True, "rm")
    c.text(1182, 225, "Opponent", 20, CORAL, True, "rm")
    for p in range(0, 101, 20):
        x = 148 + 7.95*p
        c.line(x, 258, x, 687)
        c.text(x, 710, f"{p}%", 19, MUTED, anchor="mm")
    for i, row in enumerate(pairs.itertuples()):
        y = 278 + i*43
        x1, x2 = 148 + 795*row.left, 148 + 795*row.right
        c.text(56, y, row.Index, 21, INK, True)
        c.line(x1, y, x2, y, "#A4B3C2", 4)
        c.dot(x1, y, TEAL, 10)
        c.dot(x2, y, CORAL, 10)
        c.text(1050, y, f"{row.left:.1%}", 21, TEAL, True, "rm")
        c.text(1182, y, f"{row.right:.1%}", 21, CORAL, True, "rm")
    exceptions = ", ".join(pairs.index[pairs.right > pairs.left])
    c.text(56, 767, f"Higher opponent share in {exceptions}. All ten duels feature the same account on the left.", 22, MUTED)
    return c.image


def changes_chart(delta):
    c = Chart(660, "02    /    RESPONSE TIMES", "What happens after a mistake?",
              "Each bar is one child's average change in time on the next correct check, in milliseconds.")
    for value in range(-400, 1000, 200):
        y = 455 - value*.25
        c.line(127, y, 1180, y, GRID if value else MUTED)
        c.text(112, y, value, 20, MUTED, anchor="rm")
    for i, v in enumerate(np.sort(delta)):
        x = 133 + i*8.05
        c.line(x, 455, x, 455-v*.25, TEAL if v > 0 else CORAL, 6)
    c.text(135, 236, f"{(delta < 0).sum()} faster", 24, CORAL, True)
    c.text(340, 236, f"{(delta > 0).sum()} slower", 24, TEAL, True)
    c.text(555, 236, f"Mean change  {delta.mean():+.1f} ms", 24, INK, True)
    c.text(56, 613, "Matched by child, operation, run, difficulty and proposal truth. Children are sorted by change.", 22, MUTED)
    return c.image


def model_chart(scores):
    c = Chart(660, "03    /    OUT-OF-SAMPLE PERFORMANCE", "How much does personal history help?",
              "School cohort   /   132 participants   /   11,665 predictions   /   5 folds grouped by person")
    c.text(56, 244, "Inputs", 22, MUTED, True)
    c.text(400, 244, "Mean absolute timing error", 22, MUTED, True)
    c.text(1175, 244, "Error AUROC", 22, MUTED, True, "rm")
    c.line(56, 276, 1180, 276)
    order = [("item", "Problem only"), ("warmup", "Personal baseline"),
             ("combined", "Problem + baseline"), ("sequence", "Both + previous trial")]
    for i, (key, name) in enumerate(order):
        y = 317 + 69*i
        row = scores[SCHOOL]["models"][key]
        color = TEAL if i == 3 else "#7793AD"
        c.text(56, y, name, 24, INK, i == 3)
        c.draw.rectangle((400, y-14, 400+row["mae_ms"], y+14), fill=color)
        c.text(1006, y, f'{row["mae_ms"]:.1f} ms', 23, INK, True, "rm")
        c.text(1175, y, f'{row["auroc"]:.3f}', 23, INK, True, "rm")
    c.line(56, 568, 1180, 568)
    c.text(56, 611, "Shorter bars mean smaller timing errors. Higher AUROC means better ranking of human mistakes.", 22, MUTED)
    return c.image


def transfer_chart(scores):
    c = Chart(590, "04    /    PROBABILITY CALIBRATION", "Did the model predict too many mistakes?",
              "Average estimated probability of a wrong judgement compared with the fraction actually wrong.")
    for i, (ds, name) in enumerate([(SCHOOL, "School holdout"), (ADULT, "Adult transfer")]):
        row = scores[ds]["models"]["sequence"]
        y = 270 + 142*i
        c.text(56, y+25, name, 24, INK, True)
        for offset, metric, label, col in [(0, "mean_predicted_risk", "Predicted", BLUE),
                                           (49, "error_rate", "Observed", TEAL)]:
            value = row[metric]
            end = 393 + 3200*value
            c.text(362, y+offset, label, 20, MUTED, anchor="rm")
            c.draw.rectangle((393, y+offset-15, end, y+offset+15), fill=col)
            c.text(end+20, y+offset, f"{value:.2%}", 23, col, True)
    c.line(56, 514, 1180, 514)
    c.text(56, 552, "Adult predictions used fixed school weights, with personal history observed in each adult run.", 21, MUTED)
    return c.image


def main():
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    scores = json.loads((ROOT / "results" / "summary.json").read_text())
    people = post_error(load_trials()[0])[1]
    duels_chart(duel_tables()[2]).save(out / "duels.png")
    changes_chart(people).save(out / "post_error.png")
    model_chart(scores).save(out / "models.png")
    transfer_chart(scores).save(out / "transfer.png")


if __name__ == "__main__":
    main()
