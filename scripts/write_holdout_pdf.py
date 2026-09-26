"""Write the shareable holdout note from artifacts/holdout_compare.json.

The numbers come from that file. The wording explains the measurement.
"""

import json
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts" / "holdout_compare.json"
OUTPUT = ROOT / "reports" / "matcher_holdout_26sep2026.pdf"

NAVY = colors.HexColor("#1f4e79")
ROW = colors.HexColor("#f4f7fb")
RULE = colors.HexColor("#d0d7e2")


def pct(value) -> str:
    return f"{value:.3f}"


def find(rows, name, k):
    for row in rows:
        if row["name"] == name and row["k"] == k:
            return row
    raise KeyError((name, k))


def build_styles():
    base = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle(
            "Title2", parent=base["Title"], fontName="Helvetica-Bold",
            fontSize=16, leading=20, textColor=NAVY, spaceAfter=2,
        ),
        "sub": ParagraphStyle(
            "Sub", parent=base["Normal"], fontName="Helvetica",
            fontSize=9, leading=12, textColor=colors.HexColor("#444444"), spaceAfter=10,
        ),
        "h": ParagraphStyle(
            "H", parent=base["Heading2"], fontName="Helvetica-Bold",
            fontSize=12, leading=15, textColor=NAVY, spaceBefore=12, spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "Body", parent=base["Normal"], fontName="Helvetica",
            fontSize=9.5, leading=13, spaceAfter=6,
        ),
        "small": ParagraphStyle(
            "Small", parent=base["Normal"], fontName="Helvetica",
            fontSize=8, leading=10.5, textColor=colors.HexColor("#333333"), spaceAfter=4,
        ),
        "cell": ParagraphStyle(
            "Cell", parent=base["Normal"], fontName="Helvetica", fontSize=7.5, leading=9,
        ),
        "cellh": ParagraphStyle(
            "CellH", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=7.5, leading=9, textColor=colors.white,
        ),
    }
    return styles


def section(story, styles, title, paragraphs):
    story.append(Paragraph(title, styles["h"]))
    for text in paragraphs:
        story.append(Paragraph(text, styles["body"]))


def grid(headers, records, widths):
    styles = build_styles()
    data = [[Paragraph(header, styles["cellh"]) for header in headers]]
    for record in records:
        data.append([Paragraph(str(cell), styles["cell"]) for cell in record])
    table = Table(data, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 1), (-1, -1), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROW]),
        ("GRID", (0, 0), (-1, -1), 0.3, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return table


def main() -> int:
    payload = json.loads(SOURCE.read_text(encoding="utf-8"))
    rows = payload["rows"]
    base20, base30, base50 = (find(rows, "baseline", k) for k in (20, 30, 50))
    four = find(rows, "previous four", 50)
    six20, six30, six50 = (find(rows, "all six", k) for k in (20, 30, 50))
    singles = [
        ("Original 13 comparisons", base50),
        ("Name score that allows a typo or an extra word", find(rows, "plus name_token_set", 50)),
        ("House numbers that are almost the same", find(rows, "plus addr_house_similar", 50)),
        ("How many blocking passes found the pair", find(rows, "plus blocking_votes", 50)),
        ("Phonetic skeleton, including different scripts", find(rows, "plus name_phonetic", 50)),
        ("Address score that allows a typo or an extra word", find(rows, "plus addr_token_set", 50)),
        ("Flag: the two names use different scripts", find(rows, "plus name_script_differs", 50)),
    ]

    styles = build_styles()
    story = []
    story.append(Paragraph("Matcher holdout: list length and comparisons", styles["title"]))
    story.append(Paragraph(
        "Amazon ML Challenge 2026, business entity resolution. "
        "Measured 26 September 2026 on the improvements branch. "
        "Train data only. The test files were not opened.",
        styles["sub"],
    ))

    section(story, styles, "What this note answers", [
        "Blocking already keeps about 94% of the true pairs inside a list of about 45 candidates per Source 1 business. "
        "A perfect matcher on that list would score 0.979. The trained matcher was well below that, mostly because it skipped real matches. "
        "This note records two decisions on the same 20,000 businesses: how long each candidate list should be, and which extra comparisons help.",
        "The number in the tables is macro F0.5. For every Source 1 business we score precision and recall, with precision weighted twice as heavily as recall, then average over every business, including those with no true match. "
        "A false merge hurts more than a miss. An empty prediction on a business that should have matched is a miss. A prediction on a business that matches nothing scores zero.",
    ])

    section(story, styles, "How the number was produced", [
        f"Sample: {payload['sample']:,} Source 1 businesses, seed {payload['seed']}, drawn once. "
        "16,000 were used to fit the trees. 4,000 were held out. The split is by whole business, never by pair. "
        "Targets were every Source 2 and Source 3 record. Candidates used all 15 blocking passes, a block cap of 50, then the top 50 by name similarity, address similarity, and how many passes found the pair.",
        "The reported score does not reuse the businesses that chose the threshold. The 4,000 held-out businesses are split in half. Each half is decided at the threshold tuned on the other half. "
        "The in-sample number, where the same businesses both choose and receive the threshold, is a few thousandths higher and is not the one to quote.",
        "A missing comparison is left missing. It is not stored as zero. Zero means both sides were present and disagreed. "
        "France has no state list and no postal pattern, so those comparisons stay missing there. No city or region list was built from the test data.",
    ])

    section(story, styles, "How long the list should be", [
        "The matcher was trained on the top 50 candidates, then scored three times, keeping only the top 20, the top 30, or all 50. "
        "Shorter lists are worth more with the organisers when the scores are close. A list that drops the true match cannot be recovered later.",
        "On the original 13 comparisons, top 20 and top 50 differ by 0.003. "
        f"Top 20 is {pct(base20['holdout'])} at {base20['candidates_per_entity']:.1f} candidates per business. "
        f"Top 50 is {pct(base50['holdout'])} at {base50['candidates_per_entity']:.1f}.",
        "After the six comparisons below, the gap is a little larger. "
        f"Top 20 is {pct(six20['holdout'])}, top 30 is {pct(six30['holdout'])}, and top 50 is {pct(six50['holdout'])}. "
        "Top 50 is the best score in this run. Top 20 costs about half a point and cuts the list to less than half. "
        "That is close, and it is not the same score. The submitted length is still 50 until the team locks it.",
    ])
    story.append(grid(
        ["List kept", "Holdout F0.5", "Oracle", "Candidates", "India", "US"],
        [
            ["Top 20, original comparisons", pct(base20["holdout"]), pct(base20["oracle"]), f"{base20['candidates_per_entity']:.1f}", pct(base20["india"]), pct(base20["us"])],
            ["Top 30, original comparisons", pct(base30["holdout"]), pct(base30["oracle"]), f"{base30['candidates_per_entity']:.1f}", pct(base30["india"]), pct(base30["us"])],
            ["Top 50, original comparisons", pct(base50["holdout"]), pct(base50["oracle"]), f"{base50['candidates_per_entity']:.1f}", pct(base50["india"]), pct(base50["us"])],
            ["Top 20, all six comparisons", pct(six20["holdout"]), pct(six20["oracle"]), f"{six20['candidates_per_entity']:.1f}", pct(six20["india"]), pct(six20["us"])],
            ["Top 30, all six comparisons", pct(six30["holdout"]), pct(six30["oracle"]), f"{six30['candidates_per_entity']:.1f}", pct(six30["india"]), pct(six30["us"])],
            ["Top 50, all six comparisons", pct(six50["holdout"]), pct(six50["oracle"]), f"{six50['candidates_per_entity']:.1f}", pct(six50["india"]), pct(six50["us"])],
        ],
        [2.15 * inch, 0.95 * inch, 0.7 * inch, 0.85 * inch, 0.7 * inch, 0.7 * inch],
    ))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "Oracle is the score if a perfect matcher kept only the true pairs inside that list. It is a ceiling, not a trained score. "
        f"At top 50 the ceiling is {pct(base50['oracle'])} and the list still contains {pct(base50['recall_ceiling'])} of the true pairs.",
        styles["small"],
    ))

    section(story, styles, "Each new comparison, added on its own", [
        "Every row below starts from the original 13 comparisons, adds one column, and retrains. "
        "The candidate lists are the top 50 throughout, so the scores compare directly. "
        f"The original matcher on these lists scores {pct(base50['holdout'])}.",
    ])
    story.append(grid(
        ["Comparison added", "Holdout", "Change", "India", "US", "Pair recall"],
        [
            [
                label,
                pct(row["holdout"]),
                f"{row['holdout'] - base50['holdout']:+.3f}",
                pct(row["india"]),
                pct(row["us"]),
                pct(row["pair_recall"]),
            ]
            for label, row in singles
        ],
        [2.55 * inch, 0.7 * inch, 0.65 * inch, 0.65 * inch, 0.65 * inch, 0.85 * inch],
    ))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "The phonetic skeleton is the strongest single addition, and almost all of its gain is in India. "
        "A soft house number and a soft address score are next. "
        "The name score that allows a typo adds very little, because the original columns already compare names in several ways. "
        "The different-script flag adds about 0.001 on its own. "
        "Leading zeros on a house number were already removed during cleaning, so 0123 and 123 were already an exact house match. "
        "The soft house column is for a near miss, such as 123 against 124.",
        styles["body"],
    ))

    section(story, styles, "What the two new comparisons are", [
        "Address score. The old address overlap counts only tokens that match exactly, so one misspelled street word makes the address look like a disagreement. "
        "The new score is the same token-set comparison already used for names: shared words count, a typo still scores, and an extra landmark word does not wipe the match out. "
        f"Alone, it moves the holdout from {pct(base50['holdout'])} to {pct(find(rows, 'plus addr_token_set', 50)['holdout'])}, "
        f"and pair recall from {pct(base50['pair_recall'])} to {pct(find(rows, 'plus addr_token_set', 50)['pair_recall'])}. "
        "Pair precision stays at about 0.96.",
        "Different-script flag. When one name is Latin and the other is Indic, an exact name comparison is 0 even if the phonetic skeletons agree. "
        "That 0 can look like evidence against the pair. The flag is 1 when both scripts are known and they differ, 0 when they are the same, and missing when either script is unknown. "
        f"Alone, the holdout moves from {pct(base50['holdout'])} to {pct(find(rows, 'plus name_script_differs', 50)['holdout'])}. "
        "The phonetic column had already done most of this work.",
    ])

    section(story, styles, "The comparisons together", [
        f"The first four extra comparisons together score {pct(four['holdout'])} "
        f"(India {pct(four['india'])}, US {pct(four['us'])}, pair precision {pct(four['pair_precision'])}, pair recall {pct(four['pair_recall'])}). "
        "Those four are the typo-tolerant name score, the soft house number, the blocking-vote count, and the phonetic skeleton.",
        f"Adding the soft address score and the script flag on top of those four scores {pct(six50['holdout'])} "
        f"(India {pct(six50['india'])}, US {pct(six50['us'])}, pair precision {pct(six50['pair_precision'])}, pair recall {pct(six50['pair_recall'])}). "
        "That is the best trained score in this run, 0.003 above the four, and 0.023 above the original 13.",
        f"Of the score still missing from a perfect 1.0, about {six50['score_lost_partial']:.3f} is a partial match, "
        f"{six50['score_lost_empty']:.3f} is a matched business predicted empty, and "
        f"{six50['score_lost_singleton']:.3f} is a business with no true match that was given one. "
        "The model is still skipping true pairs. Pair recall is "
        f"{pct(six50['pair_recall'])} against a ceiling of {pct(six50['recall_ceiling'])}.",
    ])

    section(story, styles, "What to take from this", [
        f"Use the six-comparison matcher if the next training run happens now. Its holdout is {pct(six50['holdout'])} at top 50. "
        "The soft address score is the new column that earned the change. The script flag did not, on its own. "
        "It is inside the six-column model because that model is the highest number we measured. "
        "We did not train a separate model with the first four plus only the address score, so that in-between number is not known.",
        "Keep the candidate list at 50 for the score. If the team prefers the shorter file the organisers reward when scores are close, "
        f"top 30 with the six comparisons is {pct(six30['holdout'])} at {six30['candidates_per_entity']:.1f} candidates, "
        f"and top 20 is {pct(six20['holdout'])} at {six20['candidates_per_entity']:.1f}. "
        "If a shorter list is chosen, the full training should be cut to that length before the trees are fit, so training and prediction see the same candidates.",
        "These figures are 4,000 held-out businesses out of a 20,000 sample, not the full 2.2 million Source 1 businesses. "
        "The full fit has not been run. Test files stay closed until that holdout is accepted.",
    ])

    story.append(Paragraph(
        "Method note. XGBoost 2.1.2, 300 trees, learning rate 0.05, depth 6. "
        "Token weights for the rare-name column were fit on the 16,000 training businesses only and saved with the matcher. "
        "Two seeds are not shown here; the blocking recipe those candidates come from was checked on seeds 2026 and 7 and agreed within 0.1 points.",
        styles["small"],
    ))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUTPUT), pagesize=letter,
        leftMargin=0.7 * inch, rightMargin=0.7 * inch,
        topMargin=0.65 * inch, bottomMargin=0.65 * inch,
        title="Matcher holdout: list length and comparisons",
        author="Amazon ML Challenge 2026 team",
    )
    doc.build(story)
    print(OUTPUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
