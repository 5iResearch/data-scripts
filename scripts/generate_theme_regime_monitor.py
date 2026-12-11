"""
Theme Regime Monitor: a themes-only, tightened copy of the Themes section of
the Regime Monitors report (generate_regime_monitors_report.py).

Same model as the original (composite momentum z-score over 1/3/6/12m, each
z-scored against its own trailing 252 days; 20-day normalized delta; 20-day
displacement quadrant). Only the universe changes: one ETF per theme instead
of 2-6 overlapping ones, so the bar chart and quadrant are readable.

Young funds: DRNZ (Oct 2025) has no 12m z-score yet, so its composite is the
mean of 1/3/6m until ~mid-2027. compute_universe already averages whatever
lookbacks exist.
"""

import os
from datetime import datetime

from generate_regime_monitors_report import (
    build_bar_snapshot, build_quadrant, compute_universe, fig_to_div, section_header,
)

ENTITIES = {"&middot;": "\u00b7", "&rarr;": "\u2192", "&mdash;": "\u2014", "&Delta;": "\u0394",
            "&#9675;": "\u25cb", "&#9679;": "\u25cf"}


def fix_entities(fig):
    """Plotly doesn't decode HTML entities in titles/annotations; swap in the characters."""
    def clean(txt):
        if not txt:
            return txt
        for k, v in ENTITIES.items():
            txt = txt.replace(k, v)
        return txt
    fig.layout.title.text = clean(fig.layout.title.text)
    for a in fig.layout.annotations:
        a.text = clean(a.text)
    for ax in ("xaxis", "yaxis"):
        if ax in fig.layout and fig.layout[ax].title.text:
            fig.layout[ax].title.text = clean(fig.layout[ax].title.text)
    for tr in fig.data:
        if getattr(tr, "hovertemplate", None):
            tr.hovertemplate = clean(tr.hovertemplate)
    return fig


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(REPO_ROOT, "outputs", "theme-regime-monitor")

THEME_CLR = {
    "AI & Tech": "#1F79BE",
    "Crypto": "#F7931A",
    "ARK": "#A855F7",
    "Defense & Space": "#A8A29E",
    "Power & Nuclear": "#EAB308",
    "Cybersecurity": "#14B8A6",
    "Metals & Mining": "#C2410C",
}
THEME_UNIVERSE = [
    ("Semiconductors", "SMH", "AI & Tech"),
    ("Magnificent 7", "MAGS", "AI & Tech"),
    ("Neoclouds & Miners", "WGMI", "AI & Tech"),
    ("Software", "IGV", "AI & Tech"),
    ("Robotics & AI", "ROBO", "AI & Tech"),
    ("Bitcoin", "IBIT", "Crypto"),
    ("Ethereum", "ETHA", "Crypto"),
    ("ARK Innovation", "ARKK", "ARK"),
    ("ARK Genomics", "ARKG", "ARK"),
    ("ARK Fintech", "ARKF", "ARK"),
    ("Space", "UFO", "Defense & Space"),
    ("Drones", "DRNZ", "Defense & Space"),
    ("Nuclear", "NUKZ", "Power & Nuclear"),
    ("Grid & AI Power", "GRID", "Power & Nuclear"),
    ("Cybersecurity", "CIBR", "Cybersecurity"),
    ("Copper Miners", "COPX", "Metals & Mining"),
    ("Gold Miners", "GDX", "Metals & Mining"),
    ("Rare Earths", "REMX", "Metals & Mining"),
]


def build_body() -> str:
    ctx = compute_universe(THEME_UNIVERSE, start="2017-01-01")
    missing = [u[1] for u in THEME_UNIVERSE if u[1] not in ctx["available"]]
    if missing:
        print(f"Skipped (not enough history): {missing}")

    parts = [section_header(
        "Theme Momentum",
        "Composite momentum z-score (1/3/6/12-month returns vs each ETF's own past year), one ETF per theme",
    )]
    bar = build_bar_snapshot(ctx, ctx["available"], THEME_CLR, "Theme")
    bar.update_layout(margin=dict(t=95), title=dict(y=0.985, yanchor="top"))
    parts.append(fig_to_div(fix_entities(bar)))

    # Quadrant: ticker-only labels so 14 points don't bury each other.
    q_ctx = dict(ctx, labels={t: t for t in ctx["available"]})
    fig = build_quadrant(q_ctx, ctx["available"], THEME_CLR, "Themes")
    if fig:
        fig.update_traces(textfont=dict(size=11), selector=dict(mode="markers+text"))
        parts.append(fig_to_div(fix_entities(fig)))
    return "\n".join(parts)


PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Theme Regime Monitor</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  body {{ background: #1C1C1E; color: #E5E5EA; font-family: Arial, sans-serif; margin: 0; padding: 0 0 40px; }}
  header {{ padding: 24px 32px 16px; border-bottom: 1px solid #3A3A3C; }}
  header h1 {{ margin: 0 0 4px; font-size: 24px; }}
  header .meta {{ color: #8E8E93; font-size: 13px; }}
  .section {{ padding: 28px 32px 4px; }}
  .section h2 {{ margin: 0; font-size: 20px; color: #E5E5EA; border-bottom: 2px solid #1F79BE; display: inline-block; padding-bottom: 4px; }}
  .section-sub {{ color: #8E8E93; font-size: 13px; margin-top: 6px; }}
</style>
</head>
<body>
<header>
  <h1>Theme Regime Monitor</h1>
  <div class="meta">Generated {date_str} &middot; {n} theme ETFs &middot; Ranked snapshot + 20-day displacement quadrant</div>
</header>
{body}
</body>
</html>
"""


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    body = build_body()
    html = PAGE_TEMPLATE.format(date_str=datetime.now().strftime("%B %d, %Y"),
                                n=len(THEME_UNIVERSE), body=body)
    out_path = os.path.join(OUTPUT_DIR, "Theme_Regime_Monitor.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
