"""Build the synthetic data for Northpeak Outdoor, a made-up outdoor-gear brand.

Creates:
  data/northpeak.duckdb       daily campaign performance (Sep 1 - Nov 29, 2026)
  data/docs/*.md              the knowledge base the RAG pipeline searches:
                              KPI definitions, the measurement plan, QA incident log,
                              creative test results, channel playbooks, a holiday plan,
                              and 12 weekly performance reports written from the database.

Everything here is invented. Planted facts the evaluation checks for:
  - Meta pixel double-fired Oct 14-16, 2026, inflating Meta conversions ~38%.
  - The orange CTA button beat blue by +18% conversion rate.
  - ROAS target is 4.0x and CPA target is $38 (measurement plan).
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "data" / "docs"
DB = ROOT / "data" / "northpeak.duckdb"
START, END = date(2026, 9, 1), date(2026, 11, 29)

CHANNELS = {  # channel: (campaigns, daily spend, cpc, cvr, aov)
    "Google Search": (["Brand", "Nonbrand - Jackets", "Nonbrand - Boots"], 1800, 1.45, 0.052, 142),
    "Meta": (["Prospecting - Broad", "Retargeting - 30d"], 1500, 0.95, 0.028, 128),
    "TikTok": (["Spark Ads - Creators"], 700, 0.55, 0.014, 115),
    "Programmatic (DV360)": (["Contextual - Outdoors", "Audience - In-market"], 900, 0.80, 0.009, 150),
    "CTV": (["Yahoo DSP - Holiday Awareness"], 600, 4.50, 0.004, 165),
}


def build_db(rng):
    rows = []
    d = START
    while d <= END:
        season = 1 + 0.5 * max(0, (d - date(2026, 11, 1)).days) / 28   # ramp into Black Friday
        for ch, (camps, spend, cpc, cvr, aov) in CHANNELS.items():
            for camp in camps:
                s = spend / len(camps) * season * rng.uniform(0.85, 1.15)
                if ch == "CTV" and d < date(2026, 10, 15):
                    continue  # CTV launched mid-October
                clicks = s / (cpc * rng.uniform(0.9, 1.1))
                conv = clicks * cvr * rng.uniform(0.85, 1.15)
                if "Brand" == camp:
                    conv *= 2.2
                if ch == "Meta" and date(2026, 10, 14) <= d <= date(2026, 10, 16):
                    conv *= 1.38  # planted: pixel double-fire
                if ch == "TikTok" and date(2026, 9, 22) <= d <= date(2026, 9, 23):
                    continue  # planted: API outage, data missing until backfill (not backfilled here)
                rev = conv * aov * rng.uniform(0.9, 1.1)
                rows.append((d, ch, camp, round(s, 2), int(clicks * rng.uniform(40, 90)), int(clicks),
                             round(conv, 1), round(rev, 2)))
        d += timedelta(days=1)
    DB.unlink(missing_ok=True)
    con = duckdb.connect(str(DB))
    con.execute("""create table campaign_daily (
        date date, channel varchar, campaign varchar, spend decimal(12,2),
        impressions bigint, clicks bigint, conversions double, revenue decimal(12,2))""")
    con.executemany("insert into campaign_daily values (?,?,?,?,?,?,?,?)", rows)
    return con


def weekly_reports(con):
    weeks = con.execute("""
        select date_trunc('week', date)::date as wk from campaign_daily
        where date >= '2026-09-07' group by 1 order by 1""").fetchall()
    for (wk,) in weeks[:12]:
        end = wk + timedelta(days=6)
        rows = con.execute("""
            select channel, sum(spend), sum(conversions), sum(revenue)
            from campaign_daily where date between ? and ? group by 1 order by 2 desc""", [wk, end]).fetchall()
        tot = con.execute("select sum(spend), sum(conversions), sum(revenue) from campaign_daily where date between ? and ?",
                          [wk, end]).fetchone()
        s, c, r = (float(x) for x in tot)
        lines = [f"# Weekly performance report: week of {wk:%B %-d, %Y}", "",
                 f"Report period: {wk:%Y-%m-%d} to {end:%Y-%m-%d}. Source: campaign_daily table.", "",
                 "## Summary", "",
                 f"Total spend was ${s:,.0f} with {c:,.0f} conversions, a CPA of ${s / c:,.2f} and ROAS of {r / s:.2f}x.", "",
                 "## By channel", "", "| Channel | Spend | Conversions | CPA | ROAS |", "|---|---|---|---|---|"]
        for ch, sp, cv, rv in rows:
            sp, cv, rv = float(sp), float(cv), float(rv)
            lines.append(f"| {ch} | ${sp:,.0f} | {cv:,.0f} | ${sp / cv:,.2f} | {rv / sp:.2f}x |")
        notes = []
        if wk == date(2026, 9, 21):
            notes.append("TikTok data is missing for September 22-23 because of a TikTok API outage. "
                         "TikTok numbers for this week are understated; see the QA incident log.")
        if wk == date(2026, 10, 12):
            notes.append("Meta conversions look unusually strong this week. This is NOT real performance: "
                         "the Meta pixel double-fired on October 14-16 (see QA incident log, INC-2026-014). "
                         "Do not use this week's Meta CPA for optimization decisions.")
        if wk == date(2026, 10, 12) or wk == date(2026, 10, 19):
            notes.append("CTV (Yahoo DSP) launched on October 15 as an awareness campaign. Judge it on reach "
                         "and brand search lift, not on last-click CPA.")
        if wk >= date(2026, 11, 2):
            notes.append("Spend is ramping into Black Friday per the 2026 holiday plan.")
        if notes:
            lines += ["", "## Notes", ""] + [f"- {n}" for n in notes]
        (DOCS / f"weekly_report_{wk:%Y_%m_%d}.md").write_text("\n".join(lines) + "\n")
    return len(weeks[:12])


STATIC_DOCS = {
"kpi_definitions.md": """# KPI definitions

These definitions are the single source of truth for every Northpeak dashboard and report.

## CPA (cost per acquisition)
CPA = spend / conversions. A conversion is a completed online purchase tracked by GA4 and deduplicated by order ID.
Do not count add-to-cart or sign-ups as conversions.

## ROAS (return on ad spend)
ROAS = revenue / spend, using revenue attributed to the channel under the agreed attribution model.
Report ROAS as a multiple, for example 4.2x.

## CTR (click-through rate)
CTR = clicks / impressions.

## Pacing
Pacing = month-to-date spend / (monthly budget x share of the month elapsed). Pacing between 95% and 105% is on track.
Above 110% is overspending and needs a budget review the same day.

## MER (marketing efficiency ratio)
MER = total revenue from all sources / total marketing spend. MER is the north-star efficiency metric for leadership
because it does not depend on any attribution model.
""",
"measurement_plan_2026.md": """# Measurement plan 2026

## Business goals
Grow online revenue 25% year over year while keeping marketing efficient.

## Targets
- Blended ROAS target: 4.0x.
- Blended CPA target: $38.
- MER target: 5.0x for the full year.

## Tracking
- GA4 and Google Tag Manager on every page; purchase events deduplicated by order ID.
- UTM convention: utm_source = platform, utm_medium = paid_search / paid_social / programmatic / ctv,
  utm_campaign = campaign name in lowercase with underscores.
- Platform pixels (Meta, TikTok) are used for optimization, but GA4 is the source of truth for reporting.

## Attribution
Reporting uses GA4 data-driven attribution. Platform-reported conversions are shown for reference only.
CTV and upper-funnel programmatic are judged on reach, frequency and brand search lift, not last-click CPA.

## Data quality
Every dashboard runs daily QA checks: spend reconciliation against platform invoices (tolerance 2%),
conversion reconciliation against GA4 (tolerance 10%), and anomaly alerts on day-over-day changes above 40%.
""",
"qa_incident_log.md": """# QA incident log

## INC-2026-009: TikTok API outage (September 22-23, 2026)
The TikTok Ads API returned errors for two days, so TikTok spend and conversions for September 22-23 are missing.
Impact: TikTok totals for the week of September 21 are understated. Status: open, backfill requested from TikTok.

## INC-2026-014: Meta pixel double-fire (October 14-16, 2026)
A site release on October 14 loaded the Meta pixel twice on the order confirmation page. Meta-reported conversions
were inflated by about 38% for October 14-16. GA4 was not affected. Detected by the daily anomaly alert
(day-over-day conversions +41%). Fix: duplicate tag removed in Google Tag Manager on October 16.
Guidance: exclude October 14-16 Meta conversions from CPA trend analysis and bid optimization.

## INC-2026-017: Google Ads conversion import lag (November 3, 2026)
Offline conversion imports ran 36 hours late. Data caught up by November 5. No permanent impact.
""",
"creative_test_results.md": """# Creative test results

## Test CT-07: CTA button color (Meta and Google Display, August 2026)
Orange "Shop the drop" button vs. blue button, 50/50 split, 21 days, about 410,000 impressions per arm.
Result: the orange button lifted conversion rate by 18% (p < 0.05). Decision: orange is the default CTA color.

## Test CT-09: TikTok video length (September 2026)
15-second vs. 30-second creator videos. 15-second videos had 24% higher completion rate and 11% lower CPA.
Decision: lead with 15-second cuts; keep 30-second cuts for retargeting.

## Test CT-11: Landing page (October 2026)
Product-grid landing page vs. single-hero landing page for Nonbrand - Jackets. No significant difference
in conversion rate after 3 weeks (+2%, p = 0.41). Decision: keep the product grid; test hero copy next.
""",
"playbook_search.md": """# Channel playbook: Google Search

- Brand campaigns protect branded search; expect the lowest CPA of any campaign.
- Nonbrand campaigns (Jackets, Boots) drive new customers. Bid strategy: target ROAS at 3.5x, reviewed weekly.
- Negative keyword review every Monday. Search term report reviewed for waste above $200 a week.
- If nonbrand CPA is more than 20% above target for two weeks, cut bids 10% and review search terms.
""",
"playbook_social.md": """# Channel playbook: Meta and TikTok

- Meta Prospecting uses broad targeting with Advantage+ placements; Retargeting covers 30-day site visitors.
- Refresh creative every 3 weeks or when frequency passes 3.0 in prospecting.
- TikTok runs Spark Ads with creators; lead with 15-second videos (see creative test CT-09).
- Judge social on GA4 conversions, not platform-reported conversions.
""",
"playbook_programmatic_ctv.md": """# Channel playbook: programmatic and CTV

- DV360 contextual targets outdoor and hiking content; in-market audiences target recent gear shoppers.
- CTV runs on Yahoo DSP for holiday awareness, launched October 15, 2026.
- Success metrics for CTV: reach, frequency 2-4 per week, and lift in branded search volume.
- Do not cut CTV based on last-click CPA; it is an upper-funnel channel.
""",
"holiday_plan_2026.md": """# Holiday plan 2026

## Budget
Total November budget is $210,000, ramping spend about 50% from November 1 to Black Friday (November 27, 2026).
Split: Google Search 35%, Meta 30%, Programmatic 15%, TikTok 10%, CTV 10%.

## Key dates
- November 13: early-access sale for email subscribers.
- November 27: Black Friday. November 30: Cyber Monday.

## Guardrails
Pause any campaign whose CPA is above $60 for three days in a row. Check pacing daily from November 20.
""",
}


def main():
    rng = np.random.default_rng(11)
    DOCS.mkdir(parents=True, exist_ok=True)
    for f in DOCS.glob("*.md"):
        f.unlink()
    for name, text in STATIC_DOCS.items():
        (DOCS / name).write_text(text)
    con = build_db(rng)
    n = weekly_reports(con)
    rows = con.execute("select count(*), round(sum(spend)) from campaign_daily").fetchone()
    con.close()
    print(f"docs: {len(STATIC_DOCS) + n}  campaign_daily rows: {rows[0]}  total spend: ${rows[1]:,.0f}")


if __name__ == "__main__":
    main()
