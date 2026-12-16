# Measurement plan 2026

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
