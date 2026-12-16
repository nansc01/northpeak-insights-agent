# QA incident log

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
