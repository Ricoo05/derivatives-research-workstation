# Real market data

These are public US government interest-rate datasets, used to validate the rates code against
observed curves. They are real data, not synthetic, and are labelled as such wherever they are
used. Nothing here is a live feed; the files are fixed snapshots.

## treasury-par-2025.csv

- Source: US Department of the Treasury, Daily Treasury Par Yield Curve Rates, calendar year 2025.
- URL: https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/2025/all?type=daily_treasury_yield_curve&field_tdr_date_value=2025&page&_format=csv
- Retrieved: 2026-12-20. The server's Last-Modified header was 2026-12-09.
- Stored unmodified. SHA-256: cf2fa3da7f160384b63d2ead698532b1d76cd9f789ce4911e2304db85b14e6d5
- Contents: 249 trading days. Par yields in percent on a bond-equivalent basis for 1, 1.5, 2, 3, 4 and 6 months and for 1, 2, 3, 5, 7, 10, 20 and 30 years. The 1.5-month column begins in February 2025.
- Treasury derives these from indicative bid-side prices of on-the-run securities with a monotone convex spline.
- Works of the US federal government are generally in the public domain in the United States.

## gsw-2025.csv

- Source: Board of Governors of the Federal Reserve System, "The U.S. Treasury Yield Curve: 1961 to the Present" (Gürkaynak, Sack and Wright, 2007), file feds200628.csv.
- URL: https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv
- Retrieved: 2026-12-20. The server's Last-Modified header was 2026-12-15. The full file's SHA-256 was cc9264cb2442fcfad2cce2dd17bc65e668c5a9374a0f9441e87e8e7236475253.
- The file itself says: "This is not an official Federal Reserve statistical release. Because this is a staff research product and not an official statistical release, it is subject to delay, revision, or methodological changes without advance notice."
- Extract: the 2025 trading days, with Svensson parameters BETA0-BETA3, TAU1 and TAU2. It also keeps continuously compounded zero yields SVENY01-30 and coupon-equivalent par yields SVENPY01-30, all in percent. Holiday rows with no values are dropped. Values are copied unmodified. The extract's SHA-256 is 75abdaf7632e551a9b3e18c0634eb7e889ab5d3a95c073ee928085c76321ef2a.
- Before any public redistribution, check the Federal Reserve Board's website terms.
