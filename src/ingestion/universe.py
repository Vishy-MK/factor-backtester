"""The trading universe.

IMPORTANT — SURVIVORSHIP BIAS
-----------------------------
This is a *static, present-day* list of large and mid-cap US names.  Any company
that was liquid in 2012 but has since been acquired, delisted or gone to zero is
absent.  That biases every backtest run on this universe upwards, because the
constituent list is conditioned on having survived to today.

We do not silently paper over this.  The honest fixes are (a) a vendor
point-in-time index-membership file (CRSP, Compustat, Bloomberg), or (b) a
reconstructed index membership history.  Both are documented follow-ups; see
the README.  What this module *does* get right is that a name is only tradable
on dates where its price history actually exists, so late IPOs are not
back-filled into the early sample.
"""

from __future__ import annotations

# ~260 liquid US listings spanning every GICS sector.  Kept deliberately broad
# so that cross-sectional ranks have enough names per date to form a decile.
UNIVERSE: list[str] = [
    # Information technology
    "AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CRM", "AMD", "ADBE", "CSCO", "ACN",
    "TXN", "QCOM", "INTU", "IBM", "NOW", "AMAT", "MU", "ADI", "LRCX", "KLAC",
    "SNPS", "CDNS", "PANW", "ANET", "ROP", "FTNT", "MSI", "APH", "NXPI", "MCHP",
    "TEL", "GLW", "HPQ", "HPE", "STX", "WDC", "SWKS", "TER", "ON", "ZBRA",
    "KEYS", "TYL", "PTC", "ANSS", "AKAM", "JNPR", "NTAP", "FFIV", "IT", "CTSH",
    "EPAM", "GEN", "JKHY", "VRSN", "MPWR",
    # Communication services
    "GOOGL", "META", "NFLX", "CMCSA", "DIS", "T", "VZ", "TMUS", "CHTR", "EA",
    "TTWO", "OMC", "IPG", "LYV", "WBD", "PARA", "FOXA", "NWSA", "MTCH",
    # Consumer discretionary
    "AMZN", "TSLA", "HD", "MCD", "NKE", "LOW", "SBUX", "TJX", "BKNG", "ORLY",
    "AZO", "CMG", "MAR", "HLT", "GM", "F", "ROST", "YUM", "DHI", "LEN",
    "NVR", "PHM", "APTV", "BBY", "DRI", "EBAY", "EXPE", "GRMN", "KMX", "LKQ",
    "LVS", "MGM", "POOL", "RCL", "CCL", "NCLH", "TSCO", "ULTA", "WYNN", "WHR",
    # Consumer staples
    "PG", "KO", "PEP", "COST", "WMT", "PM", "MO", "MDLZ", "CL", "KMB",
    "GIS", "STZ", "SYY", "KR", "HSY", "K", "CHD", "CLX", "MKC", "TSN",
    "CAG", "CPB", "HRL", "SJM", "TAP", "DG", "DLTR", "KDP", "MNST",
    # Health care
    "LLY", "UNH", "JNJ", "ABBV", "MRK", "TMO", "ABT", "PFE", "DHR", "AMGN",
    "BMY", "GILD", "ISRG", "VRTX", "SYK", "BSX", "MDT", "CI", "ELV", "REGN",
    "ZTS", "CVS", "HCA", "MCK", "BDX", "EW", "IQV", "A", "IDXX", "RMD",
    "BAX", "ZBH", "WAT", "MTD", "HOLX", "DGX", "LH", "COO", "STE", "CAH",
    "BIIB", "MRNA", "INCY", "CTLT", "UHS", "DVA", "TFX",
    # Financials
    "BRK-B", "JPM", "V", "MA", "BAC", "WFC", "GS", "MS", "SPGI", "BLK",
    "AXP", "SCHW", "C", "CB", "MMC", "PGR", "AON", "ICE", "CME", "USB",
    "PNC", "TFC", "COF", "BK", "TRV", "AIG", "MET", "PRU", "AFL", "ALL",
    "DFS", "STT", "NTRS", "FITB", "HBAN", "RF", "KEY", "CFG", "MTB", "ZION",
    "L", "CINF", "GL", "RJF", "AMP", "MCO", "MSCI", "NDAQ",
    # Industrials
    "GE", "CAT", "RTX", "HON", "UNP", "BA", "DE", "LMT", "UPS", "ADP",
    "ETN", "ITW", "NOC", "GD", "CSX", "NSC", "EMR", "PH", "CMI", "PCAR",
    "FDX", "WM", "RSG", "CTAS", "PAYX", "FAST", "ODFL", "VRSK", "AME", "ROK",
    "DOV", "IEX", "XYL", "SWK", "PNR", "ALLE", "MAS", "JCI", "TT", "CARR",
    "OTIS", "HWM", "TXT", "LHX", "EXPD", "CHRW", "JBHT", "URI", "GWW",
    # Energy
    "XOM", "CVX", "COP", "EOG", "SLB", "MPC", "PSX", "VLO", "OXY", "WMB",
    "KMI", "OKE", "HAL", "BKR", "DVN", "FANG", "HES", "APA", "MRO", "CTRA",
    # Materials
    "LIN", "APD", "SHW", "ECL", "FCX", "NEM", "NUE", "DOW", "DD", "PPG",
    "VMC", "MLM", "IP", "PKG", "BALL", "AMCR", "CF", "MOS", "ALB", "STLD",
    "EMN", "LYB", "IFF",
    # Utilities
    "NEE", "DUK", "SO", "D", "AEP", "SRE", "EXC", "XEL", "ED", "PEG",
    "WEC", "ES", "AWK", "DTE", "PPL", "AEE", "CMS", "CNP", "FE", "ATO",
    "EIX", "PCG", "NI", "LNT", "EVRG",
    # Real estate
    "PLD", "AMT", "EQIX", "CCI", "PSA", "SPG", "O", "WELL", "DLR", "AVB",
    "EQR", "VTR", "ESS", "MAA", "UDR", "ARE", "BXP", "HST", "IRM", "KIM",
    "REG", "FRT", "CPT", "EXR",
]

# Auxiliary series that are downloaded alongside the universe but are never
# eligible for the portfolio -- they are benchmarks / risk-free proxies.
AUXILIARY: list[str] = ["SPY", "BIL"]


def get_universe(size: int | None = None) -> list[str]:
    """Return the (de-duplicated) universe, optionally truncated to ``size``.

    Truncation keeps the declaration order above, which is sector-blocked, so a
    small ``size`` would be sector-concentrated.  We therefore stride through
    the list instead of taking a head slice, preserving sector balance.
    """
    seen: list[str] = []
    for ticker in UNIVERSE:
        if ticker not in seen:
            seen.append(ticker)
    if size is None or size >= len(seen):
        return seen
    step = len(seen) / size
    return [seen[int(i * step)] for i in range(size)]
