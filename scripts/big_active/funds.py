"""Fund list for the Big Active Tracker. Hand-edit this file to add or drop funds.

Every fund here publishes its FULL holdings every day (US Rule 6c-11 transparent active ETFs).
Not here, on purpose:
  - Fidelity's stock-picking ETFs (FBCG, FMAG, FGRO...) are semi-transparent: monthly holdings only.
  - T. Rowe Price: holdings sit behind a keyed API; not wired up.
  - Dimensional / Avantis: no public daily file found yet (systematic anyway).
  - Canadian-listed active ETFs: Canadian rules only require quarterly/semi-annual disclosure and
    no major issuer we checked posts daily full holdings. Canada is covered through the Canadian
    stocks these managers hold and trade.

Fields
  ticker   ETF ticker
  issuer   short issuer name (used for grouping)
  focus    Large / Mid / Small / Global / Intl / Thematic / Income
  style    'Discretionary' (stock pickers) or 'Systematic' (quant / rule-based rotation)
  src      adapter name in sources.py
  id       adapter-specific id (JPM cusip, iShares product id + slug, Janus slug)
"""

FUNDS = [
    # ---- Capital Group (American Funds managers) ----
    dict(ticker="CGGR", issuer="Capital Group", focus="Large",  style="Discretionary", src="capgroup"),
    dict(ticker="CGDV", issuer="Capital Group", focus="Large",  style="Discretionary", src="capgroup"),
    dict(ticker="CGUS", issuer="Capital Group", focus="Large",  style="Discretionary", src="capgroup"),
    dict(ticker="CGCV", issuer="Capital Group", focus="Large",  style="Discretionary", src="capgroup"),
    dict(ticker="CGGG", issuer="Capital Group", focus="Large",  style="Discretionary", src="capgroup"),
    dict(ticker="CGVV", issuer="Capital Group", focus="Large",  style="Discretionary", src="capgroup"),
    dict(ticker="CGMM", issuer="Capital Group", focus="Small/Mid", style="Discretionary", src="capgroup"),
    dict(ticker="CGBL", issuer="Capital Group", focus="Balanced", style="Discretionary", src="capgroup"),
    dict(ticker="CGGO", issuer="Capital Group", focus="Global", style="Discretionary", src="capgroup"),
    dict(ticker="CGGE", issuer="Capital Group", focus="Global", style="Discretionary", src="capgroup"),
    dict(ticker="CGDG", issuer="Capital Group", focus="Global", style="Discretionary", src="capgroup"),
    dict(ticker="CGNG", issuer="Capital Group", focus="Global", style="Discretionary", src="capgroup"),
    dict(ticker="CGXU", issuer="Capital Group", focus="Intl",   style="Discretionary", src="capgroup"),
    dict(ticker="CGIE", issuer="Capital Group", focus="Intl",   style="Discretionary", src="capgroup"),
    dict(ticker="CGIC", issuer="Capital Group", focus="Intl",   style="Discretionary", src="capgroup"),

    # ---- JPMorgan ----
    dict(ticker="JGRO", issuer="JPMorgan", focus="Large",  style="Discretionary", src="jpm", id="46654Q609"),
    dict(ticker="JAVA", issuer="JPMorgan", focus="Large",  style="Discretionary", src="jpm", id="46641Q167"),
    dict(ticker="JPEF", issuer="JPMorgan", focus="Large",  style="Discretionary", src="jpm", id="46654Q781"),
    dict(ticker="JTEK", issuer="JPMorgan", focus="Thematic", style="Discretionary", src="jpm", id="46654Q732"),
    dict(ticker="JEPI", issuer="JPMorgan", focus="Income", style="Discretionary", src="jpm", id="46641Q332"),
    dict(ticker="JEPQ", issuer="JPMorgan", focus="Income", style="Discretionary", src="jpm", id="46654Q203"),
    dict(ticker="JMEE", issuer="JPMorgan", focus="Small/Mid", style="Systematic", src="jpm", id="46641Q118"),
    dict(ticker="JPSV", issuer="JPMorgan", focus="Small",  style="Discretionary", src="jpm", id="46654Q708"),
    dict(ticker="JGLO", issuer="JPMorgan", focus="Global", style="Discretionary", src="jpm", id="46654Q740"),
    dict(ticker="JIG",  issuer="JPMorgan", focus="Intl",   style="Discretionary", src="jpm", id="46641Q324"),
    dict(ticker="JIVE", issuer="JPMorgan", focus="Intl",   style="Discretionary", src="jpm", id="46654Q757"),

    # ---- BlackRock / iShares active ----
    dict(ticker="BAI",  issuer="BlackRock", focus="Thematic", style="Discretionary", src="ishares", id="339081/ishares-a-i-innovation-and-tech-active-etf"),
    dict(ticker="BLCR", issuer="BlackRock", focus="Large",    style="Discretionary", src="ishares", id="333889/ishares-large-cap-core-active-etf"),
    dict(ticker="BFLX", issuer="BlackRock", focus="Large",    style="Discretionary", src="ishares", id="350747/ishares-flexible-equity-active-etf"),
    dict(ticker="BLCV", issuer="BlackRock", focus="Large",    style="Discretionary", src="ishares", id="331795/ishares-large-cap-value-active-etf"),
    dict(ticker="IDEF", issuer="BlackRock", focus="Thematic", style="Discretionary", src="ishares", id="343529/ishares-defense-industrials-and-tech-active-etf"),
    dict(ticker="BILT", issuer="BlackRock", focus="Thematic", style="Discretionary", src="ishares", id="345073/ishares-infrastructure-active-etf"),
    dict(ticker="DYNF", issuer="BlackRock", focus="Large",    style="Systematic",    src="ishares", id="307283/ishares-u-s-equity-factor-rotation-active-etf"),
    dict(ticker="THRO", issuer="BlackRock", focus="Large",    style="Systematic",    src="ishares", id="325384/ishares-u-s-thematic-rotation-active-etf"),

    # ---- ARK ----
    dict(ticker="ARKK", issuer="ARK", focus="Thematic", style="Discretionary", src="ark", id="ARK_INNOVATION_ETF_ARKK_HOLDINGS"),
    dict(ticker="ARKW", issuer="ARK", focus="Thematic", style="Discretionary", src="ark", id="ARK_NEXT_GENERATION_TECHNOLOGY_ETF_ARKW_HOLDINGS"),
    dict(ticker="ARKG", issuer="ARK", focus="Thematic", style="Discretionary", src="ark", id="ARK_GENOMIC_REVOLUTION_ETF_ARKG_HOLDINGS"),
    dict(ticker="ARKQ", issuer="ARK", focus="Thematic", style="Discretionary", src="ark", id="ARK_AUTONOMOUS_TECH._&_ROBOTICS_ETF_ARKQ_HOLDINGS"),
    dict(ticker="ARKF", issuer="ARK", focus="Thematic", style="Discretionary", src="ark", id="ARK_BLOCKCHAIN_&_FINTECH_INNOVATION_ETF_ARKF_HOLDINGS"),
    dict(ticker="ARKX", issuer="ARK", focus="Thematic", style="Discretionary", src="ark", id="ARK_SPACE_&_DEFENSE_INNOVATION_ETF_ARKX_HOLDINGS"),

    # Janus Henderson JMID/JSML left out: ~$20M funds, too small to matter (adapter kept in sources.py).
]
