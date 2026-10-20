"""Headline-drift model.

Findings from research:
- Each headline causes a roughly linear price drift over the ~10 bars after it
  prints, then stops. The drift depends on the headline template (company name
  and numbers stripped), not on the $ / % magnitude.
- Each session's stock belongs to a "main" sector: the sector with the most distinct
  companies in its headlines (2-4 companies). Headlines about the usual 1 off-sector
  company have ~zero effect.
- Drift scales with the session's volatility (about 1.4x per-bar log-return std).

So a headline at bar t still has (t + RAMP - HALFWAY) / RAMP of its drift left to
play out after bar 49. We sum relevance-weighted template effects by that fraction.

FinalModel adds what else survived cross-validation:
- The price move not explained by headlines slowly mean-reverts (level) and has
  slight 3-bar momentum.
- Volatility is estimated as the mean of close-to-close and Garman-Klass (high/low).
- Sharpe-optimal sizing mu / Var, where Var grows with the signal (stronger news
  sessions are riskier): pred = mu / (vol^2 * (1 + K * (mu / vol)^2)).
"""

import re
from collections import Counter

import numpy as np
import pandas as pd

import sessions

RAMP = 10
HALFWAY = sessions.HALFWAY_BAR

# Company-name suffix -> sector. Recovered from which suffixes co-occur in sessions.
SECTORS = {
    "finance": "Advisors Asset Capital Financial Holdings Investments Partners Securities",
    "health": "Biopharma Biosciences Biotech Diagnostics Genomics Pharmaceuticals Sciences Therapeutics",
    "tech": "Computing Devices Labs Microchips Networks Software Systems Technologies",
    "energy": "Energy Fuels Grid Industries Power Renewables Resources Solutions",
    "consumer": "Brands Commerce Goods Marketplace Outlets Retail Stores Trading",
}
_SUFFIX_SECTOR = {w: s for s, words in SECTORS.items() for w in words.split()}

_SLOTS = {
    "SEG": "automated logistics|cloud infrastructure|data analytics|digital payments|enterprise software|"
           "precision manufacturing|process automation|renewable storage|supply chain optimization|wireless connectivity",
    "REG": "Asia Pacific|Central Europe|Europe|Latin America|Middle East|North America|Scandinavia|Southeast Asia",
    "PART": "a global retailer|a leading cloud platform|a major logistics provider|a multinational manufacturer|"
            "a national infrastructure agency|a top-tier research institute|an international consortium",
    "CONF": "Annual Industry Forum|Capital Markets Day|Corporate Strategy Symposium|Emerging Markets Forum|"
            "Global Innovation Summit|Tech Leadership Conference",
}

_COMPANY = re.compile(r"^(?:[A-Z][\w&.'-]*\s)+")


def template(headline: str) -> str:
    rest = _COMPANY.sub("", headline)
    rest = re.sub(r"\$[\d.]+[MBK]", "$X", rest)
    rest = re.sub(r"\d+(\.\d+)?%", "N%", rest)
    for name, words in _SLOTS.items():  # segment/region/partner/venue don't change the effect
        rest = re.sub(words, name, rest)
    return rest


def company(headline: str) -> str:
    return " ".join(headline.split()[:2])


def sector(headline: str) -> str | None:
    return _SUFFIX_SECTOR.get(headline.split()[1])


def relevance(headlines) -> dict[str, float]:
    """Weight per sector: 1 for the main sector, split evenly on ties, 0 otherwise."""
    comps = {company(h): sector(h) for h in headlines}
    counts = Counter(s for s in comps.values() if s is not None)
    if not counts:
        return {}
    top = max(counts.values())
    main = [s for s, c in counts.items() if c == top]
    return {s: 1.0 / len(main) for s in main}


def volatility(close) -> float:
    return float(np.diff(np.log(close)).std())


def fit_effects(session_ids=None, shrink: float = 50.0, main_only: bool = True) -> pd.Series:
    """Mean 10-bar drift after each template, in units of session volatility.

    With main_only, only headlines about the session's main sector (as identified from
    the first half, like out-of-sample) are used, weighted by their relevance.
    """
    h = sessions.get_ins_full_headlines()
    b = sessions.get_ins_full_bars()
    if session_ids is not None:
        h = h[h.session.isin(session_ids)]
    lp = b.pivot(index="session", columns="bar_ix", values="close").apply(np.log)
    lpv = lp.to_numpy()
    vol = pd.Series(np.diff(lpv[:, : HALFWAY + 1], axis=1).std(1), index=lp.index)

    first = h[h.bar_ix <= HALFWAY].groupby("session").headline.agg(list)
    rel = first.map(relevance)
    h = h[(h.bar_ix >= 1) & (h.bar_ix <= 99 - RAMP)].copy()
    h["w"] = 1.0
    if main_only:
        h["w"] = [rel.get(s, {}).get(sector(t), 0.0) for s, t in zip(h.session, h.headline)]
        h = h[h.w > 0]

    rows = lp.index.get_indexer(pd.Index(h.session))
    h["drift"] = (lpv[rows, h.bar_ix + RAMP] - lpv[rows, h.bar_ix - 1]) / vol.reindex(h.session).values
    # Demean so the market-wide drift isn't attributed to headlines.
    h["drift"] -= np.average(h["drift"], weights=h["w"])
    h["tmpl"] = h.headline.map(template)
    h["wd"] = h.w * h.drift
    g = h.groupby("tmpl")[["wd", "w"]].sum()
    return g["wd"] / (g["w"] + shrink)


def make_predictor(effects: pd.Series, vol_power: float = 1.0, use_sectors: bool = True):
    """vol_power scales the prediction by vol**vol_power (effects are in vol units)."""
    eff = effects.to_dict()

    def headline_drift(row: pd.Series) -> float:
        rel = relevance(row["headlines"])
        score = 0.0
        for bar, hl in zip(row["headline_bars"], row["headlines"]):
            remaining = (bar + RAMP - HALFWAY) / RAMP
            if remaining > 0:
                w = rel.get(sector(hl) or "", 0.0) if use_sectors else 1.0
                score += w * eff.get(template(hl), 0.0) * min(remaining, 1.0)
        return score * volatility(row["close"]) ** vol_power

    return headline_drift


def garman_klass(row: pd.Series) -> float:
    o, h, l, c = (np.log(np.asarray(row[k])) for k in ("open", "high", "low", "close"))
    var = (0.5 * (h - l) ** 2 - (2 * np.log(2) - 1) * (c - o) ** 2).mean()
    return float(np.sqrt(max(var, 0.0)))


class FinalModel:
    FEATURES = ("score", "resid_level", "resid_mom3")

    def __init__(self, K: float = 0.1, effects: str = "template"):
        self.K = K
        self.effects_kind = effects

    def features(self, row: pd.Series) -> tuple[np.ndarray, float, float]:
        """(features in vol units, close-to-close vol, sizing vol)."""
        close = np.log(np.asarray(row["close"]))
        vc = float(np.diff(close).std())
        rel = relevance(row["headlines"])
        t = np.arange(len(close))
        expected = np.zeros(len(close))  # headline-implied log-price path
        score = 0.0
        for bar, hl in zip(row["headline_bars"], row["headlines"]):
            e = rel.get(sector(hl) or "", 0.0) * self.eff.get(template(hl), 0.0)
            if e == 0.0:
                continue
            expected += e * vc * np.clip((t - bar + 0.5) / RAMP, 0, 1)
            score += e * min(max((bar + RAMP - 0.5 - HALFWAY) / RAMP, 0.0), 1.0)
        resid = close - expected
        x = np.array([score, (resid[-1] - resid[0]) / vc, (resid[-1] - resid[-4]) / vc])
        return x, vc, (vc + garman_klass(row)) / 2

    def fit(self, session_ids=None) -> "FinalModel":
        if self.effects_kind == "classifier":
            from classifier import HeadlineClassifier
            self.eff = HeadlineClassifier().fit(session_ids).effect_table().to_dict()
        else:
            self.eff = fit_effects(session_ids).to_dict()
        df = sessions.get_ins_data()
        if session_ids is not None:
            df = df.loc[np.sort(session_ids)]
        feats = [self.features(r) for _, r in df.iterrows()]
        X = np.array([f[0] for f in feats])
        vc = np.array([f[1] for f in feats])
        vh = np.array([f[2] for f in feats])
        # Weighted least squares: target return / vh, features scaled by vc / vh.
        w = (vc / vh)[:, None]
        self.coef = np.linalg.lstsq(X * w, df["returns"].to_numpy() / vh, rcond=None)[0]
        return self

    def predict(self, row: pd.Series) -> float:
        x, vc, vh = self.features(row)
        z = float(x @ self.coef)  # expected return in units of vc
        return z * vc / (vh**2 * (1 + self.K * z**2))

    def predictor(self):
        def final_model(row: pd.Series) -> float:
            return self.predict(row)

        return final_model


def held_out_sharpe(predictor, df: pd.DataFrame) -> float:
    p = df.apply(predictor, axis=1)
    pnl = p * df["returns"]
    return float(np.sqrt(252) * pnl.mean() / pnl.std())


def halves(seed: int = 0):
    ids = sessions.get_ins_data().index.to_numpy().copy()
    np.random.default_rng(seed).shuffle(ids)
    return ids[: len(ids) // 2], ids[len(ids) // 2 :]


if __name__ == "__main__":
    df = sessions.get_ins_data()
    a, b = halves()
    variants = {
        "no sectors, raw vol":        dict(main_only=False, use_sectors=False, vol_power=1),
        "sectors, x vol":             dict(main_only=True, use_sectors=True, vol_power=1),
        "sectors, flat (vol^0)":      dict(main_only=True, use_sectors=True, vol_power=0),
        "sectors, / vol (vol^-1)":    dict(main_only=True, use_sectors=True, vol_power=-1),
    }
    effects = {train[0]: (fit_effects(train, main_only=True), fit_effects(train, main_only=False))
               for train in (a, b)}
    for name, v in variants.items():
        out = []
        for train, test in ((a, b), (b, a)):
            e = effects[train[0]][0 if v["main_only"] else 1]
            pred = make_predictor(e, vol_power=v["vol_power"], use_sectors=v["use_sectors"])
            out.append(held_out_sharpe(pred, df.loc[np.sort(test)]))
        print(f"{name:26} held-out Sharpe: {out[0]:.2f} / {out[1]:.2f}   mean {np.mean(out):.2f}")
