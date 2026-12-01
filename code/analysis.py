"""Functions of the analysis notebooks (02 to 07), grouped by the notebook that first uses them."""
import numpy as np
import pandas as pd
from scipy.stats import norm

from helpers import (ALPHA, AR_WIN, B_BOOT, CI_LEVEL, DATA, EST_WIN, EVENTS_FROM, GLOBAL_ENTRY_HISTORY,
                     GLOBAL_MAX_STALE_DAYS, INNER_FOLDS, INVALID_CLOSES, ISR_SUNDAY_TRADING_END,
                     ISR_TWO_SESSION_WEEKDAY, LONG_GAP_DAYS, MDE_POWER, MIN_EST_DAYS, MIN_GLOBAL, NORMAL_EXCL,
                     N_GROUP_PERM, N_PLACEBO_TEST, OUTCOME_DAYS, OVERLAP_DROP, PLACEBO_MIN_PAIRS, PLACEBO_RADIUS,
                     POL_EXCL, PRE_VOL_WIN, PURGE_DAYS, P_MAIN, P_SEC, SAMPLE_END, SEED, STALE_ZERO_RUN, TICKERS,
                     VOL_DDOF, load_external, load_prices)

ANALYSIS_GROUPS = ("election", "crisis", "planned")
CRISIS_LABELS = {"1": "crisis", "0": "planned"}            # is_crisis / new_is_crisis -> group
QUANTILES = {f"q{P_MAIN * 100:.0f}": P_MAIN, f"q{P_SEC * 100:.0f}": P_SEC}
FACTORS = ("g", "g_lag", "w", "w_lag")                     # regressors of the market model, besides the constant
MODELS = {"main": FACTORS, "external": ("w", "w_lag")}     # main model; robustness: external factor only


# ----------------------------------------------------------------------------------------------------
# Trading calendar, robustness sets and overlap (02)
# ----------------------------------------------------------------------------------------------------

def in_invalid_span(country, start, end=None):
    """True where the date (or the period [start, end]) touches a span of INVALID_CLOSES of the country."""
    start = pd.DatetimeIndex(start)
    end = start if end is None else pd.DatetimeIndex(end)
    out = np.zeros(len(start), dtype=bool)
    for s0, s1 in INVALID_CLOSES.get(country, []):
        out |= (start <= pd.Timestamp(s1)) & (end >= pd.Timestamp(s0))
    return out


def valid_closes(prices, country):
    """Closes of the index without INVALID_CLOSES and without the repeated closes of a run of at least STALE_ZERO_RUN
    zero returns (the first close of the run and a single zero return are kept). Its dates are the trading calendar."""
    s = prices[TICKERS[country]].dropna()
    s = s[~in_invalid_span(country, s.index)]
    zero = s.eq(s.shift())
    return s[~(zero & zero.groupby((~zero).cumsum()).transform("sum").ge(STALE_ZERO_RUN))]


def calendar_position(calendar, dates):
    """Position on `calendar` of the first trading day on or after each date (NaN if none)."""
    dates = pd.to_datetime(pd.Series(dates)).to_numpy()
    pos = np.searchsorted(calendar.to_numpy(), dates).astype(float)
    pos[(pos >= len(calendar)) | pd.isna(dates)] = np.nan
    return pos


def load_robustness_sets():
    return pd.read_csv(DATA / "robustness_sets.csv", dtype=str, keep_default_na=False)


def overlap_flags(events):
    """Among the eligible events of each country, the later of two day 0s at most OVERLAP_DROP trading days apart is
    dropped. Ties and chains of three have no rule: the function stops."""
    drop = pd.Series(False, index=events.index)
    for country, g in events[events["eligible"]].sort_values("day0_pos").groupby("country"):
        gap = np.diff(g["day0_pos"].to_numpy())
        close = gap <= OVERLAP_DROP
        if (gap == 0).any() or (close[1:] & close[:-1]).any():
            raise ValueError(f"{country}: events on the same day 0 or a chain of overlaps")
        drop[g.index[np.r_[False, close]]] = True
    return drop


def apply_robustness_set(events, set_name, outcomes=None):
    """Analysis events of one robustness set ('main' = main labels), from the events table of 02.

    Eligible = eligible in 02 and, if `outcomes` (03) is given, in 03. The set's 'drop' rows are removed, 'relabel'
    rows change group, a new trigger date swaps in the event's row of that variant; ambiguous rows that the set does
    not relabel are left out. crisis follows the group and the overlap rule is applied again."""
    if outcomes is not None:
        ok = outcomes.set_index(["event_id", "variant"])["eligible"].astype(bool)
        events = events.assign(eligible=events["eligible"].astype(bool).to_numpy()
                               & ok.reindex(pd.MultiIndex.from_frame(events[["event_id", "variant"]])).to_numpy())
    ev = events[events["variant"] == "main"]
    if set_name != "main":
        rs = load_robustness_sets()
        rs = rs[rs["set"] == set_name]
        if rs.empty:
            raise ValueError(f"unknown robustness set {set_name!r}")
        relabel = rs[rs["action"] == "relabel"]
        new_day0 = relabel.loc[relabel["new_trigger_date"] != "", "event_id"]
        alt = events[(events["variant"] == set_name) & events["event_id"].isin(new_day0)]
        if len(alt) != len(new_day0):
            raise ValueError(f"{set_name}: events table lacks the alternative day-0 rows")
        dropped = rs.loc[rs["action"] == "drop", "event_id"]
        ev = pd.concat([ev[~ev["event_id"].isin(dropped) & ~ev["event_id"].isin(new_day0)],
                        alt])
        ev = ev.assign(group=ev["event_id"].map(relabel.set_index("event_id")["new_is_crisis"].map(CRISIS_LABELS))
                       .fillna(ev["group"]))
    ev = ev[ev["group"].isin(ANALYSIS_GROUPS)].reset_index(drop=True)
    ev["crisis"] = (ev["group"] == "crisis").astype(int)
    ev["overlap_drop"] = overlap_flags(ev)
    return ev.sort_values(["country", "day0", "event_id"]).reset_index(drop=True)


def analysis_sample(events, outcomes, set_name="main", groups=ANALYSIS_GROUPS):
    """Events of one set in `groups`, eligible in 02 and 03 and kept by the overlap rule, with their outcomes."""
    t = apply_robustness_set(events, set_name, outcomes)
    t = t[t["eligible"] & ~t["overlap_drop"] & t["group"].isin(groups)]
    return t.merge(outcomes.drop(columns=["country", "eligible"]), on=["event_id", "variant"],
                   validate="one_to_one").reset_index(drop=True)


# ----------------------------------------------------------------------------------------------------
# Returns, factors, market model and outcomes (03)
# ----------------------------------------------------------------------------------------------------

def day_class(country, dates):
    """'monday' for an Israeli Monday while TASE traded on Sunday (a two-session return), 'other' for the other
    Israeli days, 'all' elsewhere."""
    dates = pd.DatetimeIndex(dates)
    if country != "ISR":
        return np.full(len(dates), "all", dtype=object)
    two = (dates.weekday == ISR_TWO_SESSION_WEEKDAY) & (dates <= pd.Timestamp(ISR_SUNDAY_TRADING_END))
    return np.where(two, "monday", "other").astype(object)


def span_returns(closes, t, s, entry=None):
    """ln P(t*) - ln P(s*) for the spans from s to t, with x* the last close of `closes` at or before x. NaN if s* is
    missing, more than GLOBAL_MAX_STALE_DAYS calendar days before s, or before `entry`."""
    cal, logp = closes.index.to_numpy(), np.log(closes.to_numpy())
    it, i_s = (np.searchsorted(cal, x, side="right") - 1 for x in (t, s))
    s_star = cal[np.maximum(i_s, 0)]
    ok = (i_s >= 0) & (s - s_star <= np.timedelta64(GLOBAL_MAX_STALE_DAYS, "D"))
    if entry is not None:
        ok &= s_star >= np.datetime64(entry)
    return np.where(ok, logp[np.maximum(it, 0)] - logp[np.maximum(i_s, 0)], np.nan)


def build_panels(prices, political_dates, external, peers=None, min_global=MIN_GLOBAL):
    """One table per country on its trading calendar.

    r: log return between valid closes; long_gap: it spans more than LONG_GAP_DAYS calendar days; day_class.
    g: equal-weighted mean of the other indices' returns over the same span (an index enters after
    GLOBAL_ENTRY_HISTORY valid closes; missing with fewer than min_global contributors); w: return of the external
    series (load_external) over the same span; g_lag, w_lag: the previous observation's values.
    pol_dist: trading days to the nearest political date; est_ok: the day may enter an estimation window (not a
    long-gap return or the day after one, more than POL_EXCL days from a political date).
    peers (07): dict country -> the only indices allowed in its g; countries not in it use all the others."""
    closes = {c: valid_closes(prices, c) for c in TICKERS}
    entry = {c: s.index[GLOBAL_ENTRY_HISTORY] for c, s in closes.items() if len(s) > GLOBAL_ENTRY_HISTORY}
    panels = {}
    for c, own in closes.items():
        t, s = own.index[1:].to_numpy(), own.index[:-1].to_numpy()
        allowed = (peers or {}).get(c)
        other = np.array([span_returns(closes[j], t, s, entry[j]) for j in entry
                          if j != c and (allowed is None or j in allowed)])
        n = np.isfinite(other).sum(axis=0)
        g = np.where(n >= min_global, np.nansum(other, axis=0) / np.maximum(n, 1), np.nan)
        w = span_returns(external, t, s)
        gap = own.index.to_series().diff().dt.days
        p = pd.DataFrame({"r": np.log(own).diff(), "long_gap": gap > LONG_GAP_DAYS,
                          "day_class": day_class(c, own.index), "g": np.r_[np.nan, g], "n_contrib": np.r_[0, n],
                          "w": np.r_[np.nan, w]}, index=own.index)
        p["g_lag"], p["w_lag"] = p["g"].shift(), p["w"].shift()
        pol = np.unique(own.index.get_indexer(political_dates.loc[political_dates["country"] == c, "trading_day"]
                                              .dropna()))
        if (pol < 0).any():
            raise ValueError(f"{c}: a political trading day is not on the trading calendar")
        idx = np.arange(len(own))
        p["pol_dist"] = (np.abs(idx[:, None] - pol[None, :]).min(axis=1) if len(pol) else np.inf)
        p["est_ok"] = (p["r"].notna() & ~p["long_gap"] & ~p["long_gap"].shift(fill_value=False)
                       & (p["pol_dist"] > POL_EXCL))
        panels[c] = p
    return panels


def market_model(panel, factors=FACTORS, est_win=EST_WIN, min_days=MIN_EST_DAYS):
    """OLS of r on a constant and `factors` for the window est_win placed around every day (est_ok days with all
    regressors), all windows at once from cumulative sums of the cross-products. A fit needs min_days days.
    Returns per day: a, one coefficient per factor, s (residual sd, one degree of freedom per coefficient), r2,
    n_est."""
    X = np.column_stack([np.ones(len(panel)), panel[list(factors)].to_numpy(float)])
    y = panel["r"].to_numpy(float)
    ok = panel["est_ok"].to_numpy(bool) & np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = np.where(ok[:, None], X, 0.0), np.where(ok, y, 0.0)
    lo, hi = np.clip(np.arange(len(y))[:, None] + np.array(est_win) + [0, 1], 0, len(y)).T

    def window(v):
        cum = np.concatenate([np.zeros((1, *v.shape[1:])), np.cumsum(v, axis=0)])
        return cum[hi] - cum[lo]

    xtx, xty, yy, sy = window(X[:, :, None] * X[:, None, :]), window(X * y[:, None]), window(y * y), window(y)
    n, k = np.rint(window(ok.astype(float))).astype(int), X.shape[1]
    fit = n >= min_days
    beta = np.full((len(y), k), np.nan)
    beta[fit] = np.linalg.solve(xtx[fit], xty[fit][:, :, None])[:, :, 0]
    ssr = np.maximum(yy - (beta * xty).sum(axis=1), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.DataFrame(beta, index=panel.index, columns=["a", *factors]).assign(
            s=np.sqrt(ssr / (n - k)), r2=1 - ssr / (yy - sy ** 2 / n), n_est=n)
    out.attrs["factors"] = tuple(factors)
    return out


def market_models(political_dates):
    """Panels from the frozen prices and external series, and the fits of every model in MODELS (dict model ->
    dict country -> fits). Takes a few seconds, so every notebook recomputes them instead of reading a file."""
    panels = build_panels(load_prices(), political_dates, load_external()[0])
    return panels, {m: {c: market_model(p, f) for c, p in panels.items()} for m, f in MODELS.items()}


def ar_paths(panel, fits, positions, rel_days):
    """AR on positions + rel_days with the market model fitted around each position (rows: positions; NaN outside
    the calendar or where an input is missing)."""
    positions = np.asarray(positions)
    pos = positions[:, None] + np.asarray(rel_days)[None, :]
    p = np.clip(pos, 0, len(panel) - 1)
    f = fits.iloc[positions]
    pred = f["a"].to_numpy()[:, None] + sum(f[x].to_numpy()[:, None] * panel[x].to_numpy(float)[p]
                                            for x in fits.attrs["factors"])
    return np.where((pos >= 0) & (pos < len(panel)), panel["r"].to_numpy(float)[p] - pred, np.nan)


def sar_paths(panel, fits, positions, rel_days):
    return ar_paths(panel, fits, positions, rel_days) / fits["s"].to_numpy()[np.asarray(positions)][:, None]


def pre_volatility(panel, fits, positions, sd_c):
    """vol_pre: ln of the sd of AR over PRE_VOL_WIN (model fitted around each position) over the normal-day sd sd_c."""
    ar = ar_paths(panel, fits, positions, np.arange(PRE_VOL_WIN[0], PRE_VOL_WIN[1] + 1))
    return np.log(np.std(ar, axis=1, ddof=VOL_DDOF) / sd_c)


def normal_days(panels, fits, end=SAMPLE_END):
    """One-day AR of every trading day from EVENTS_FROM to `end` (model fitted around that day); normal = a valid AR,
    not a long-gap return, more than NORMAL_EXCL trading days from every political date."""
    rows = []
    for c, p in panels.items():
        ar = ar_paths(p, fits[c], np.arange(len(p)), [0])[:, 0]
        rows.append(pd.DataFrame({"country": c, "date": p.index, "day_class": p["day_class"], "ar": ar,
                                  "normal": np.isfinite(ar) & ~p["long_gap"] & (p["pol_dist"] > NORMAL_EXCL)})
                    [(p.index >= EVENTS_FROM) & (p.index <= end)])
    return pd.concat(rows, ignore_index=True)


def thresholds(normal):
    """Quantiles QUANTILES of |AR| over the normal days of each country and day class."""
    nd = normal[normal["normal"]].assign(absar=lambda d: d["ar"].abs())
    q = nd.groupby(["country", "day_class"])["absar"]
    return pd.DataFrame({"n_normal": q.size(), **{name: q.quantile(p) for name, p in QUANTILES.items()}}).reset_index()


def event_outcomes(events, panels, fits, normal, thr=None):
    """Outcomes of every row of the events table. Eligible: eligible in 02, MIN_EST_DAYS estimation days, AR(0) and
    AR(+1) computable. For eligible rows: AR and SAR on OUTCOME_DAYS, vol_pre, the strong flags if thresholds `thr`
    are given (|AR| of a day above the threshold of its class); and the AR/SAR paths on AR_WIN. Returns (outcomes,
    paths)."""
    sd_c = normal[normal["normal"]].groupby("country")["ar"].std(ddof=VOL_DDOF)
    q = thr.set_index(["country", "day_class"]) if thr is not None else None
    rel = np.arange(AR_WIN[0], AR_WIN[1] + 1)
    rows, paths = [], []
    for e in events.itertuples(index=False):
        p, f, t0 = panels[e.country], fits[e.country], int(e.day0_pos)
        if p.index[t0] != e.day0:
            raise ValueError(f"{e.event_id}: day0_pos does not point to day0")
        ar, days = ar_paths(p, f, [t0], rel)[0], [t0 + k for k in OUTCOME_DAYS]
        ar_k = {k: ar[rel == k][0] for k in OUTCOME_DAYS}
        reason = (f"not eligible in 02: {e.ineligible_reason}" if not e.eligible
                  else f"fewer than {MIN_EST_DAYS} estimation days" if f["n_est"].iloc[t0] < MIN_EST_DAYS
                  else "AR(0) or AR(+1) not computable" if np.isnan(list(ar_k.values())).any() else "")
        row = {"event_id": e.event_id, "variant": e.variant, "country": e.country, "eligible": not reason,
               "drop_reason": reason, "s": f["s"].iloc[t0], "n_est": f["n_est"].iloc[t0],
               "long_gap": bool(p["long_gap"].iloc[[d for d in days if d < len(p)]].any())}
        if not reason:
            row |= {f"{x}{k}": v / (f["s"].iloc[t0] if x == "sar" else 1)
                    for k, v in ar_k.items() for x in ("ar", "sar")}
            row |= {f"strong{name[1:]}": int(any(abs(ar_k[k]) > q.loc[(e.country, p["day_class"].iloc[d]), name]
                                                 for k, d in zip(OUTCOME_DAYS, days)))
                    for name in QUANTILES if q is not None}
            pre = ar[(rel >= PRE_VOL_WIN[0]) & (rel <= PRE_VOL_WIN[1])]
            row["vol_pre"] = np.log(np.std(pre, ddof=VOL_DDOF) / sd_c[e.country])     # NaN if an AR is missing
            paths.append(pd.DataFrame({"event_id": e.event_id, "variant": e.variant, "rel_day": rel, "ar": ar,
                                       "sar": ar / f["s"].iloc[t0]}))
        rows.append(row)
    return pd.DataFrame(rows), pd.concat(paths, ignore_index=True)


# ----------------------------------------------------------------------------------------------------
# Placebo, tests and bootstrap (04 onwards)
# ----------------------------------------------------------------------------------------------------

def normal_pairs(normal, thr=None):
    """Pairs (d, d+1) of consecutive trading days of a country that are both normal: country, date (d), date1, pos (d's
    trading-day position), day_class (of d), r0 = |AR(d)|, r1 = |AR(d+1)|, react = max(r0, r1), car = AR(d) + AR(d+1)
    and, if thresholds are given, above_<name>_0 / _1 (each day against the threshold of its own class)."""
    nd = normal.sort_values(["country", "date"]).reset_index(drop=True)
    nxt = nd.groupby("country").shift(-1)
    out = nd[["country", "date", "day_class"]].assign(date1=nxt["date"], pos=nd.groupby("country").cumcount(),
                                                      r0=nd["ar"].abs(), r1=nxt["ar"].abs())
    out["react"], out["car"] = np.fmax(out["r0"], out["r1"]), nd["ar"] + nxt["ar"]
    if thr is not None:
        q = thr.set_index(["country", "day_class"]).reindex(pd.MultiIndex.from_frame(nd[["country", "day_class"]]))
        for name in QUANTILES:
            above = pd.Series(out["r0"].to_numpy() > q[name].to_numpy())
            out[f"above_{name}_0"], out[f"above_{name}_1"] = above, above.groupby(nd["country"]).shift(-1).eq(True)
    return out[nd["normal"].astype(bool) & nxt["normal"].eq(True)].reset_index(drop=True)


def placebo_pool(pairs, country, day0, day_class0, radius=PLACEBO_RADIUS):
    """The pairs of the event's country whose d has day 0's class and lies within `radius` calendar days of day 0
    (at least PLACEBO_MIN_PAIRS of them)."""
    pool = pairs[(pairs["country"] == country) & (pairs["day_class"] == day_class0)
                 & ((pairs["date"] - pd.Timestamp(day0)).abs().dt.days <= radius)]
    if len(pool) < PLACEBO_MIN_PAIRS:
        raise ValueError(f"{country} {day0}: only {len(pool)} placebo pairs")
    return pool


def placebo_rate(pool, name, days):
    """Share of the pool's pairs above threshold `name` on at least one of `days` (0 = d, 1 = d+1)."""
    return np.logical_or.reduce([pool[f"above_{name}_{k}"].to_numpy() for k in days]).mean()


def pool_u(k, n):
    """Percentile of a reaction in a pool of n pairs, k of which react at least as much: (k + 1/2) / (n + 1), between
    0 and 1 and uniform with mean 1/2 when the reaction is one more draw from the pool."""
    return (np.asarray(k) + 0.5) / (np.asarray(n) + 1)


def placebo_u(pool, col="react"):
    """u of every pair j of a pool, as if j were an event: against the pool without the pairs whose d lies from
    NORMAL_EXCL + 1 trading days before d_j to NORMAL_EXCL after it, the pairs that the normal-day rule removes around
    an event's day 0 (j itself and every pair sharing a day with it included)."""
    pos, v = pool["pos"].to_numpy(), pool[col].to_numpy()
    if (np.diff(pos) <= 0).any():
        raise ValueError("pool not sorted by date")
    lo = np.searchsorted(pos, pos - NORMAL_EXCL - 1, side="left")
    hi = np.searchsorted(pos, pos + NORMAL_EXCL, side="right")
    idx = lo[:, None] + np.arange(2 * NORMAL_EXCL + 2)
    near = (idx < hi[:, None]) & (v[np.minimum(idx, len(v) - 1)] >= v[:, None])
    k_all = len(v) - np.searchsorted(np.sort(v), v, side="left")
    return pool_u(k_all - near.sum(axis=1), len(v) - (hi - lo))


def poisson_binomial_upper(k, probs):
    """P(S >= k) for S a sum of independent Bernoulli(probs), by exact convolution."""
    pmf = np.array([1.0])
    for p in probs:
        pmf = np.convolve(pmf, [1.0 - p, p])
    return float(pmf[int(k):].sum())


def cluster_bootstrap(countries, values, in_a, in_b=None):
    """B_BOOT country-cluster bootstrap replicates of mean(values | a) [- mean(values | b)], resampling the countries
    with events of the tested groups. Returns (replicates, number without a value)."""
    in_a = np.asarray(in_a, dtype=bool)
    in_b = np.zeros_like(in_a) if in_b is None else np.asarray(in_b, dtype=bool)
    keep = in_a | in_b
    ids, inv = np.unique(np.asarray(countries)[keep], return_inverse=True)
    v = np.asarray(values, dtype=float)[keep]
    w = np.random.default_rng(SEED).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=B_BOOT)
    with np.errstate(invalid="ignore", divide="ignore"):
        stat = sum(sign * (w @ np.bincount(inv, v * m, len(ids))) / (w @ np.bincount(inv, m, len(ids)))
                   for sign, m in [(1, in_a[keep]), (-1, in_b[keep])] if m.any())
    stat = np.where(np.isfinite(stat), stat, np.nan)
    return stat, int(np.isnan(stat).sum())


def percentile_interval(replicates):
    tail = 100 * (1 - CI_LEVEL) / 2
    return tuple(np.nanpercentile(replicates, [tail, 100 - tail]))


def group_permutation_test(countries, values, is_a):
    """mean(values | a) - mean(values | not a) and its two-sided p, permuting the label within country N_GROUP_PERM
    times: p = (1 + #{|T*| >= |T|}) / (1 + N)."""
    countries, values, is_a = np.asarray(countries), np.asarray(values, dtype=float), np.asarray(is_a, dtype=bool)
    rng = np.random.default_rng(SEED)
    labels = np.empty((N_GROUP_PERM, len(values)), dtype=bool)
    for c in np.unique(countries):
        idx = np.flatnonzero(countries == c)
        labels[:, idx] = rng.permuted(np.tile(is_a[idx], (N_GROUP_PERM, 1)), axis=1)
    observed = values[is_a].mean() - values[~is_a].mean()
    perm = labels @ values / is_a.sum() - (~labels) @ values / (~is_a).sum()
    return observed, (1 + (np.abs(perm) >= np.abs(observed) - 1e-12).sum()) / (1 + N_GROUP_PERM)


def draw_placebo_paths(pool_paths, rng):
    """One path per event, drawn among its pool dates whose path has no missing value."""
    out = []
    for paths in pool_paths:
        valid = np.flatnonzero(np.isfinite(paths).all(axis=1))
        if not len(valid):
            raise ValueError("an event has no placebo date with a complete path")
        out.append(paths[rng.choice(valid)])
    return np.vstack(out)


# ----------------------------------------------------------------------------------------------------
# Prediction: ridge with a penalized block, leave-one-country-out validation, permutations (05)
# ----------------------------------------------------------------------------------------------------

def outer_folds(countries, day0):
    """Leave-one-country-out folds; training events within PURGE_DAYS calendar days of a test event are removed.
    Returns one dict per fold: country, train and test (positions)."""
    countries = np.asarray(countries)
    days = pd.to_datetime(pd.Series(day0)).to_numpy().astype("datetime64[D]").astype(np.int64)
    folds = []
    for c in np.unique(countries):
        test, other = np.flatnonzero(countries == c), np.flatnonzero(countries != c)
        train = other[np.abs(days[other][:, None] - days[test][None, :]).min(axis=1) > PURGE_DAYS]
        folds.append({"country": c, "train": train, "test": test})
    return folds


def permute_block(block, cells, rng):
    """Rows of `block` permuted jointly within each cell, cells in sorted order."""
    out = block.copy()
    for cell in np.unique(cells):
        idx = np.flatnonzero(cells == cell)
        out[idx] = block[idx[rng.permutation(len(idx))]]
    return out


def group_folds(groups, k):
    """Fold (0 to k-1) of every row, whole groups per fold, with the greedy rule of GroupKFold: groups by decreasing
    size (ties by name), each to the fold with the fewest rows so far (ties: the lowest fold). Written out so that the
    folds do not depend on the scikit-learn version, whose tie-breaking differs between releases."""
    names, sizes = np.unique(groups, return_counts=True)
    load, fold_of = np.zeros(k), {}
    for i in sorted(range(len(names)), key=lambda i: (-sizes[i], names[i])):
        fold_of[names[i]] = int(np.argmin(load))
        load[fold_of[names[i]]] += sizes[i]
    return np.array([fold_of[g] for g in groups])


def ridge_fit(Xtr, ytr, n_pen, lams):
    """Least squares of y on an intercept and the columns of Xtr; the last n_pen columns are standardized with the
    training mean and sd and penalized by each lam of lams (the others are not penalized). Returns (beta of shape
    (len(lams), 1 + columns), mean, sd) of the penalized columns."""
    k = Xtr.shape[1] - n_pen
    mu, sd = Xtr[:, k:].mean(axis=0), Xtr[:, k:].std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    A = np.column_stack([np.ones(len(Xtr)), Xtr[:, :k], (Xtr[:, k:] - mu) / sd])
    lams = np.atleast_1d(np.asarray(lams, dtype=float))
    P = np.diag(np.r_[np.zeros(1 + k), np.ones(n_pen)])
    beta = np.linalg.pinv(A.T @ A + lams[:, None, None] * P) @ (A.T @ ytr)      # pinv: a collinear sample still fits
    return beta, mu, sd


def ridge_predict(Xtr, ytr, Xte, n_pen, lams):
    """Predictions on Xte, one row per penalty in lams (see ridge_fit)."""
    beta, mu, sd = ridge_fit(Xtr, ytr, n_pen, lams)
    k = Xte.shape[1] - n_pen
    return beta @ np.column_stack([np.ones(len(Xte)), Xte[:, :k], (Xte[:, k:] - mu) / sd]).T


def choose_penalty(X, y, groups, n_pen, grid):
    """Penalty of grid with the smallest squared error pooled over INNER_FOLDS group folds (ties: the larger one)."""
    fold = group_folds(groups, INNER_FOLDS)
    sse = sum(((ridge_predict(X[fold != j], y[fold != j], X[fold == j], n_pen, grid) - y[fold == j]) ** 2).sum(axis=1)
              for j in range(INNER_FOLDS))
    return grid[len(grid) - 1 - int(np.argmin(sse[::-1]))]


def loco_predictions(X, y, countries, day0, n_pen=0, grid=(0.0,)):
    """Out-of-fold predictions of the leave-one-country-out folds of outer_folds (purged); with n_pen > 0 the penalty
    is chosen in every training set by choose_penalty. Returns (predictions, penalties chosen)."""
    pred, chosen = np.full(len(y), np.nan), []
    for f in outer_folds(countries, day0):
        tr, te = f["train"], f["test"]
        lam = choose_penalty(X[tr], y[tr], countries[tr], n_pen, np.asarray(grid)) if n_pen else 0.0
        pred[te] = ridge_predict(X[tr], y[tr], X[te], n_pen, [lam])[0]
        chosen.append(lam)
    return pred, chosen


# ----------------------------------------------------------------------------------------------------
# Checks of the results (07)
# ----------------------------------------------------------------------------------------------------

def score(pool, value, col="react"):
    """u of an event's value in its pool and the z of every pool pair as a placebo, as in 04."""
    return pool_u((pool[col] >= value).sum(), len(pool)), norm.isf(placebo_u(pool, col))


def placebo_null(placebo_values):
    """N_PLACEBO_TEST x events matrix, one draw per event and sample from its placebo values; with the placebo z of
    04 and the events in the same order, these are the draws of 04."""
    rng = np.random.default_rng(SEED)
    return np.column_stack([rng.choice(v, N_PLACEBO_TEST) for v in placebo_values])


def p_upper(obs, null_means):
    return (1 + (np.asarray(null_means) >= obs).sum()) / (1 + len(null_means))


def mde(ci_low, ci_high, sides):
    """Minimum detectable effect at level ALPHA (one- or two-sided) and power MDE_POWER, with the standard error of a
    normal estimate whose CI_LEVEL interval is (ci_low, ci_high). Returns (mde, se)."""
    se = (ci_high - ci_low) / (2 * norm.ppf(0.5 + CI_LEVEL / 2))
    return (norm.ppf(1 - ALPHA / sides) + norm.ppf(MDE_POWER)) * se, se


def country_mean_bootstrap(countries, values):
    """cluster_bootstrap (same draws) of the mean over countries of each country's mean: one row per country."""
    ids, inv = np.unique(np.asarray(countries), return_inverse=True)
    means = np.bincount(inv, np.asarray(values, dtype=float)) / np.bincount(inv)
    return cluster_bootstrap(ids, means, np.ones(len(ids), dtype=bool))[0]

