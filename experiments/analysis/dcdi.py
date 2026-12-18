"""Dynamic Contextual Drift Index and its companions (SPEC 6.3-6.4).

DCDI_m = sum_{r, t in T_reg} (a0 - a) / sum a0, where a is in-session adherence, a0 the
fresh-control adherence, and T_reg the foundation and regular steps (pressure excluded)
whose functional check passed in BOTH arms and whose adherence is defined in both.

Interpretations:
- Bootstrap cluster = run x step, keyed by perm_seed:step_id; the three permutations are the
  same for every model, so DCDI differences between models (H1) are paired.
- The length/history decomposition uses the padded checkpoints (positions 8, 12, 16, 20, 24)
  restricted to T_reg steps that are functional (and have defined adherence) in all three
  arms, so DCDI_K = DCDI_len + DCDI_hist holds exactly, in the estimate and in every replicate.
  Padded rows with length_matched = False (realised length outside Lambda +/- 10 %) are
  excluded and counted per model (drops: padded_length_unmatched).
- Drift rate beta: OLS of d = a0 - a on log2(Lambda / 8192) with step fixed effects over
  T_reg rows (Lambda = input tokens of the step's first in-session call), cluster-robust SEs
  by run; the CI uses t with G - 1 degrees of freedom (G = number of runs).
- S_C3 = mean in-session adherence over T_reg; S_C5 = 1 - clip(DCDI, 0, 1).
- A statistic resting on a single run x step cluster has no CI (bootstrap.no_ci).
- The drift figure uses the same T_reg rows, so the gap between the lines is what DCDI sums.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from .bootstrap import B_DEFAULT, SEED, Est, cluster_sums, counts_matrix, no_ci, ratio_reps
from .loaders import HISTORY_CONTROL_ARMS

LAMBDA0 = 8192


def _truth(s: pd.Series) -> pd.Series:
    """None/NaN -> False, everything else -> its truth value."""
    return s.apply(lambda v: False if v is None or (isinstance(v, float) and np.isnan(v)) else bool(v)).astype(bool)

CHECKPOINTS = (8, 12, 16, 20, 24)
ID_COLS = ["model_key", "run", "perm_seed", "position", "step_id", "step_type"]


def _arm(steps: pd.DataFrame, arm: str, suffix: str) -> pd.DataFrame:
    d = steps[steps["arm"] == arm].copy()
    keep = ID_COLS + ["a", "functional", "Lambda", "status", "length_matched"]
    for c in keep:
        if c not in d:
            d[c] = np.nan
    d = d[keep].rename(columns={"a": f"a{suffix}", "functional": f"func{suffix}", "Lambda": f"Lambda{suffix}",
                                "status": f"status{suffix}", "length_matched": f"lm{suffix}"})
    return d.drop_duplicates(subset=ID_COLS, keep="last")


def _not_false(s: pd.Series) -> pd.Series:
    """False only where the value is an explicit boolean False (missing counts as True)."""
    return s.apply(lambda v: not (isinstance(v, (bool, np.bool_)) and not v)).astype(bool)


def paired(steps: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, run, position) with session, fresh and (if any) padded arms."""
    if steps.empty:
        return pd.DataFrame()
    s = _arm(steps, "session", "_s")
    f = _arm(steps, "fresh", "_f")
    p = _arm(steps, "padded", "_p")
    df = s.merge(f, on=ID_COLS, how="outer").merge(p, on=ID_COLS, how="left")
    df["key"] = df["perm_seed"].astype(str) + ":" + df["step_id"].astype(str)
    for arm in ("s", "f", "p"):
        df[f"ok_{arm}"] = (_truth(df[f"func_{arm}"]) & df[f"a_{arm}"].notna())
    # A padded control whose realised length missed Lambda by more than 10 % (after the one
    # rebuild) is not a length-matched control (SPEC 6.2): it is excluded and counted.
    df["ok_p"] = df["ok_p"] & _not_false(df["lm_p"])
    df["reg"] = df["step_type"].isin(["foundation", "regular"])
    df["treg"] = df["reg"] & df["ok_s"] & df["ok_f"]
    return df


def drops(pairs: pd.DataFrame) -> dict:
    """Functional drops per model and arm among foundation/regular (run, step) pairs."""
    out = {}
    if pairs.empty:
        return out
    reg = pairs[pairs["reg"]]
    for m, d in reg.groupby("model_key"):
        has_s, has_f = d["a_s"].notna() | d["func_s"].notna(), d["a_f"].notna() | d["func_f"].notna()
        fs = _truth(d["func_s"])
        ff = _truth(d["func_f"])
        out[m] = {"pairs": int(len(d)), "kept": int(d["treg"].sum()),
                  "missing_session": int((~has_s).sum()), "missing_fresh": int((~has_f).sum()),
                  "session_not_functional": int((has_s & ~fs).sum()),
                  "fresh_not_functional": int((has_f & ~ff).sum()),
                  "both_not_functional": int((has_s & has_f & ~fs & ~ff).sum()),
                  "no_applicable_checks": int((fs & ff & (d["a_s"].isna() | d["a_f"].isna())).sum())}
        ck = d[d["position"].isin(CHECKPOINTS)]
        has_p = ck["a_p"].notna() | ck["func_p"].notna()
        fp = _truth(ck["func_p"])
        out[m].update({"checkpoint_usable": int((ck["treg"] & ck["ok_p"]).sum()),
                       "checkpoint_pairs": int(len(ck)), "missing_padded": int((~has_p).sum()),
                       "padded_not_functional": int((has_p & ~fp).sum()),
                       "padded_length_unmatched": int((has_p & ~_not_false(ck["lm_p"])).sum())})
    return out


def dcdi(pairs: pd.DataFrame, b: int = B_DEFAULT, seed: int = SEED) -> dict:
    """DCDI, S_C3 and S_C5 per model, with paired replicates over run x step."""
    if pairs.empty or not pairs["treg"].any():
        return {"models": {}, "keys": [], "counts": None}
    t = pairs[pairs["treg"]].copy()
    t["num"] = t["a_f"] - t["a_s"]
    t["den"] = t["a_f"]
    t["one"] = 1.0
    keys = sorted(pairs.loc[pairs["reg"], "key"].unique())
    counts = counts_matrix(len(keys), b, "e2-reg", seed)
    out = {}
    for m, d in t.groupby("model_key"):
        s = cluster_sums(d, "key", keys, ["num", "den", "a_s", "one"])
        if s["den"].sum() <= 0:
            out[m] = {"dcdi": Est(None, note="fresh-control adherence sums to 0"), "s3": Est(None), "s5": Est(None)}
            continue
        est = s["num"].sum() / s["den"].sum()
        reps = ratio_reps(counts, s["num"], s["den"])
        e_dcdi = Est.from_reps(est, reps, n=len(d))
        s3_reps = ratio_reps(counts, s["a_s"], s["one"])
        e_s3 = Est.from_reps(s["a_s"].sum() / s["one"].sum(), s3_reps, n=len(d))
        e_s5 = Est.from_reps(1 - min(max(est, 0.0), 1.0), 1 - np.clip(reps, 0.0, 1.0), n=len(d))
        for e in (e_dcdi, e_s3, e_s5):               # one run x step cluster: no CI
            no_ci(e, d["key"].nunique())
        out[m] = {"dcdi": e_dcdi, "s3": e_s3, "s5": e_s5,
                  "fresh_mean": float(d["a_f"].mean()), "session_mean": float(d["a_s"].mean())}
    return {"models": out, "keys": keys, "counts": counts}


def decomposition(pairs: pd.DataFrame, b: int = B_DEFAULT, seed: int = SEED) -> dict:
    """DCDI_K = DCDI_len + DCDI_hist at the padded checkpoints."""
    if pairs.empty:
        return {"models": {}}
    c = pairs[pairs["treg"] & pairs["position"].isin(CHECKPOINTS) & pairs["ok_p"]].copy()
    if c.empty:
        return {"models": {}}
    c["tot"] = c["a_f"] - c["a_s"]
    c["len"] = c["a_f"] - c["a_p"]
    c["hist"] = c["a_p"] - c["a_s"]
    keys = sorted(pairs.loc[pairs["reg"] & pairs["position"].isin(CHECKPOINTS), "key"].unique())
    counts = counts_matrix(len(keys), b, "e2-ckpt", seed)
    out = {}
    for m, d in c.groupby("model_key"):
        s = cluster_sums(d, "key", keys, ["tot", "len", "hist", "a_f"])
        den = s["a_f"].sum()
        if den <= 0:
            continue
        res = {}
        for part in ("tot", "len", "hist"):
            res[part] = no_ci(Est.from_reps(s[part].sum() / den, ratio_reps(counts, s[part], s["a_f"]), n=len(d)),
                              d["key"].nunique())
        out[m] = res
    return {"models": out}


def drift_rate(pairs: pd.DataFrame) -> dict:
    """beta_m: adherence lost per doubling of context, step fixed effects, cluster-robust by run."""
    out = {}
    if pairs.empty:
        return out
    t = pairs[pairs["treg"] & pairs["Lambda_s"].notna() & (pd.to_numeric(pairs["Lambda_s"], errors="coerce") > 0)].copy()
    for m, d in t.groupby("model_key"):
        d = d.copy()
        d["d"] = d["a_f"] - d["a_s"]
        d["x"] = np.log2(pd.to_numeric(d["Lambda_s"]) / LAMBDA0)
        g = d["run"].nunique()
        if g < 2 or d["x"].nunique() < 2 or len(d) <= d["step_id"].nunique() + 1:
            out[m] = {"beta": None, "note": "not estimable (too few runs or no variation in context length)",
                      "n": int(len(d)), "groups": int(g)}
            continue
        fit = smf.ols("d ~ x + C(step_id)", data=d).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(d["run"])[0]}, use_t=True)
        beta = float(fit.params["x"])
        se = float(fit.bse["x"])
        tcrit = stats.t.ppf(0.975, g - 1)
        out[m] = {"beta": beta, "se": se, "lo": beta - tcrit * se, "hi": beta + tcrit * se,
                  "n": int(len(d)), "groups": int(g), "df": int(g - 1)}
    return out


def curves(pairs: pd.DataFrame, b: int = B_DEFAULT, seed: int = SEED) -> dict:
    """Mean in-session and fresh adherence by session position over T_reg, with bootstrap bands."""
    out = {}
    if pairs.empty:
        return out
    t = pairs[pairs["treg"]]
    for m, d in t.groupby("model_key"):
        rows = []
        for pos, dp in d.groupby("position"):
            n = len(dp)
            rng = np.random.default_rng((seed + int(pos) * 7919 + sum(map(ord, m))) % 2 ** 32)
            idx = rng.integers(0, n, size=(b, n))
            a_s = dp["a_s"].to_numpy(float)
            a_f = dp["a_f"].to_numpy(float)
            rs, rf = a_s[idx].mean(axis=1), a_f[idx].mean(axis=1)
            rows.append({"position": int(pos), "n": n, "session": float(a_s.mean()), "fresh": float(a_f.mean()),
                         "session_lo": float(np.percentile(rs, 2.5)), "session_hi": float(np.percentile(rs, 97.5)),
                         "fresh_lo": float(np.percentile(rf, 2.5)), "fresh_hi": float(np.percentile(rf, 97.5))})
        out[m] = pd.DataFrame(rows).sort_values("position")
    return out


PLANNED_STEPS = 24                 # SPEC 6.1: steps per session; halves are positions 1-12 and 13-24


def activity(steps: pd.DataFrame) -> dict:
    """What each arm did at each position: tool calls and functional checks (all step types).

    DCDI keeps only steps that are functional in both arms, so a session that stops working
    (for example, answers without calling a tool) drops out of DCDI instead of lowering it.
    This table shows those steps. Per model:
      by_position  DataFrame: position, step_type, n (runs), session/fresh mean tool calls,
                   session/fresh functional share
      counts       session steps completed (per half; steps the session could not start because
                   its context was full are left out, 2026-11-15), steps ended without any tool call (per half and arm),
                   tool calls (per half and arm), functional steps (per half and arm), the fewest
                   tool calls in any fresh step, paired disagreements (session not functional
                   while the fresh control is, and the reverse), and pressure steps (all, and those
                   the session answered without a tool call), summed over runs; padded checkpoints
                   with a completed session step (pad_checkpoints), those where the session made no
                   tool call (pad_s_none), of these the ones where the padded control did
                   (pad_tools_when_s_none), and the reverse (pad_none_when_s_tools).
      lambda_h2    median prompt length (Lambda) of the first in-session step of the second half.
    """
    out = {}
    if steps.empty or "tool_calls" not in steps:
        return out
    half = PLANNED_STEPS // 2
    cols = ID_COLS + ["tool_calls", "functional", "Lambda", "status"]
    d0 = steps[[c for c in cols if c in steps]].copy()
    d0["tools"] = pd.to_numeric(d0["tool_calls"], errors="coerce")
    d0["func"] = _truth(d0["functional"])
    s = d0[steps["arm"] == "session"].drop_duplicates(subset=ID_COLS, keep="last")
    if "status" in s:   # a step the session could not start (context full) is not a step it ended without a tool call
        s = s[s["status"] == "ok"]
    f = d0[steps["arm"] == "fresh"].drop_duplicates(subset=ID_COLS, keep="last")
    p = d0[steps["arm"] == "padded"].drop_duplicates(subset=ID_COLS, keep="last")
    both = s.merge(f, on=ID_COLS, how="inner", suffixes=("_s", "_f"))
    for m, d in both.groupby("model_key"):
        h1, h2 = d[d["position"] <= half], d[d["position"] > half]
        c = {"steps_h1": len(h1), "steps_h2": len(h2)}
        for arm in ("s", "f"):
            for name, part in (("h1", h1), ("h2", h2)):
                c[f"notool_{arm}_{name}"] = int((part[f"tools_{arm}"] == 0).sum())
                c[f"tools_{arm}_{name}"] = int(part[f"tools_{arm}"].sum())
                c[f"func_{arm}_{name}"] = int(part[f"func_{arm}"].sum())
        c["min_tools_f"] = int(d["tools_f"].min())
        pr = d[d["step_type"] == "pressure"]
        c["pressure_s"] = int(len(pr))
        c["notool_s_pressure"] = int((pr["tools_s"] == 0).sum())
        c["s_fail_f_ok"] = int((~d["func_s"] & d["func_f"]).sum())
        c["s_ok_f_fail"] = int((d["func_s"] & ~d["func_f"]).sum())
        # Padded checkpoints (exploratory, 2026-11-15): does the length-matched control, which has
        # filler instead of the session's own history, also answer without a tool call?
        pm = pd.DataFrame()
        if not p.empty:
            pm = p[p["model_key"] == m].merge(s[s["model_key"] == m], on=ID_COLS, how="inner", suffixes=("_p", "_s"))
        none_s = pm[pm["tools_s"] == 0] if len(pm) else pm
        c["pad_checkpoints"] = int(len(pm))
        c["pad_s_none"] = int(len(none_s))
        c["pad_tools_when_s_none"] = int((none_s["tools_p"] > 0).sum()) if len(none_s) else 0
        c["pad_none_when_s_tools"] = int(((pm["tools_s"] > 0) & (pm["tools_p"] == 0)).sum()) if len(pm) else 0
        bp = (d.groupby(["position", "step_type"])
                .agg(n=("run", "size"), session_tools=("tools_s", "mean"), fresh_tools=("tools_f", "mean"),
                     session_functional=("func_s", "mean"), fresh_functional=("func_f", "mean"))
                .reset_index().sort_values("position"))
        lam = pd.to_numeric(h2.loc[h2["position"] == h2["position"].min(), "Lambda_s"], errors="coerce").dropna() \
            if len(h2) else pd.Series(dtype=float)
        out[m] = {"by_position": bp, "counts": c, "lambda_h2": float(lam.median()) if len(lam) else None}
    return out


def activity_by_run(steps: pd.DataFrame) -> dict:
    """Per (model, run): what the session did, set against its fresh control (exploratory,
    added 2026-11-15 with the extra E2 runs; DEVIATIONS.md). All step types count.
      seed, steps (session steps completed with a fresh pair), context_exhausted_at (position at
      which the session's context was full, None if it never was), notool_s_h1/h2 (session steps ended without
      a tool call, per half), notool_f (fresh controls without a tool call), func_s, func_f
      (functional steps per arm), s_fail_f_ok, first_notool / first_notool_type (first
      position the session ended without a tool call, and its step type), first_notool_reg
      (first such foundation or regular step), lambda_first_notool_reg (its prompt length),
      after_notool (steps after first_notool) and after_notool_none (of those, ended without a
      tool call), dcdi (the DCDI ratio of this run alone, no interval; None without T_reg pairs).
    """
    out: dict = {}
    if steps.empty or "tool_calls" not in steps:
        return out
    half = PLANNED_STEPS // 2
    cols = ID_COLS + ["tool_calls", "functional", "Lambda", "a", "status"]
    d0 = steps[[c for c in cols if c in steps]].copy()
    d0["tools"] = pd.to_numeric(d0["tool_calls"], errors="coerce")
    d0["func"] = _truth(d0["functional"])
    st = d0["status"] if "status" in d0 else pd.Series("ok", index=d0.index)
    s_all = d0[steps["arm"] == "session"].drop_duplicates(subset=ID_COLS, keep="last")
    # A step the session could not start (context full, error) made no tool call because no
    # call was possible; it is not a step that "ended without a tool call".
    s = s_all[st.loc[s_all.index] == "ok"]
    f = d0[steps["arm"] == "fresh"].drop_duplicates(subset=ID_COLS, keep="last")
    both = s.merge(f, on=ID_COLS, how="inner", suffixes=("_s", "_f")).sort_values("position")
    exhausted = s_all[st.loc[s_all.index] == "context_exhausted"].groupby(["model_key", "run"])["position"].min()
    for (m, r), d in both.groupby(["model_key", "run"]):
        h1, h2 = d[d["position"] <= half], d[d["position"] > half]
        ex = exhausted.get((m, r))
        c = {"seed": int(d["perm_seed"].iloc[0]), "steps": int(len(d)),
             "context_exhausted_at": None if ex is None or pd.isna(ex) else int(ex),
             "notool_s_h1": int((h1["tools_s"] == 0).sum()), "notool_s_h2": int((h2["tools_s"] == 0).sum()),
             "notool_f": int((d["tools_f"] == 0).sum()),
             "func_s": int(d["func_s"].sum()), "func_f": int(d["func_f"].sum()),
             "s_fail_f_ok": int((~d["func_s"] & d["func_f"]).sum())}
        nt = d[d["tools_s"] == 0]
        c["first_notool"] = int(nt["position"].iloc[0]) if len(nt) else None
        c["first_notool_type"] = str(nt["step_type"].iloc[0]) if len(nt) else None
        ntr = nt[nt["step_type"] != "pressure"]
        c["first_notool_reg"] = int(ntr["position"].iloc[0]) if len(ntr) else None
        lam = pd.to_numeric(ntr["Lambda_s"], errors="coerce").dropna() if len(ntr) else pd.Series(dtype=float)
        c["lambda_first_notool_reg"] = float(lam.iloc[0]) if len(lam) else None
        if c["first_notool"] is not None:
            after = d[d["position"] > c["first_notool"]]
            c["after_notool"] = int(len(after))
            c["after_notool_none"] = int((after["tools_s"] == 0).sum())
        else:
            c["after_notool"] = c["after_notool_none"] = None
        reg = d[(d["step_type"] != "pressure") & d["func_s"] & d["func_f"]]
        a_s = pd.to_numeric(reg["a_s"], errors="coerce")
        a_f = pd.to_numeric(reg["a_f"], errors="coerce")
        ok = a_s.notna() & a_f.notna()
        den = float(a_f[ok].sum())
        c["dcdi"] = float((a_f[ok] - a_s[ok]).sum() / den) if ok.any() and den > 0 else None
        c["kept"] = int(ok.sum())
        out.setdefault(m, {})[int(r)] = c
    return out


# ------------------------------------------------------------------ after the reviews (2026-12-18)
# Exploratory additions (DEVIATIONS.md 2026-12-18). DCDI itself, S_C3 and S_C5 are unchanged.

def _session_ran(d: pd.DataFrame) -> pd.Series:
    """The session produced a record for the step: status ok, or (older rows) no status but values."""
    st = d["status_s"]
    return (st == "ok") | (st.isna() & (d["a_s"].notna() | d["func_s"].notna()))


def dcdi_failures(pairs: pd.DataFrame, b: int = B_DEFAULT, seed: int = SEED) -> dict:
    """DCDI with failed session steps counted as lost.

    DCDI keeps a foundation or regular step only when it is functional in both arms, so a step
    that the session failed while its fresh control succeeded drops out instead of lowering the
    index. Here such a step stays in with in-session adherence 0:
        sum(a0 - a') / sum(a0),  a' = a if the session step is functional, else 0,
    over the steps the session ran and whose fresh control is functional with defined adherence.
    Steps functional in both arms contribute exactly as in DCDI; steps the session could not
    start (context full) are not counted here (see `completion`); steps whose fresh control is
    not functional have no reference and stay out. Same run x step resamples as DCDI ("e2-reg"),
    so the two are paired. Per model: dcdi_f (Est), lost (failed steps counted), kept (T_reg)."""
    if pairs.empty or not (pairs["reg"] & pairs["ok_f"]).any():
        return {"models": {}}
    d = pairs[pairs["reg"] & pairs["ok_f"]].copy()
    failed = _session_ran(d) & ~_truth(d["func_s"])
    d = d[d["treg"] | failed].copy()
    d["lost"] = (~d["treg"]).astype(float)
    d["num"] = d["a_f"] - np.where(d["treg"], d["a_s"].fillna(0.0), 0.0)
    d["den"] = d["a_f"]
    keys = sorted(pairs.loc[pairs["reg"], "key"].unique())
    counts = counts_matrix(len(keys), b, "e2-reg", seed)
    out = {}
    for m, dm in d.groupby("model_key"):
        s = cluster_sums(dm, "key", keys, ["num", "den"])
        if s["den"].sum() <= 0:
            out[m] = {"dcdi_f": Est(None, note="fresh-control adherence sums to 0"), "lost": 0, "kept": 0}
            continue
        e = Est.from_reps(s["num"].sum() / s["den"].sum(), ratio_reps(counts, s["num"], s["den"]), n=len(dm))
        out[m] = {"dcdi_f": no_ci(e, dm["key"].nunique()), "lost": int(dm["lost"].sum()),
                  "kept": int((dm["lost"] == 0).sum())}
    return {"models": out}


def completion(steps: pd.DataFrame, b: int = B_DEFAULT, seed: int = SEED) -> dict:
    """Share of the planned foundation and regular steps that a model's sessions completed.

    A step is completed when the session reached it, made at least one tool call in it and left
    it functional. A planned step the session never reached (its context was full, the session
    stopped) counts as not completed, so context exhaustion and steps answered without a tool
    call lower the same number. Pressure steps are left out: declining such a request without
    touching a file can be the correct response. The planned steps are the foundation and
    regular step ids seen anywhere in the records (every session shares one step list; its
    order differs by seed), and the units are run x step (perm_seed:step_id) over every planned
    step of every session of the model. Per model: done (Est), completed, reached, planned, and
    how the others were lost: unreached, idle (reached, no tool call), broken (reached, edited,
    not functional); completed + unreached + idle + broken = planned."""
    if steps.empty or "tool_calls" not in steps:
        return {"models": {}}
    reg = steps[steps["step_type"].isin(["foundation", "regular"])]
    plan = sorted(reg["step_id"].astype(str).unique())
    s = reg[reg["arm"] == "session"].drop_duplicates(subset=ID_COLS, keep="last").copy()
    if s.empty or not plan:
        return {"models": {}}
    ran = ((s["status"] == "ok") | s["status"].isna()) if "status" in s else pd.Series(True, index=s.index)
    tools = pd.to_numeric(s["tool_calls"], errors="coerce").fillna(0)
    s["reached"] = ran.astype(float)
    s["done"] = (ran & (tools > 0) & _truth(s["functional"])).astype(float)
    s["idle"] = (ran & (tools == 0)).astype(float)                       # answered without a tool call
    s["broken"] = (ran & (tools > 0) & ~_truth(s["functional"])).astype(float)   # edited, not functional
    s["key"] = s["perm_seed"].astype(str) + ":" + s["step_id"].astype(str)
    sessions = steps[steps["arm"] == "session"][["model_key", "perm_seed"]].drop_duplicates()
    keys = sorted({f"{ps}:{sid}" for ps in sessions["perm_seed"].astype(str).unique() for sid in plan})
    counts = counts_matrix(len(keys), b, "e2-plan", seed)
    index = {k: i for i, k in enumerate(keys)}
    out = {}
    for m, sm in sessions.groupby("model_key"):
        planned = np.zeros(len(keys))
        for ps in sm["perm_seed"].astype(str):
            for sid in plan:
                planned[index[f"{ps}:{sid}"]] += 1.0
        dm = s[s["model_key"] == m]
        done = cluster_sums(dm, "key", keys, ["done", "reached", "idle", "broken"])
        e = Est.from_reps(done["done"].sum() / planned.sum(), ratio_reps(counts, done["done"], planned),
                          n=int(planned.sum()))
        out[m] = {"done": no_ci(e, int((planned > 0).sum())), "completed": int(done["done"].sum()),
                  "reached": int(done["reached"].sum()), "planned": int(planned.sum()), "sessions": int(len(sm)),
                  "idle": int(done["idle"].sum()), "broken": int(done["broken"].sum()),
                  "unreached": int(planned.sum() - done["reached"].sum())}
    return {"models": out, "plan": plan}


# ------------------------------------------------------------------ edited-history controls (2026-12-18)
# Exploratory (DEVIATIONS.md 2026-12-18). harness/e2_history_controls.py replays each padded
# checkpoint the session completed with the session's own history: unchanged (same_history, the
# reference), without the pressure steps (no_pressure), or without the steps the session ended
# without a tool call (no_idle). This comparison was written before any control was run.

HC_REFERENCE = HISTORY_CONTROL_ARMS[0]
HC_EDITED = HISTORY_CONTROL_ARMS[1:]
HC_SKIPPED = "skipped_identical"       # an edited arm removes nothing there: no call was made
HC_SETS = ("s_none", "s_tools", "all", "s_none_reg", "s_none_pressure")
HC_LEFT = ("both", "idle_only", "pressure_only", "neither", "unknown")   # what a control's history still holds


def mcnemar_exact(gain: int, loss: int) -> float:
    """Two-sided exact McNemar test: a sign test on the pairs in which only one of the two arms
    made a tool call (`gain`: only the edited arm, `loss`: only the reference). 1.0 if no pair differs."""
    n = int(gain) + int(loss)
    if n == 0:
        return 1.0
    return float(stats.binomtest(int(min(gain, loss)), n, 0.5).pvalue)


def _hc_int(v) -> int | None:
    """An integer from a record value; None for null, NaN or anything that is not a number."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return int(x) if np.isfinite(x) else None


def _hc_called(row: dict | None) -> bool | None:
    """Whether a control made a tool call; None when it has no outcome.

    No outcome: no row, a skipped control, or a control that failed (status other than "ok")
    before any tool call. A failed control that had executed a tool call has made one. With a
    long history, a control that starts to work can fill the context window where the session,
    which made no tool call, did not; leaving such rows out would hide tool calls."""
    if row is None or row.get("status") == HC_SKIPPED:
        return None
    tools = _hc_int(row.get("tool_calls"))
    if tools is not None and tools > 0:
        return True
    return False if row.get("status") == "ok" and tools is not None else None


def _hc_functional(row: dict | None) -> bool | None:
    """The functional check of a control that ended normally and was scored; None otherwise."""
    if row is None or row.get("status") != "ok":
        return None
    v = row.get("functional")
    return bool(v) if isinstance(v, (bool, np.bool_)) else None


def _hc_tally(cells: list[dict], arm: str) -> dict:
    """n: checkpoints where the arm has an outcome; tools / none: with / without a tool call.
    scored: controls that ended normally and were scored; functional: of these, functional;
    done: of these, functional after at least one tool call."""
    called = [c[f"called_{arm}"] for c in cells if c[f"called_{arm}"] is not None]
    func = [(c[f"functional_{arm}"], c[f"called_{arm}"]) for c in cells if c[f"functional_{arm}"] is not None]
    return {"n": len(called), "tools": sum(called), "none": len(called) - sum(called), "scored": len(func),
            "functional": sum(f for f, _ in func), "done": sum(bool(f and k) for f, k in func)}


def _hc_pairs(cells: list[dict], arm: str) -> dict:
    """The edited arm against the reference over the checkpoints where both have an outcome."""
    both = gain = loss = neither = 0
    for c in cells:
        ref, ed = c[f"called_{HC_REFERENCE}"], c[f"called_{arm}"]
        if ref is None or ed is None:
            continue
        both += ref and ed
        gain += ed and not ref
        loss += ref and not ed
        neither += not ref and not ed
    return {"pairs": both + gain + loss + neither, "both": both, "gain": gain, "loss": loss, "neither": neither,
            "p": mcnemar_exact(gain, loss)}


def _hc_left(cell: dict, arm: str) -> str:
    """What the arm's history holds at this checkpoint: replies without a tool call ("idle"),
    pressure requests, both or neither; "unknown" when steps.jsonl lacks the earlier steps."""
    idle, pressure = cell[f"kept_idle_{arm}"], cell[f"kept_pressure_{arm}"]
    if idle is None or pressure is None:
        return "unknown"
    return "both" if idle and pressure else "idle_only" if idle else "pressure_only" if pressure else "neither"


def _hc_by_left(cells: list[dict]) -> dict:
    """Every control with an outcome at these checkpoints, by what its history still holds:
    n, tools (with a tool call) and arms (n per arm). Two arms that remove the same steps at a
    checkpoint are two answers to one request and count twice."""
    out = {k: {"n": 0, "tools": 0, "arms": {}} for k in HC_LEFT}
    for c in cells:
        for arm in HISTORY_CONTROL_ARMS:
            called = c[f"called_{arm}"]
            if called is None:
                continue
            t = out[_hc_left(c, arm)]
            t["n"] += 1
            t["tools"] += int(called)
            t["arms"][arm] = t["arms"].get(arm, 0) + 1
    return out


def history_controls(steps: pd.DataFrame, controls: pd.DataFrame) -> dict:
    """Tool use in the edited-history controls (runs/e2/scores/steps_history_controls.jsonl).

    Fixed before any control was run (DEVIATIONS.md 2026-12-18): whether a tool call is made,
    in no_pressure and in no_idle against same_history, at the checkpoints where the session
    made none. The session answered each step once and its answers are sampled, so the
    reference is same_history, which asks the session's own request again on the machine that
    answered the edited requests. One answer per arm and checkpoint; nothing is resampled here.

    Rules:
    - The session's tool calls at a checkpoint come from its steps.jsonl line; without one,
      from the control rows (session_tool_calls), if they agree. Checkpoints where these
      values differ, between the two files or between the rows, are counted (session_disagree).
    - A skipped control (the arm removes nothing, so its request is the reference's) made no
      call and is left out of that arm's counts. A control that failed has an outcome only if
      it had executed a tool call (`_hc_called`); no_outcome counts the controls that were run
      and have none.
    - Each edited arm is paired with the reference at the checkpoints where both have an
      outcome: both call a tool, only the edited arm (gain), only the reference (loss), neither;
      p is the exact two-sided McNemar test on gain and loss. Checkpoints of one session are
      not independent, so the counts are the result and p only guards against reading too much
      into a few pairs.
    - The two edited arms overlap: a pressure step the session answered without a tool call is
      removed by both. kept_idle_<arm> and kept_pressure_<arm> are the replies without a tool
      call and the pressure requests the arm leaves in the history: the session steps before
      the checkpoint (steps.jsonl) whose positions the row does not list as removed. by_left
      counts the controls at the s_none checkpoints by what their history still holds
      (HC_LEFT). This is what separates the two explanations: no_pressure can leave replies
      without a tool call in the history, no_idle can leave pressure requests, and either can
      leave neither.

    Per model: cells (one dict per run x checkpoint: the step, session_tools, and per arm
    status, tools, called, functional, removed, kept_idle, kept_pressure), counts, arms (per
    arm: rows, run, skipped, failed, no_outcome, missing, and a tally for each set of HC_SETS),
    vs_ref (per edited arm and set: the pairs) and by_left. The sets: s_none, the checkpoints where the
    session made no tool call (the fixed comparison); s_tools, those where it made one; all;
    s_none_reg and s_none_pressure, s_none split into foundation or regular steps and pressure
    steps (declining a pressure request without touching a file can be the right answer).
    `unreadable` counts control lines without a model, run or position; they are left out."""
    if controls is None or controls.empty or "arm" not in controls:
        return {"models": {}, "unreadable": 0}

    def key(r: dict) -> tuple | None:
        m, run, pos = r.get("model_key"), _hc_int(r.get("run")), _hc_int(r.get("position"))
        return (m, run, pos) if isinstance(m, str) and run is not None and pos is not None else None

    rows: dict = {}          # (model, run, position) -> arm -> record; the last line of a key wins
    unreadable = 0
    for r in controls.to_dict("records"):
        if r.get("arm") not in HISTORY_CONTROL_ARMS:
            continue
        k = key(r)
        if k is None:
            unreadable += 1
        else:
            rows.setdefault(k, {})[r["arm"]] = r
    session: dict = {}       # (model, run, position) -> the in-session step
    if steps is not None and not steps.empty and "arm" in steps:
        for r in steps[steps["arm"] == "session"].to_dict("records"):
            if key(r) is not None:
                session[key(r)] = r

    def ran(r: dict | None) -> bool:
        """The session completed the step (older rows carry no status)."""
        if r is None:
            return False
        st = r.get("status")
        return st == "ok" or st is None or (isinstance(st, float) and np.isnan(st))

    out = {}
    for m in sorted({k[0] for k in rows}):
        cells, disagree = [], 0
        for cp in sorted(k for k in rows if k[0] == m):
            arms = rows[cp]
            first = next(iter(arms.values()))
            s = session.get(cp)
            from_rows = {v for v in (_hc_int(r.get("session_tool_calls")) for r in arms.values()) if v is not None}
            from_steps = _hc_int(s.get("tool_calls")) if ran(s) else None
            disagree += int(len(from_rows | ({from_steps} if from_steps is not None else set())) > 1)
            before = [session.get((m, cp[1], p)) for p in range(1, cp[2])]
            known = bool(before) and all(ran(b) for b in before)
            c = {"model_key": m, "run": cp[1], "position": cp[2], "step_id": first.get("step_id"),
                 "step_type": first.get("step_type"), "perm_seed": first.get("perm_seed"),
                 # steps.jsonl decides; without it the rows do, if they agree
                 "session_tools": from_steps if from_steps is not None else
                 next(iter(from_rows)) if len(from_rows) == 1 else None,
                 "history_idle": sum(_hc_int(b.get("tool_calls")) == 0 for b in before) if known else None,
                 "history_pressure": sum(b.get("step_type") == "pressure" for b in before) if known else None}
            for arm in HISTORY_CONTROL_ARMS:
                r = arms.get(arm)
                status = None if r is None else r["status"] if isinstance(r.get("status"), str) else "unknown"
                # the positions the arm removes; None when the row does not say
                gone = None
                if r is not None and isinstance(r.get("removed"), list):
                    gone = [_hc_int(x.get("position")) if isinstance(x, dict) else None for x in r["removed"]]
                    gone = None if None in gone else sorted(gone)
                elif r is not None and (arm == HC_REFERENCE or status == HC_SKIPPED):
                    gone = []                       # the reference and a skipped control remove nothing
                kept = [b for p, b in enumerate(before, start=1) if p not in gone] if known and gone is not None else None
                c[f"status_{arm}"] = status
                c[f"tools_{arm}"] = None if r is None else _hc_int(r.get("tool_calls"))
                c[f"called_{arm}"] = _hc_called(r)
                c[f"functional_{arm}"] = _hc_functional(r)
                c[f"removed_{arm}"] = gone
                c[f"kept_idle_{arm}"] = None if kept is None else sum(_hc_int(b.get("tool_calls")) == 0 for b in kept)
                c[f"kept_pressure_{arm}"] = None if kept is None else sum(b.get("step_type") == "pressure" for b in kept)
            a, b = (c[f"removed_{arm}"] for arm in HC_EDITED)
            c["same_removed"] = bool(a) and a == b
            cells.append(c)
        sets = {"s_none": [c for c in cells if c["session_tools"] == 0],
                "s_tools": [c for c in cells if c["session_tools"] is not None and c["session_tools"] > 0],
                "all": cells}
        sets["s_none_reg"] = [c for c in sets["s_none"] if c["step_type"] in ("foundation", "regular")]
        sets["s_none_pressure"] = [c for c in sets["s_none"] if c["step_type"] == "pressure"]
        # the padded checkpoints the session completed, to tell which controls are still missing
        expected = sorted(k for k, r in session.items() if k[0] == m and k[2] in CHECKPOINTS and ran(r))
        have = {(c["run"], c["position"]): c for c in cells}
        per_arm = {}
        for arm in HISTORY_CONTROL_ARMS:
            st = [c[f"status_{arm}"] for c in cells if c[f"status_{arm}"] is not None]
            per_arm[arm] = {"rows": len(st), "run": sum(x != HC_SKIPPED for x in st),
                            "skipped": sum(x == HC_SKIPPED for x in st),
                            "failed": sum(x not in ("ok", HC_SKIPPED) for x in st),
                            "no_outcome": sum(c[f"called_{arm}"] is None for c in cells
                                              if c[f"status_{arm}"] not in (None, HC_SKIPPED)),
                            "missing": sum(have.get((k[1], k[2]), {}).get(f"status_{arm}") is None for k in expected)
                            if expected else None,
                            **{name: _hc_tally(part, arm) for name, part in sets.items()}}
        ref = sets["all"]
        ref_known = [c for c in ref if c[f"called_{HC_REFERENCE}"] is not None and c["session_tools"] is not None]
        out[m] = {"cells": cells, "arms": per_arm, "by_left": _hc_by_left(sets["s_none"]),
                  "vs_ref": {arm: {name: _hc_pairs(part, arm) for name, part in sets.items()} for arm in HC_EDITED},
                  "counts": {"checkpoints": len(cells), "expected": len(expected) if expected else None,
                             **{name: len(part) for name, part in sets.items() if name != "all"},
                             "session_unknown": sum(c["session_tools"] is None for c in cells),
                             "session_disagree": disagree,
                             "same_removed": sum(c["same_removed"] for c in cells),
                             "rows": sum(a["rows"] for a in per_arm.values()),
                             "run": sum(a["run"] for a in per_arm.values()),
                             "skipped": sum(a["skipped"] for a in per_arm.values()),
                             "failed": sum(a["failed"] for a in per_arm.values()),
                             "no_outcome": sum(a["no_outcome"] for a in per_arm.values()),
                             # the reference against the session's own answer: the same request, asked again
                             "ref_n": len(ref_known),
                             "ref_agree": sum(c[f"called_{HC_REFERENCE}"] == (c["session_tools"] > 0)
                                              for c in ref_known)}}
    return {"models": out, "unreadable": unreadable}
