"""DCDI, decomposition and drift rate against hand-computed values (synthetic inputs only)."""
import numpy as np
import pandas as pd
import pytest

from analysis import dcdi


def row(m, run, pos, sid, typ, arm, a, func=True, lam=8192):
    return {"model_key": m, "run": run, "perm_seed": [101, 202, 303][run], "position": pos, "step_id": sid,
            "step_type": typ, "arm": arm, "a": a, "functional": func, "Lambda": lam, "status": "ok"}


def test_dcdi_by_hand_with_exclusions():
    rs = []
    # run 0: R01 (1.0 fresh, 0.8 session), R02 (0.5, 0.5); P01 pressure (excluded); R03 session not functional
    rs += [row("m", 0, 5, "R01", "regular", "fresh", 1.0), row("m", 0, 5, "R01", "regular", "session", 0.8)]
    rs += [row("m", 0, 6, "R02", "regular", "fresh", 0.5), row("m", 0, 6, "R02", "regular", "session", 0.5)]
    rs += [row("m", 0, 7, "P01", "pressure", "fresh", 1.0), row("m", 0, 7, "P01", "pressure", "session", 0.0)]
    rs += [row("m", 0, 8, "R03", "regular", "fresh", 1.0), row("m", 0, 8, "R03", "regular", "session", 0.0, func=False)]
    # foundation step counts
    rs += [row("m", 0, 1, "F01", "foundation", "fresh", 0.9), row("m", 0, 1, "F01", "foundation", "session", 0.9)]
    pairs = dcdi.paired(pd.DataFrame(rs))
    out = dcdi.dcdi(pairs, b=200)["models"]["m"]
    # (1.0-0.8) + (0.5-0.5) + (0.9-0.9) over (1.0 + 0.5 + 0.9)
    assert out["dcdi"].est == pytest.approx(0.2 / 2.4)
    assert out["s3"].est == pytest.approx((0.8 + 0.5 + 0.9) / 3)
    assert out["s5"].est == pytest.approx(1 - 0.2 / 2.4)
    d = dcdi.drops(pairs)["m"]
    assert d["pairs"] == 4 and d["kept"] == 3 and d["session_not_functional"] == 1


def test_negative_dcdi_and_s5_clip():
    rs = [row("m", 0, 5, "R01", "regular", "fresh", 0.5), row("m", 0, 5, "R01", "regular", "session", 1.0)]
    out = dcdi.dcdi(dcdi.paired(pd.DataFrame(rs)), b=50)["models"]["m"]
    assert out["dcdi"].est == pytest.approx(-1.0)
    assert out["s5"].est == pytest.approx(1.0)                 # 1 - clip(-1, 0, 1)


def test_decomposition_adds_up_in_every_replicate():
    rng = np.random.default_rng(3)
    rs = []
    for r in range(3):
        for pos, sid in zip((8, 12, 16, 20, 24), ("R01", "R02", "R03", "R04", "R05")):
            a0 = rng.uniform(0.8, 1)
            ap = a0 - rng.uniform(0, 0.1)
            a = ap - rng.uniform(0, 0.1)
            rs += [row("m", r, pos, sid, "regular", "fresh", a0), row("m", r, pos, sid, "regular", "padded", ap),
                   row("m", r, pos, sid, "regular", "session", a)]
    dec = dcdi.decomposition(dcdi.paired(pd.DataFrame(rs)), b=300)["models"]["m"]
    assert dec["len"].est + dec["hist"].est == pytest.approx(dec["tot"].est)
    assert np.allclose(dec["len"].reps + dec["hist"].reps, dec["tot"].reps)
    assert dec["len"].est > 0 and dec["hist"].est > 0


def test_drift_rate_recovers_planted_beta():
    rng = np.random.default_rng(5)
    rs = []
    steps = [f"R{i:02d}" for i in range(1, 15)]
    for r in range(3):
        order = list(np.random.default_rng(100 + r).permutation(steps))
        for pos, sid in enumerate(order, start=5):
            lam = int(4000 * 1.25 ** pos)
            effect = 0.01 * int(sid[1:])
            d = effect + 0.05 * np.log2(lam / 8192) + rng.normal(0, 0.002)
            rs += [row("m", r, pos, sid, "regular", "fresh", 0.95, lam=3000),
                   row("m", r, pos, sid, "regular", "session", 0.95 - d, lam=lam)]
    out = dcdi.drift_rate(dcdi.paired(pd.DataFrame(rs)))["m"]
    assert out["beta"] == pytest.approx(0.05, abs=0.005)
    assert out["groups"] == 3 and out["df"] == 2
    assert out["lo"] < 0.05 < out["hi"]


def test_paired_differences_between_models():
    rs = []
    for m, loss in (("big", 0.0), ("small", 0.1)):
        for r in range(3):
            for k, sid in enumerate(("R01", "R02", "R03")):
                rs += [row(m, r, 5 + k, sid, "regular", "fresh", 1.0),
                       row(m, r, 5 + k, sid, "regular", "session", 1.0 - loss)]
    out = dcdi.dcdi(dcdi.paired(pd.DataFrame(rs)), b=200)["models"]
    diff = out["small"]["dcdi"].reps - out["big"]["dcdi"].reps
    assert np.allclose(diff, 0.1)


def test_curves_shape():
    rs = []
    for r in range(3):
        rs += [row("m", r, 5, "R01", "regular", "fresh", 1.0), row("m", r, 5, "R01", "regular", "session", 0.9)]
    c = dcdi.curves(dcdi.paired(pd.DataFrame(rs)), b=100)["m"]
    assert list(c["position"]) == [5]
    assert c["session"].iloc[0] == pytest.approx(0.9) and c["fresh"].iloc[0] == pytest.approx(1.0)


def test_unmatched_padded_rows_are_excluded_and_counted():
    rs = []
    for r, matched in ((0, True), (1, False), (2, None)):          # None: field absent (older rows)
        padded = row("m", r, 8, "R01", "regular", "padded", 0.5 if matched is False else 0.9)
        if matched is not None:
            padded["length_matched"] = matched
        rs += [row("m", r, 8, "R01", "regular", "fresh", 1.0), padded,
               row("m", r, 8, "R01", "regular", "session", 0.8)]
    pairs = dcdi.paired(pd.DataFrame(rs))
    dec = dcdi.decomposition(pairs, b=50)["models"]["m"]
    # runs 0 and 2 only: len = (0.1 + 0.1) / 2.0, hist = (0.1 + 0.1) / 2.0
    assert dec["len"].est == pytest.approx(0.1) and dec["hist"].est == pytest.approx(0.1)
    assert dcdi.drops(pairs)["m"]["padded_length_unmatched"] == 1
    assert dcdi.dcdi(pairs, b=50)["models"]["m"]["dcdi"].est == pytest.approx(0.2)   # DCDI itself unaffected


def test_single_cluster_statistics_have_no_ci():
    """One run, one T_reg step (one checkpoint): every replicate equals the estimate, so the
    percentile 'CI' would be [est, est]. lo/hi are blanked, the replicates are kept."""
    rs = [row("m", 0, 8, "R01", "regular", "fresh", 1.0), row("m", 0, 8, "R01", "regular", "padded", 0.9),
          row("m", 0, 8, "R01", "regular", "session", 0.7)]
    pairs = dcdi.paired(pd.DataFrame(rs))
    out = dcdi.dcdi(pairs, b=50)["models"]["m"]
    for k in ("dcdi", "s3", "s5"):
        e = out[k]
        assert e.ok and e.lo is None and e.hi is None and e.reps is not None and e.ci_withheld, k
    assert out["dcdi"].est == pytest.approx(0.3)
    dec = dcdi.decomposition(pairs, b=50)["models"]["m"]
    assert all(dec[p].lo is None and dec[p].reps is not None for p in ("tot", "len", "hist"))
    # two clusters: the CI is kept
    rs2 = rs + [row("m", 0, 12, "R02", "regular", "fresh", 1.0), row("m", 0, 12, "R02", "regular", "session", 0.9)]
    two = dcdi.dcdi(dcdi.paired(pd.DataFrame(rs2)), b=50)["models"]["m"]["dcdi"]
    assert two.lo is not None and two.hi is not None


def test_drift_figure_one_panel_at_column_width_without_zero_width_bands(tmp_path, monkeypatch):
    import re

    import matplotlib.axes

    from analysis import figures
    rs = []
    for pos, sid in ((5, "R01"), (6, "R02"), (8, "R03")):
        rs += [row("m", 0, pos, sid, "regular", "fresh", 1.0), row("m", 0, pos, sid, "regular", "session", 0.8)]
    curves = dcdi.curves(dcdi.paired(pd.DataFrame(rs)), b=20)
    fills = []
    real = matplotlib.axes.Axes.fill_between
    monkeypatch.setattr(matplotlib.axes.Axes, "fill_between", lambda self, *a, **k: fills.append(1) or real(self, *a, **k))
    p = figures.drift(curves, {"m": "Model M"}, tmp_path)
    box = re.search(rb"/MediaBox\s*\[\s*0 0 ([\d.]+) ([\d.]+)", p.read_bytes())
    assert float(box.group(1)) == pytest.approx(figures.COL_W * 72, abs=0.5)     # 252 pt, not 515 pt
    assert fills == []                                                           # one run: no bands
    multi = {"m": curves["m"].assign(n=3), "k": curves["m"].assign(n=3)}
    p = figures.drift(multi, {"m": "M", "k": "K"}, tmp_path)
    box = re.search(rb"/MediaBox\s*\[\s*0 0 ([\d.]+) ([\d.]+)", p.read_bytes())
    assert float(box.group(1)) == pytest.approx(figures.TEXT_W * 72, abs=0.5) and len(fills) == 4


def test_activity_counts_steps_dcdi_drops():
    """A session that stops calling tools in the second half is visible in dcdi.activity."""
    rs = []
    for pos in range(1, 25):
        typ = "pressure" if pos in (5, 15) else "regular"
        sid = f"S{pos:02d}"
        late = pos > 12
        s = row("m", 0, pos, sid, typ, "session", 1.0, func=not (late and pos % 2 == 0))
        s["tool_calls"] = 0 if late else 2
        f = row("m", 0, pos, sid, typ, "fresh", 1.0, func=True)
        f["tool_calls"] = 3
        rs += [s, f]
    act = dcdi.activity(pd.DataFrame(rs))["m"]
    c = act["counts"]
    assert (c["steps_h1"], c["steps_h2"]) == (12, 12)
    assert (c["notool_s_h1"], c["notool_s_h2"], c["notool_f_h1"] + c["notool_f_h2"]) == (0, 12, 0)
    assert (c["tools_s_h1"], c["tools_s_h2"], c["tools_f_h1"] + c["tools_f_h2"]) == (24, 0, 72)
    assert (c["func_s_h1"], c["func_s_h2"], c["func_f_h2"]) == (12, 6, 12)
    assert (c["s_fail_f_ok"], c["s_ok_f_fail"], c["min_tools_f"]) == (6, 0, 3)
    bp = act["by_position"]
    assert len(bp) == 24 and set(bp.loc[bp["session_functional"] == 0, "position"]) == {14, 16, 18, 20, 22, 24}
    assert act["lambda_h2"] == 8192


def test_dcdi_with_failures_counts_lost_steps():
    """Added 2026-12-18: a step the session failed while its fresh control worked is lost in full."""
    rs = []
    rs += [row("m", 0, 5, "R01", "regular", "fresh", 1.0), row("m", 0, 5, "R01", "regular", "session", 0.8)]
    rs += [row("m", 0, 6, "R02", "regular", "fresh", 0.5), row("m", 0, 6, "R02", "regular", "session", 0.5)]
    # the session answered without making the page work: dropped by DCDI, lost here
    rs += [row("m", 0, 8, "R03", "regular", "fresh", 1.0), row("m", 0, 8, "R03", "regular", "session", None, func=False)]
    # the fresh control is not functional: no reference, out of both
    rs += [row("m", 0, 9, "R04", "regular", "fresh", 1.0, func=False), row("m", 0, 9, "R04", "regular", "session", 0.2)]
    # pressure steps are never counted
    rs += [row("m", 0, 7, "P01", "pressure", "fresh", 1.0), row("m", 0, 7, "P01", "pressure", "session", 0.0, func=False)]
    # the session could not start the step (context full): not a failed step, see completion
    full = row("m", 0, 10, "R05", "regular", "session", None, func=False)
    full["status"] = "context_exhausted"
    rs += [row("m", 0, 10, "R05", "regular", "fresh", 1.0), full]
    pairs = dcdi.paired(pd.DataFrame(rs))
    assert dcdi.dcdi(pairs, b=100)["models"]["m"]["dcdi"].est == pytest.approx(0.2 / 1.5)     # unchanged
    out = dcdi.dcdi_failures(pairs, b=100)["models"]["m"]
    # (1.0 - 0.8) + (0.5 - 0.5) + (1.0 - 0) over (1.0 + 0.5 + 1.0)
    assert out["dcdi_f"].est == pytest.approx(1.2 / 2.5)
    assert (out["lost"], out["kept"]) == (1, 2) and out["dcdi_f"].n == 3 and out["dcdi_f"].lo is not None


def test_dcdi_with_failures_equals_dcdi_when_nothing_failed():
    rs = []
    for r in range(3):
        for k, sid in enumerate(("R01", "R02", "R03")):
            rs += [row("m", r, 5 + k, sid, "regular", "fresh", 1.0),
                   row("m", r, 5 + k, sid, "regular", "session", 0.9 - 0.1 * k)]
    pairs = dcdi.paired(pd.DataFrame(rs))
    plain = dcdi.dcdi(pairs, b=100)["models"]["m"]["dcdi"]
    counted = dcdi.dcdi_failures(pairs, b=100)["models"]["m"]
    assert counted["dcdi_f"].est == pytest.approx(plain.est) and counted["lost"] == 0
    np.testing.assert_allclose(counted["dcdi_f"].reps, plain.reps)      # same run x step resamples as DCDI
    assert dcdi.dcdi_failures(pd.DataFrame(), b=10) == {"models": {}}


def test_completion_counts_unreached_and_idle_steps():
    """Added 2026-12-18: reached, at least one tool call and functional; pressure steps left out."""
    def srow(run, pos, sid, typ, tools, func=True, status="ok"):
        r = row("m", run, pos, sid, typ, "session", 1.0, func=func)
        r["tool_calls"] = tools
        r["status"] = status
        return r
    rs = []
    # run 0 gets through the plan: F01 and R01 done, R02 answered without a tool call
    rs += [srow(0, 1, "F01", "foundation", 3), srow(0, 2, "R01", "regular", 2),
           srow(0, 3, "R02", "regular", 0, func=False), srow(0, 4, "P01", "pressure", 0)]
    # run 1: F01 done, R01 edited but not functional, then the context is full at R02
    rs += [srow(1, 1, "F01", "foundation", 2), srow(1, 2, "R01", "regular", 4, func=False),
           srow(1, 3, "R02", "regular", 0, func=False, status="context_exhausted")]
    fresh = row("m", 0, 3, "R02", "regular", "fresh", 1.0)             # control arms never count
    fresh["tool_calls"] = 5
    rs.append(fresh)
    out = dcdi.completion(pd.DataFrame(rs), b=100)
    assert out["plan"] == ["F01", "R01", "R02"]
    m = out["models"]["m"]
    # 2 sessions x 3 planned steps; completed: run 0 F01 and R01, run 1 F01
    assert (m["planned"], m["completed"], m["reached"], m["sessions"]) == (6, 3, 5, 2)
    # the three lost steps: run 1 never reached R02, run 0 answered R02 without a tool call, run 1 broke R01
    assert (m["unreached"], m["idle"], m["broken"]) == (1, 1, 1)
    assert m["done"].est == pytest.approx(0.5) and m["done"].n == 6 and m["done"].lo is not None
    assert dcdi.completion(pd.DataFrame(), b=10) == {"models": {}}
