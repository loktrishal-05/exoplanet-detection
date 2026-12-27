"""Offline checks for the parts where a silent bug would fake a good score.

    pip install -r pipeline/requirements.txt onnxruntime pytest
    python -m pytest
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "models")]

import evaluate as ev  # noqa: E402
import export  # noqa: E402
import features  # noqa: E402
import filter as flt  # noqa: E402

PERIOD, DURATION_H = 5.0, 6.0


def light_curve(depth_even=1000, depth_odd=1000, secondary=0, noise=50, days=200):
    """30-min cadence star with box transits. Depths and noise in ppm."""
    time = np.arange(0, days, 0.5 / 24)
    flux = 1 + np.random.default_rng(0).normal(0, noise * 1e-6, len(time))
    epoch = np.round((time - 2) / PERIOD)
    in_transit = np.abs(time - 2 - epoch * PERIOD) < DURATION_H / 48
    flux -= in_transit * np.where(epoch % 2 == 0, depth_even, depth_odd) * 1e-6
    half = np.abs((time - 2) % PERIOD - PERIOD / 2) < DURATION_H / 48
    return time, flux - half * secondary * 1e-6


def measure(**kw):
    bls = {"period": PERIOD, "t0": 2.0, "duration_hr": DURATION_H, "snr": 10.0, "sde": 10.0}
    return features.extract(*light_curve(**kw), bls)


# ---- filtering ----

def test_filter_clips_upward_spikes_but_keeps_transits():
    time, flux = light_curve(depth_even=5000, depth_odd=5000)
    dips = flux < 0.998
    spikes = np.flatnonzero(~dips)[100::500]
    flux[spikes] += 0.01
    t, f, e, report = flt.filter_curve(time, flux, np.zeros_like(flux))
    assert not np.isin(time[spikes], t).any()
    # The rule that matters: a dip may be the planet, so none of it is clipped.
    assert np.isin(time[dips], t).all()
    assert len(t) == len(f) == len(e) == report["n_kept"]


def test_filter_drops_nans_and_rejects_broken_stars():
    time, flux = light_curve()
    flux[:100] = np.nan
    _, f, _, report = flt.filter_curve(time, flux, np.zeros_like(flux))
    assert report["n_nan_dropped"] == 100 and np.isfinite(f).all()
    flux[: int(len(flux) * 0.41)] = np.nan
    assert flt.filter_curve(time, flux, np.zeros_like(flux)) is None
    assert flt.filter_curve(np.array([]), np.array([]), np.array([])) is None


# ---- features ----

def test_features_recover_a_known_planet():
    f, global_view, local_view = measure()
    assert f["depth_ppm"] == pytest.approx(1000, abs=30)
    assert f["noise_ppm"] == pytest.approx(50, rel=0.1)
    assert f["odd_even_diff"] < 0.05 and f["secondary_ratio"] < 0.05
    assert f["n_transits"] == 40
    assert f["duty_cycle"] == pytest.approx(DURATION_H / 24 / PERIOD)
    assert global_view.shape == (512,) and local_view.shape == (128,)
    assert np.isfinite(global_view).all() and np.isfinite(local_view).all()


def test_features_expose_eclipsing_binary_fingerprints():
    assert measure(depth_odd=500)[0]["odd_even_diff"] > 0.3
    assert measure(secondary=400)[0]["secondary_ratio"] == pytest.approx(0.4, abs=0.05)


# ---- star-level split ----

def test_split_never_leaks_a_star_and_is_reproducible():
    df = pd.DataFrame({"target": [f"KIC {i // 3}" for i in range(600)]})
    split = export.star_level_split(df, seed=42)
    assert (split.groupby(df["target"]).nunique() == 1).all()
    stars = split.groupby(df["target"]).first().value_counts()
    assert stars.to_dict() == {"train": 140, "val": 30, "test": 30}
    assert split.equals(export.star_level_split(df, seed=42))
    assert not split.equals(export.star_level_split(df, seed=1))


# ---- calibration ----

def test_isotonic_is_monotonic_bounded_and_fixes_overconfidence():
    rng = np.random.default_rng(0)
    truth = rng.random(4000)
    y = (rng.random(4000) < truth).astype(float)
    score = truth ** 3  # ranks well, but the raw number is not a probability
    cal = ev.fit_isotonic(score[:2000], y[:2000])
    p = ev.apply_isotonic(cal, np.linspace(-1, 2, 500))
    assert (np.diff(p) >= 0).all() and p.min() >= 0 and p.max() <= 1
    held_out = ev.apply_isotonic(cal, score[2000:])
    assert ev.ece(y[2000:], held_out) < 0.05 < ev.ece(y[2000:], score[2000:])


# ---- shipped model: ONNX and browser JSON match XGBoost ----

def test_onnx_and_browser_json_match_the_trained_model():
    ort = pytest.importorskip("onnxruntime")
    xgb = pytest.importorskip("xgboost")
    saved = ROOT / "models" / "saved"
    report = json.loads((saved / "eval_report.json").read_text())
    web = json.loads((ROOT / "web" / "model.json").read_text())
    assert web["features"] == report["features"]
    assert web["medians"] == report["medians"]
    assert web["calibration"] == json.loads((saved / "xgb_calibration.json").read_text())
    assert web["threshold"] == json.loads((saved / "xgb_threshold.json").read_text())["threshold"]

    booster = xgb.Booster()
    booster.load_model(saved / "xgb_planet.json")
    medians = np.array(report["medians"])
    x = (medians * np.random.default_rng(1).lognormal(0, 0.8, (500, len(medians)))).astype(np.float32)
    expected = booster.predict(xgb.DMatrix(x, feature_names=report["features"]))
    assert np.ptp(expected) > 0.5  # rows span both classes, so agreement means something
    session = ort.InferenceSession(str(saved / "xgb_planet.onnx"), providers=["CPUExecutionProvider"])
    got = np.asarray(session.run(["probabilities"], {"features": x})[0])[:, 1]
    np.testing.assert_allclose(got, expected, atol=1e-5)
