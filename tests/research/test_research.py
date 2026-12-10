import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from research.metrics_extra import (calibration_slope_intercept, delong_two_models, ece_equal_mass, logit, net_benefit)
from research.protocol import QUICK, Protocol
from research.stats import holm, nb_interval, nb_ttest, wilcoxon_p


def test_calibration_slope_and_intercept_recover_known_values():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 20000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    c = calibration_slope_intercept(y, p)
    assert abs(c["slope"] - 1) < 0.08 and abs(c["intercept"]) < 0.06            # perfectly calibrated
    p_over = 1 / (1 + np.exp(-2 * logit(p)))                                   # over-confident predictions
    assert abs(calibration_slope_intercept(y, p_over)["slope"] - 0.5) < 0.05   # slope ~ 1/2
    p_shift = 1 / (1 + np.exp(-(logit(p) + 1.0)))                              # systematically too high
    assert calibration_slope_intercept(y, p_shift)["intercept"] < -0.8


def test_ece_equal_mass_zero_for_calibrated_and_large_for_miscalibrated():
    rng = np.random.default_rng(1)
    p = rng.uniform(size=50000); y = (rng.uniform(size=p.size) < p).astype(int)
    assert ece_equal_mass(y, p) < 0.01
    assert ece_equal_mass(y, np.clip(p * 0.4, 0, 1)) > 0.15


def test_net_benefit_matches_hand_calculation():
    y = np.array([1, 1, 0, 0, 0, 1, 0, 0, 0, 0]); p = np.array([.9, .8, .7, .2, .1, .4, .3, .2, .1, .05])
    nb, nb_all = net_benefit(y, p, [0.5])
    assert nb[0] == pytest.approx(2 / 10 - 1 / 10 * 1.0)             # 2 TP, 1 FP at t=0.5 (odds 1)
    assert nb_all[0] == pytest.approx(0.3 - 0.7 * 1.0)               # treat-all: prev - (1-prev)*odds
    nb2, _ = net_benefit(y, p, [0.25]); assert nb2[0] == pytest.approx(3 / 10 - 2 / 10 * (1 / 3))


def test_delong_matches_sklearn_auc_and_detects_difference():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 400)
    good = y * 1.5 + rng.normal(size=400); weak = y * 0.2 + rng.normal(size=400)
    r = delong_two_models(y, good, weak)
    assert r["auc1"] == pytest.approx(roc_auc_score(y, good)) and r["auc2"] == pytest.approx(roc_auc_score(y, weak))
    assert r["p"] < 0.001
    same = delong_two_models(y, good, good); assert same["p"] == 1.0 and same["diff"] == 0
    # independent check: DeLong's SE of the AUC difference agrees with a bootstrap estimate
    boot = []
    for _ in range(400):
        i = rng.integers(0, 400, 400)
        if 0 < y[i].sum() < 400:
            boot.append(roc_auc_score(y[i], good[i]) - roc_auc_score(y[i], weak[i]))
    assert abs(r["se"] - np.std(boot, ddof=1)) / np.std(boot, ddof=1) < 0.2
    close = delong_two_models(y, good, good + rng.normal(scale=1e-3, size=400)); assert abs(close["diff"]) < 0.005 and 0 <= close["p"] <= 1


def test_holm_known_example_and_monotone():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5]) == [0.5]
    assert all(a <= 1 for a in holm([0.9, 0.95, 0.99]))


def test_nadeau_bengio_interval_is_wider_than_naive_and_ttest_sane():
    v = np.array([0.95, 0.97, 0.96, 0.98, 0.95, 0.96, 0.97, 0.96, 0.95, 0.97])
    iv = nb_interval(v, n_train=450, n_test=113)
    naive = 2.262 * v.std(ddof=1) / np.sqrt(len(v))
    assert (iv["hi"] - iv["lo"]) / 2 > naive                       # correction inflates the interval
    assert nb_ttest(np.zeros(10), 450, 113)["p"] == 1.0
    assert nb_ttest(np.full(10, 0.01) + np.linspace(0, 1e-4, 10), 450, 113)["p"] < 0.001
    assert wilcoxon_p(np.zeros(5)) == 1.0


def test_nb_interval_is_truncated_to_valid_range_and_flagged():
    iv = nb_interval([0.99, 1.0, 0.995, 1.0, 0.98, 1.0], 450, 113, bounds=(0.0, 1.0))
    assert iv["hi"] <= 1.0 and iv["truncated"] is True
    assert nb_interval([0.5, 0.6, 0.55], 450, 113, bounds=(0.0, 1.0))["truncated"] is False


def test_protocol_hash_is_stable_and_sensitive():
    assert Protocol().digest() == Protocol().digest()
    assert Protocol().digest() != Protocol(seed=1).digest() and QUICK.digest() != Protocol().digest()


def test_quick_run_end_to_end_is_complete_and_deterministic(dataset_csv, tmp_path):
    from research.run_all import main
    o1, o2 = tmp_path / "a", tmp_path / "b"
    assert main(["--data", str(dataset_csv), "--out", str(o1), "--quick"]) == 0
    r = json.loads((o1 / "results.json").read_text())
    for key in ("models", "primary", "pairwise_vs_reference", "delong_vs_primary", "calibration", "decision_curve", "strata", "ablation",
                "noise", "learning_curve", "permutation_test", "leakage_demo", "roc_pooled", "data", "protocol_hash"):
        assert key in r, key
    assert r["primary"] in r["models"] and r["data"]["n"] == 569 and r["data"]["n_malignant"] == 212
    m = r["models"][r["primary"]]["metrics"]
    assert all(0 <= v["metrics"]["cal.auroc"]["hi"] <= 1 and v["metrics"]["cal.auroc"]["lo"] >= 0 for v in r["models"].values())  # bounded
    assert 0.9 < m["cal.auroc"]["mean"] <= 1 and m["cal.auroc"]["lo"] <= m["cal.auroc"]["mean"] <= m["cal.auroc"]["hi"]
    assert 0 < r["permutation_test"]["p_value"] <= 1 and r["permutation_test"]["null_mean"] < 0.65   # null ~ chance
    assert [a["features"] for a in r["ablation"]][0] == "all 30" and len(r["noise"]) == len(r["protocol"]["noise_levels"])
    noise = {n["relative_noise"]: n["auroc"] for n in r["noise"]}; assert noise[0.0] >= noise[0.1] - 0.02  # noise cannot help
    dca = r["decision_curve"]; assert len(dca["thresholds"]) == len(dca["model"]) == len(dca["treat_all"])
    assert (o1 / "manifest.json").exists() and (o1 / "protocol.json").exists()
    assert json.loads((o1 / "protocol.json").read_text())["hash"] == r["protocol_hash"]
    assert main(["--data", str(dataset_csv), "--out", str(o2), "--quick"]) == 0
    r2 = json.loads((o2 / "results.json").read_text())
    assert r["models"] == r2["models"] and r["decision_curve"] == r2["decision_curve"] and r["primary"] == r2["primary"]


def _quick_results(dataset_csv, tmp_path):
    from research.run_all import main
    main(["--data", str(dataset_csv), "--out", str(tmp_path / "ro"), "--quick"])
    return tmp_path / "ro" / "results.json"


def test_paper_generator_is_traceable_and_latex_safe(dataset_csv, tmp_path):
    import re
    from paper.make_paper import main as make
    res = _quick_results(dataset_csv, tmp_path); r = json.loads(res.read_text())
    out = tmp_path / "gen"
    assert make(["--results", str(res), "--out", str(out)]) == 0
    draft = (out / "manuscript_draft.md").read_text()
    assert "{{" not in draft                                            # every token resolved
    m = r["models"][r["primary"]]["metrics"]["cal.auroc"]
    assert f"{m['mean']:.3f} ({m['lo']:.3f} to {m['hi']:.3f})" in draft  # numbers come straight from results.json
    assert r["protocol_hash"] in draft and r["data"]["sha256"][:16] in draft
    assert draft.count("[AUTHORS") >= 5                                   # human-writing markers present
    assert "has not been performed" in draft and "no claim of novelty" in draft
    assert "NOT DONE" in (out / "TRIPOD_AI_status.md").read_text()      # external validation flagged as missing
    assert "No independent external validation was performed" in draft
    nums = (out / "numbers.tex").read_text()
    assert all(re.fullmatch(r"[A-Za-z]+", name) for name in re.findall(r"\\newcommand\{\\(\w+)\}", nums))
    for tex in ("tables.tex", "numbers.tex"):                            # a bare % would comment out LaTeX and corrupt tables
        for line in (out / tex).read_text().splitlines():
            if line.startswith("%"):
                continue
            assert not re.search(r"(?<!\\)%", line), (tex, line)
    assert all(0 <= v["metrics"]["cal.auroc"][k] <= 1 for v in r["models"].values() for k in ("lo", "hi"))


def test_paper_builds_to_pdf_when_toolchain_available(dataset_csv, tmp_path):
    import shutil
    if not (shutil.which("pandoc") and shutil.which("latexmk")):
        return  # optional toolchain; the generator itself is tested above
    import paper.make_paper as mp
    res = _quick_results(dataset_csv, tmp_path)
    mp.HERE = mp.HERE  # build in place (main.tex lives next to generated/)
    assert mp.main(["--results", str(res), "--build-pdf"]) == 0
    assert (mp.HERE / "main.pdf").exists() and (mp.HERE / "main.pdf").stat().st_size > 20000
