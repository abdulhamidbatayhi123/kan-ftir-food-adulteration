import numpy as np
from paper2.figures2 import plot_mean_spectra2, plot_cv_box2, plot_parity
from paper2.loaders import load_oil


def test_mean_spectra_writes_png(tmp_path):
    ds = load_oil()
    out = tmp_path / "spec.png"
    plot_mean_spectra2(ds, out)
    assert out.exists() and out.stat().st_size > 0


def test_cv_box_writes_png(tmp_path):
    cv = {"PLS": {"R2_mean": [0.9, 0.92, 0.88]}, "KAN": {"R2_mean": [0.87, 0.9, 0.85]}}
    out = tmp_path / "box.png"
    plot_cv_box2(cv, ["PLS", "KAN"], out)
    assert out.exists()


def test_parity_writes_png(tmp_path):
    y = np.linspace(0, 100, 30)
    preds = {"PLS": y + np.random.randn(30), "KAN": y + np.random.randn(30)}
    out = tmp_path / "parity.png"
    plot_parity(y, preds, out, title="test")
    assert out.exists()
