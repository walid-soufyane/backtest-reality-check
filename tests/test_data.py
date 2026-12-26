import numpy as np
import pandas as pd
import pytest

from backtest_reality_check import SyntheticMarketConfig, generate_prices, load_prices_csv, simple_returns


def test_same_seed_is_bit_identical():
    a = generate_prices(seed=123, n_days=300)
    b = generate_prices(seed=123, n_days=300)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_differs():
    a = generate_prices(seed=1, n_days=300)
    b = generate_prices(seed=2, n_days=300)
    assert not np.allclose(a.to_numpy(), b.to_numpy())


def test_shape_index_and_positivity():
    prices = generate_prices(n_days=500, n_assets=5)
    assert prices.shape == (500, 5)
    assert list(prices.columns) == [f"ASSET_{i:02d}" for i in range(5)]
    assert prices.index.is_monotonic_increasing and not prices.index.has_duplicates
    assert (prices > 0).all().all()
    assert np.allclose(prices.iloc[0], 100.0)
    assert prices.attrs["config"]["n_assets"] == 5


def test_config_object_and_overrides():
    cfg = SyntheticMarketConfig(n_days=50, n_assets=2, seed=9)
    a = generate_prices(cfg)
    b = generate_prices(cfg, seed=10)
    assert a.shape == (50, 2)
    assert b.attrs["config"]["seed"] == 10


def test_planted_autocorrelation_is_recoverable():
    # With no market factor, idiosyncratic AR(1) should show up in lag-1 autocorrelation.
    prices = generate_prices(n_days=20000, n_assets=4, autocorr=0.3, annual_market_vol=0.0, seed=5)
    r = simple_returns(prices).dropna()
    rho = np.mean([r[c].autocorr(1) for c in r.columns])
    assert 0.25 < rho < 0.35


@pytest.mark.parametrize(
    "kwargs",
    [{"n_days": 1}, {"n_assets": 0}, {"autocorr": 1.0}, {"annual_idio_vol": -0.1}, {"initial_price": 0}],
)
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):
        generate_prices(**kwargs)


def test_load_prices_csv(tmp_path):
    path = tmp_path / "prices.csv"
    path.write_text("date,AAA,BBB\n2024-01-01,10,12.5\n2024-01-02,11,12\n")
    expected = pd.DataFrame(
        {"AAA": [10.0, 11.0], "BBB": [12.5, 12.0]},
        index=pd.DatetimeIndex(["2024-01-01", "2024-01-02"], name="date"),
    )
    pd.testing.assert_frame_equal(load_prices_csv(path), expected)


def test_load_prices_csv_custom_dates(tmp_path):
    path = tmp_path / "prices.csv"
    path.write_text("A,day\n10,20240101\n11,20240102\n")
    prices = load_prices_csv(str(path), date_column="day")
    assert prices.index[0] == pd.Timestamp("2024-01-01")
    raw = load_prices_csv(path, date_column="day", parse_dates=False)
    assert raw.index.tolist() == ["20240101", "20240102"]


@pytest.mark.parametrize(
    ("rows", "problem"),
    [
        ("2024-01-02,10\n2024-01-01,11", "not sorted ascending"),
        ("2024-01-01,10\n2024-01-01,11", "duplicate timestamps"),
        ("2024-01-01,0", "non-positive prices"),
        ("2024-01-01,-1\n2024-01-01,2", "duplicate timestamps.*non-positive prices"),
        ("2024-01-01,", "missing values"),
        ("2024-01-01,inf", "infinite values"),
        ("2024-02-30,10", "invalid dates"),
        (",10", "Missing"),
        ("", "price frame is empty"),
    ],
)
def test_load_prices_csv_rejects_bad_data(tmp_path, rows, problem):
    path = tmp_path / "prices.csv"
    path.write_text(f"date,A\n{rows}\n")
    with pytest.raises(ValueError, match=problem):
        load_prices_csv(path)


def test_load_prices_csv_requires_date_column(tmp_path):
    path = tmp_path / "prices.csv"
    path.write_text("day,A\n2024-01-01,10\n")
    with pytest.raises(ValueError, match="Missing date column 'date'"):
        load_prices_csv(path)
