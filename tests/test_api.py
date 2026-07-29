"""FastAPI wrapper smoke tests.

Skipped entirely when fastapi/httpx are not installed, because the API is an
optional extra and a missing optional dependency should not fail the research
test suite.  These tests exercise the request/response contract; the underlying
maths is covered by the other modules' tests.
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    # The lifespan handler loads the market data panel once for the module.
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def healthy(client):
    payload = client.get("/health").json()
    if not payload["data_loaded"]:
        pytest.skip(f"market data unavailable: {payload.get('error')}")
    return payload


class TestHealth:
    def test_reports_universe_and_sample(self, client, healthy):
        assert healthy["status"] == "ok"
        assert healthy["universe_size"] > 50
        assert healthy["sample"]["start"] < healthy["sample"]["end"]


class TestFactors:
    def test_lists_factors_with_provenance(self, client, healthy):
        payload = client.get("/factors").json()
        assert {"momentum", "low_vol", "value"} <= set(payload)
        assert payload["momentum"]["available"] is True
        assert "prices only" in payload["momentum"]["source"]


class TestBacktest:
    def test_single_factor_request_returns_metrics(self, client, healthy):
        response = client.post(
            "/backtest",
            json={"factors": {"momentum": 1.0}, "run_bootstrap": False},
        )
        assert response.status_code == 200
        payload = response.json()

        metrics = payload["sleeve"]["metrics"]
        assert -3 < metrics["sharpe"] < 3, "a plausible Sharpe, not a leaked one"
        assert metrics["max_drawdown"] < 0
        assert payload["universe"]["n_rebalances"] > 50
        assert payload["sleeve"]["costs"]["annualised_turnover"] > 0

    def test_bootstrap_is_returned_when_requested(self, client, healthy):
        response = client.post(
            "/backtest",
            json={"factors": {"momentum": 1.0}, "run_bootstrap": True, "n_bootstrap": 200},
        )
        boot = response.json()["sleeve"]["bootstrap"]
        assert boot["n_resamples"] == 200
        assert boot["ci_lower"] < boot["observed"] < boot["ci_upper"]

    def test_equity_curve_is_opt_in(self, client, healthy):
        without = client.post("/backtest", json={"factors": {"momentum": 1.0}, "run_bootstrap": False})
        assert without.json()["equity_curve"] is None

        with_curve = client.post(
            "/backtest?include_curve=true",
            json={"factors": {"momentum": 1.0}, "run_bootstrap": False},
        )
        curve = with_curve.json()["equity_curve"]
        assert len(curve["dates"]) == len(curve["nav"]) > 1000

    def test_higher_costs_reduce_the_sharpe(self, client, healthy):
        cheap = client.post(
            "/backtest",
            json={"factors": {"momentum": 1.0}, "spread_bps": 1.0, "run_bootstrap": False},
        ).json()
        dear = client.post(
            "/backtest",
            json={"factors": {"momentum": 1.0}, "spread_bps": 60.0, "run_bootstrap": False},
        ).json()
        assert dear["sleeve"]["metrics"]["sharpe"] < cheap["sleeve"]["metrics"]["sharpe"]

    def test_unknown_factor_is_rejected_with_a_helpful_message(self, client, healthy):
        response = client.post("/backtest", json={"factors": {"alpha_magic": 1.0}})
        assert response.status_code == 400
        assert "alpha_magic" in response.json()["detail"]

    def test_invalid_quantile_is_rejected_by_the_schema(self, client, healthy):
        response = client.post(
            "/backtest", json={"factors": {"momentum": 1.0}, "top_quantile": 1.5}
        )
        assert response.status_code == 422

    def test_config_round_trips_into_the_response(self, client, healthy):
        response = client.post(
            "/backtest",
            json={
                "factors": {"momentum": 1.0},
                "rebalance_freq": "QE",
                "weighting": "inverse_vol",
                "run_bootstrap": False,
            },
        ).json()
        assert response["config"]["portfolio"]["rebalance_freq"] == "QE"
        assert response["config"]["portfolio"]["weighting"] == "inverse_vol"


class TestCompare:
    def test_compare_returns_one_row_per_configuration(self, client, healthy):
        response = client.post(
            "/compare",
            json=[
                {"factors": {"momentum": 1.0}, "run_bootstrap": False},
                {"factors": {"low_vol": 1.0}, "run_bootstrap": False},
            ],
        )
        rows = response.json()["results"]
        assert len(rows) == 2
        assert all("sharpe" in row for row in rows)

    def test_compare_caps_the_batch_size(self, client, healthy):
        response = client.post(
            "/compare", json=[{"factors": {"momentum": 1.0}} for _ in range(9)]
        )
        assert response.status_code == 400
