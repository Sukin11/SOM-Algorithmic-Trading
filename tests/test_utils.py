"""Unit tests for shared utility functions."""

import numpy as np
import pytest

from som_algo_trading.utils import max_drawdown


class TestMaxDrawdown:

    def test_includes_initial_capital_as_peak(self):
        # The first observed equity is post-return; the initial 1.0
        # capital must be included when measuring the drawdown.
        equity = np.array([0.90, 0.95, 1.05])
        assert max_drawdown(equity) == pytest.approx(-0.10)

    def test_drawdown_from_later_peak(self):
        equity = np.array([1.10, 0.99, 1.05])
        assert max_drawdown(equity) == pytest.approx(-0.10)

    def test_no_drawdown(self):
        equity = np.array([1.01, 1.02, 1.05])
        assert max_drawdown(equity) == pytest.approx(0.0)

    def test_empty_curve_returns_zero(self):
        assert max_drawdown(np.array([])) == 0.0

    @pytest.mark.parametrize("equity", [
        np.array([1.0, np.nan]),
        np.array([1.0, np.inf]),
        np.array([1.0, 0.0]),
        np.array([1.0, -0.1]),
    ])
    def test_invalid_equity_raises(self, equity):
        with pytest.raises(ValueError):
            max_drawdown(equity)

    def test_accepts_list_input(self):
        assert max_drawdown([0.90, 0.95]) == pytest.approx(-0.10)
