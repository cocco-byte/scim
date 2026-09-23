import numpy as np
import pytest
from scipy.stats import norm

from src.inventory_optimization import calc_eoq, calc_reorder_point, calc_safety_stock


def test_safety_stock_scales_with_sqrt_lead_time():
    z = norm.ppf(0.95)
    ss_7d = calc_safety_stock(z, demand_std=10, lead_time_days=7)
    ss_28d = calc_safety_stock(z, demand_std=10, lead_time_days=28)
    # lead time quadruples -> safety stock should double (sqrt scaling)
    assert ss_28d == pytest.approx(ss_7d * 2, rel=1e-6)


def test_safety_stock_zero_variability_is_zero():
    ss = calc_safety_stock(z_score=1.65, demand_std=0, lead_time_days=10)
    assert ss == 0


def test_higher_service_level_requires_more_safety_stock():
    ss_90 = calc_safety_stock(norm.ppf(0.90), demand_std=5, lead_time_days=10)
    ss_99 = calc_safety_stock(norm.ppf(0.99), demand_std=5, lead_time_days=10)
    assert ss_99 > ss_90


def test_reorder_point_equals_lead_time_demand_plus_safety_stock():
    rop = calc_reorder_point(avg_daily_demand=20, lead_time_days=5, safety_stock=15)
    assert rop == 20 * 5 + 15


def test_eoq_matches_known_textbook_case():
    # classic EOQ textbook example: D=1000/yr, S=$50/order, cost*rate=$2/unit/yr
    # EOQ = sqrt(2*1000*50/2) = sqrt(50000) ~= 223.6
    eoq = calc_eoq(annual_demand=1000, ordering_cost=50, unit_cost=20, holding_cost_rate=0.10)
    assert eoq == pytest.approx(223.6, abs=0.5)


def test_eoq_increases_with_demand():
    eoq_low = calc_eoq(annual_demand=100, ordering_cost=50, unit_cost=20, holding_cost_rate=0.10)
    eoq_high = calc_eoq(annual_demand=10000, ordering_cost=50, unit_cost=20, holding_cost_rate=0.10)
    assert eoq_high > eoq_low


def test_calc_functions_are_vectorized():
    z = np.array([1.65, 1.96, 2.33])
    std = np.array([5, 5, 5])
    lt = np.array([10, 10, 10])
    result = calc_safety_stock(z, std, lt)
    assert len(result) == 3
    assert np.all(np.diff(result) > 0)  # higher z -> more safety stock
