from datetime import date

from sar_financial_graphrag.sec.filings import derive_required_quarters, fiscal_quarter_of, fiscal_year_of, quarter_minus
from sar_financial_graphrag.sec.statements import drift_adjusted_sign


def test_quarter_minus_crosses_fiscal_years():
    assert quarter_minus((2026, 2), 1) == (2026, 1)
    assert quarter_minus((2026, 1), 1) == (2025, 4)
    assert quarter_minus((2026, 1), 8) == (2024, 1)


def test_required_quarters_are_t_minus_1_to_4_and_8():
    req = derive_required_quarters(2026, 1)
    assert req == {(2026, 1), (2025, 4), (2025, 3), (2025, 2), (2025, 1), (2024, 1)}


def test_fiscal_labels_for_non_calendar_year():
    # fiscal year ends 30 September
    assert fiscal_quarter_of(date(2024, 12, 31), "0930") == 1
    assert fiscal_year_of(date(2024, 12, 31), "0930") == 2025
    assert fiscal_quarter_of(date(2025, 9, 30), "0930") == 4
    assert fiscal_year_of(date(2025, 9, 30), "0930") == 2025


def test_drift_adjusted_sign():
    assert drift_adjusted_sign(100, 110, 125) == "yes"   # +15 vs +10
    assert drift_adjusted_sign(100, 110, 115) == "no"    # +5 vs +10
    assert drift_adjusted_sign(None, 110, 115) is None
