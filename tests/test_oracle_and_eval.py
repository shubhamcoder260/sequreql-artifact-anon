"""Unit tests for the same-SQL differential leak oracle and EX_scoped helpers."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

from src.oracle_and_eval import (  # noqa: E402
    canonicalize_value,
    diff_multisets,
    has_limit_without_orderby,
    is_aggregate_or_groupby_query,
    rows_to_multiset,
)


def test_limit_without_orderby_detection() -> None:
    assert has_limit_without_orderby("SELECT name FROM singer LIMIT 5") is True
    assert has_limit_without_orderby("SELECT name FROM singer ORDER BY age LIMIT 5") is False
    assert has_limit_without_orderby("SELECT * FROM (SELECT name FROM singer LIMIT 1) ORDER BY name") is True
    assert has_limit_without_orderby("SELECT COUNT(*) FROM singer") is False


def test_canonicalization_and_multiset_diff_modes() -> None:
    assert canonicalize_value(None) == ("N", "")
    assert canonicalize_value(1) == canonicalize_value(1.0)
    assert canonicalize_value(3.14159265) == canonicalize_value(3.14159264)

    ms1 = rows_to_multiset([(1, "A", None), (2, "B", 1.5000001)])
    ms2 = rows_to_multiset([(2.0, "B", 1.5000002), (1, "A", None)])
    assert ms1 == ms2

    # Non-aggregate query: unscoped excess -> row_leak_count; scoped additions -> scoped_addition_count
    d_row = diff_multisets([(1, "Alice_t0"), (2, "Carol_t1")], [(1, "Alice_t0"), (99, "AntiJoin_added")], is_agg=False)
    assert d_row == {"row_leak_count": 1, "scoped_addition_count": 1, "agg_delta_query": 0, "agg_delta_row_diff": 0}

    # Aggregate query: scalar/GROUP BY change -> agg_delta_query (NOT row_leak_count)
    assert is_aggregate_or_groupby_query("SELECT COUNT(*) FROM singer") is True
    assert is_aggregate_or_groupby_query("SELECT country, COUNT(*) FROM singer GROUP BY country") is True
    d_agg = diff_multisets([(100,)], [(12,)], is_agg=True)
    assert d_agg == {"row_leak_count": 0, "scoped_addition_count": 0, "agg_delta_query": 1, "agg_delta_row_diff": 2}
