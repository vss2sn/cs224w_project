import pytest

from scripts.check_parity import compare_values


@pytest.mark.parametrize(("before", "after"), [
    ({}, []),
    ([], {}),
    ({"count": 1}, {"count": 1.0}),
    ({"ids": ["a", "b"]}, {"ids": ["b", "a"]}),
])
def test_comparator_rejects_schema_or_order_changes(before, after):
    with pytest.raises(AssertionError):
        compare_values(before, after)
