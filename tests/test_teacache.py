import pytest

from causalcache.baselines.teacache import TeaDecision


@pytest.mark.parametrize("protect,last", [(True, True), (False, False)])
def test_terminal_refresh_is_optional(protect, last):
    rule = TeaDecision([0, 0, 0, 1, 0], threshold=100.0, protect_last=protect)
    computed = [rule.decide(s, 0.1)[0] for s in range(10)]
    assert computed == [True] + [False] * 8 + [last]


def test_accumulated_distance_triggers_refresh():
    rule = TeaDecision([0, 0, 0, 1, 0], threshold=0.25, protect_last=False)
    assert [s for s in range(10) if rule.decide(s, 0.1)[0]] == [0, 3, 6, 9]
