import pytest

from winprob.numerics.confidence import Z_95, wilson_interval


# Reference bounds computed separately, by bisecting the score equation
# (p_hat - p)^2 = z^2 p (1 - p) / n in 40-digit arithmetic.
@pytest.mark.parametrize(
    "wins,n,low,high",
    [
        (0, 100, 0.0, 0.03699349820698568),
        (50, 100, 0.4038315303659956, 0.5961684696340044),
        (81, 100, 0.7222115462093562, 0.8748524849023126),
        (100, 100, 0.9630065017930143, 1.0),
        (0, 1, 0.0, 0.7934506856227626),
        (1, 1, 0.20654931437723742, 1.0),
    ],
)
def test_matches_known_wilson_values(wins, n, low, high):
    assert wilson_interval(wins / n, n) == pytest.approx((low, high), abs=1e-12)


@pytest.mark.parametrize("n", [1, 2, 3, 7, 100, 9_999, 100_000, 1_000_000])
def test_no_wins_and_all_wins_keep_a_nonzero_width(n):
    # exact equality on the pinned side: no floating-point residue allowed
    low, high = wilson_interval(0.0, n)
    assert low == 0.0
    assert high == pytest.approx(Z_95**2 / (n + Z_95**2))

    low, high = wilson_interval(1.0, n)
    assert low == pytest.approx(n / (n + Z_95**2))
    assert low < 1.0
    assert high == 1.0


@pytest.mark.parametrize("n", [1, 2, 3, 10, 97, 1_000])
def test_bounds_stay_in_unit_interval_and_contain_p_hat(n):
    for wins in range(n + 1):
        p_hat = wins / n
        low, high = wilson_interval(p_hat, n)
        assert 0.0 <= low <= p_hat <= high <= 1.0
        assert low < high
