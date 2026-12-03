import numpy as np
import pytest

from quantlab import sma


def test_sma_matches_manual_average():
    out = sma([1, 2, 3, 4, 5], 3)
    assert np.isnan(out[:2]).all()
    assert out[2:].tolist() == [2.0, 3.0, 4.0]


def test_window_of_one_is_identity():
    assert sma([4.0, 5.0, 6.0], 1).tolist() == [4.0, 5.0, 6.0]


@pytest.mark.parametrize("window", [0, -1, 6])
def test_invalid_window_raises(window):
    with pytest.raises(ValueError):
        sma([1, 2, 3, 4, 5], window)
