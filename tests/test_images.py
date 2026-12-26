"""The gap measured in images. The first tests draw their own images, the others need the downloaded data."""
import numpy as np
import pytest

from action_effect import evaluate_images, load_test, measure_gap
from action_effect.images import EGO, compared, followed
from action_effect.simulator import data_folder

try:
    data_folder()
    DATA = True
except FileNotFoundError:
    DATA = False


def drawn(gap, lane=1, ahead=True):
    """A road with the car itself and a car ahead, whose rear is at a position between two columns."""
    x = np.full((32, 512), 60.0)
    rows = slice(8 * lane + 2, 8 * lane + 6)
    x[rows, EGO - 14:EGO + 14] = 140
    if ahead:
        start = EGO + 14 + gap * 6
        cover = np.clip(np.arange(512) + 1 - start, 0, 1) * (np.arange(512) < start + 28)
        x[rows] += cover * 45
    return x


@pytest.mark.parametrize("lane", range(4))
def test_known_gaps(lane):
    gaps = np.array([5.0, 12.3, 20.05, 40.0])
    gap, side = measure_gap(np.stack([drawn(g, lane) for g in gaps]).round().astype(np.uint8))
    assert np.abs(gap - gaps).max() < 0.03 and side == pytest.approx([(8 * lane + 3.5) / 2] * 4, abs=0.05)


def test_no_number_without_a_car_ahead():
    assert np.isnan(measure_gap(drawn(10, ahead=False)[None])[0]).all()
    assert np.isnan(measure_gap(np.full((2, 32, 512), 60))[0]).all()


def test_wrong_shape_is_named():
    with pytest.raises(ValueError, match="32, 512"):
        measure_gap(np.zeros((2, 512, 32)))


def test_a_jump_is_another_car_until_the_gap_returns():
    gap = np.array([[20, 20.5, 45, 21, 21.5]])
    assert np.isnan(followed(gap, np.array([20.0]))).tolist() == [[False, False, True, False, False]]


def test_known_answers_and_unread_draws():
    rng = np.random.default_rng(0)
    true = rng.normal(20, 1, (40, 25))
    drive = np.arange(40) // 4
    for scale in (1, 0, -1, -14):
        read = (true[:, :1] + scale * (true - true[:, :1]))[..., None] + rng.normal(0, 3, (40, 1, 8))  # the same noise for all actions
        read[:, 3, :3] = np.nan   # still more than half of the draws
        read[:4, 5, :6] = np.nan  # too few
        effect = compared(true, read, drive, 1)
        assert effect.ratio == pytest.approx(scale, abs=1e-9) and effect.measurable == pytest.approx(1 - 4 / 960)


@pytest.mark.skipif(not DATA, reason="no data")
def test_real_later_images():
    test = load_test()
    at = {im[-1].tobytes(): k for k, im in enumerate(test["images"])}

    def real(images, past_actions, actions, draw):
        later = test["later_images"][at[images[-1].tobytes()]]
        return later[:, [0, 1, 1, 1, 1][:actions.shape[1]]]

    def same(images, past_actions, actions, draw):
        return np.broadcast_to(images[-1], (25, actions.shape[1], 32, 512))
    for s, effect in evaluate_images(real, draws=1, states=100).items():
        assert 0.97 < effect.ratio < 1.03 and 0.97 < effect.ceiling < 1.03 and effect.measurable > 0.9, (s, effect)
    for effect in evaluate_images(same, draws=1, states=30).values():
        assert effect.ratio == 0 and effect.ceiling > 0.9
