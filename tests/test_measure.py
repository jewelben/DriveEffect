"""Known answers for the measure and the dataset check. No data needed."""
import numpy as np
import pytest

from driveeffect import check_dataset, check_table, fit_reader, action_effect_ratio, true_gap_change

RNG = np.random.default_rng(1)
TRUE = RNG.normal(size=(60, 24))
DRIVE = np.repeat(np.arange(12), 5)


@pytest.mark.parametrize("scale", [1.0, 0.0, -14.2, 0.4])
def test_scaled_truth_gives_the_scale(scale):
    e = action_effect_ratio(TRUE, scale * TRUE + 1e-14, TRUE, DRIVE)  # with rounding errors
    assert e.ratio == pytest.approx(scale) and e.interval == pytest.approx((scale, scale)) and e.ceiling == pytest.approx(1)
    assert e.verdict == {1.0: "correct sign", 0.4: "correct sign", 0.0: "no clear sign", -14.2: "reversed"}[scale]


def test_nothing_is_said_when_the_quantity_cannot_be_read():
    e = action_effect_ratio(TRUE, -TRUE, 0.6 * TRUE, DRIVE, steps=5)
    assert e.readable is False and "not interpreted" in str(e)
    assert action_effect_ratio(TRUE, -TRUE, 0.6 * TRUE, DRIVE, steps=1).verdict == "reversed"
    assert "not checked" in action_effect_ratio(TRUE, -TRUE, drive=DRIVE).verdict


def test_missing_true_changes_are_left_out():
    true, imagined = TRUE.copy(), 0.5 * TRUE
    true[3, 4:], imagined[3, 4:] = np.nan, np.nan
    e = action_effect_ratio(true, imagined, drive=DRIVE)
    assert e.ratio == pytest.approx(0.5) and e.pairs == TRUE.size - 20
    imagined[0, 0] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        action_effect_ratio(true, imagined, drive=DRIVE)


def test_interval_covers_the_effect_about_as_often_as_it_says():
    hits = 0
    for s in range(200):
        r = np.random.default_rng(s)
        true, own = r.normal(size=(40, 6)), r.normal(0.3, 0.4, size=40)  # each drive has its own effect around 0.3
        low, high = action_effect_ratio(true, own[:, None] * true).interval
        hits += low <= 0.3 <= high
    assert 0.88 <= hits / 200 <= 0.99


class Tensor:
    """Behaves like a PyTorch tensor with gradients on a GPU: NumPy may only read it after detach and cpu."""

    def __init__(self, x, steps=("detach", "cpu")):
        self.x, self.steps, self.dtype = x, steps, "torch.float32"

    def __getattr__(self, name):
        if self.steps and name == self.steps[0]:
            return lambda: Tensor(self.x, self.steps[1:])
        raise AttributeError(name)

    def __array__(self, dtype=None, copy=None):
        if self.steps:
            raise RuntimeError(f"call {self.steps[0]} first")
        return np.asarray(self.x, dtype)


def test_tensors_are_accepted():
    e = action_effect_ratio(Tensor(TRUE), Tensor(0.5 * TRUE), Tensor(TRUE), DRIVE)
    assert e.ratio == pytest.approx(0.5) and e.ceiling == pytest.approx(1)


def test_torch_tensors_are_accepted():
    torch = pytest.importorskip("torch")
    e = action_effect_ratio(torch.tensor(TRUE), torch.tensor(0.5 * TRUE, dtype=torch.bfloat16, requires_grad=True), drive=torch.tensor(DRIVE))
    assert e.ratio == pytest.approx(0.5, abs=0.01)


def test_braking_opens_the_gap():
    assert true_gap_change(-1.0, 0.5) == pytest.approx(0.125) and true_gap_change([1.0, 2.0], 1.0) == pytest.approx([-0.5, -1.0])


def test_reader_is_judged_on_other_drives():
    z = RNG.normal(size=(500, 8))
    read, r2 = fit_reader(z, z @ np.arange(8) + 3, np.repeat(np.arange(25), 20))
    assert r2 > 0.999 and read(z) == pytest.approx(z @ np.arange(8) + 3, abs=0.02)
    assert fit_reader(z, RNG.normal(size=500), np.repeat(np.arange(25), 20))[1] < 0.05


def drives(reacts, n=40, steps=300, dt=0.5):
    """A car follows another one whose speed varies slowly. It reacts to the closing speed, or accelerates at random."""
    rows = []
    for d in range(n):
        r, gap, own, other = np.random.default_rng([7, d]), 40.0, 25.0, 25.0
        for _ in range(steps):
            rows.append((d, gap, own))
            a = (0.05 * (gap - 40) + 0.6 * (other - own) if reacts else 0) + r.normal(0, 0.3)
            lead = -0.1 * (other - 25) + r.normal(0, 0.3)
            gap += (other - own) * dt + 0.5 * (lead - a) * dt ** 2
            own, other = own + a * dt, other + lead * dt
    return map(np.array, zip(*rows))


def test_reacting_drivers_reverse_the_effect_for_one_image():
    d, gap, speed = drives(True)
    check = check_table(gap, speed, d, farthest=200)
    assert check.one_image[2] < 0 and check.three_images[1] > 0.5 and "reversed" in str(check)


def test_random_accelerations_give_the_true_effect():
    d, gap, speed = drives(False)
    check = check_table(gap + 1e4, speed, d, slowest=-1e9, farthest=1e9)
    assert check.one_image[1] < 1 < check.one_image[2] and check.three_images[0] == pytest.approx(1, abs=0.1)


def test_a_change_of_the_car_ahead_is_not_a_change_of_the_gap():
    d, gap, speed = drives(True)
    ahead = np.zeros(len(d), int)
    jump = np.arange(len(d)) % 50 >= 25
    gap, ahead = gap + 15 * jump, ahead + jump
    with_id, without = check_table(gap, speed, d, ahead, farthest=200), check_table(gap, speed, d, farthest=200)
    assert with_id.samples < without.samples and with_id.three_images[1] > 0


def test_wrong_inputs_are_named():
    with pytest.raises(ValueError, match="same shape"):
        action_effect_ratio(TRUE, TRUE[:, 1:])
    with pytest.raises(ValueError, match="one label"):
        action_effect_ratio(TRUE, TRUE, drive=DRIVE[:-1])
    with pytest.raises(ValueError, match="without missing values"):
        check_dataset(np.full((5, 4), np.nan), np.zeros(5), np.arange(5))
    with pytest.raises(ValueError, match="No moment"):
        check_table(np.full(20, np.nan), np.full(20, 10.0), np.repeat([0, 1], 10))


def test_one_number_for_the_true_change():
    imagined = RNG.normal(-0.125, 0.01, size=300)
    assert action_effect_ratio(true_gap_change(1.0, 0.5), imagined, drive=np.repeat(np.arange(30), 10)).ratio == pytest.approx(1, abs=0.02)


def test_likely_mistakes_are_named():
    d, gap, speed = drives(True, n=4)
    with pytest.raises(ValueError, match="need NaN"):
        check_table(np.where(np.arange(len(gap)) % 9, gap, 0), speed, d)
    with pytest.warns(UserWarning, match="km/h"):
        check_table(gap, speed * 3.6, d, np.zeros(len(d)), farthest=200)
    with pytest.warns(UserWarning, match="car_ahead"):
        check_table(gap, speed, d, farthest=200)


def test_names_of_drives_do_not_matter():
    d, gap, speed = drives(True, n=12)
    number, text = (check_table(gap, speed, x, np.zeros(len(d)), farthest=200) for x in (d, d.astype(str)))
    assert number == text and "rows are left out" in str(number)


@pytest.mark.parametrize("scale, words", [(-0.03, "reversed, but close to zero"), (0.02, "correct sign, but close to zero"), (-0.2, "reversed")])
def test_small_effects_are_called_small(scale, words):
    assert action_effect_ratio(TRUE, scale * TRUE, TRUE, DRIVE).verdict == words


def test_a_wrong_time_or_unit_is_noticed_in_the_real_images():
    true = np.random.default_rng(0).normal(0, 1, (50, 4))
    with pytest.warns(UserWarning, match="4.0 times the true change"):
        action_effect_ratio(true / 4, true, real=true)
