"""Known answers in the simulator. Needs the data in a folder (ACTION_EFFECT_DATA), otherwise skipped: a test never downloads them."""
import os

import numpy as np
import pytest

from driving_action_effect import check_wrapper, evaluate, load_test, training_images

if not os.environ.get("ACTION_EFFECT_DATA"):
    pytest.skip("no data", allow_module_level=True)


class Columns:
    """Latents are the mean brightness of each column, so no training is needed. It imagines what the subclass returns."""
    test = None

    def encode(self, images):
        return images.reshape(len(images), 32, 512).mean(1)

    def imagine(self, images, past_actions, actions):
        assert images.shape == (3, 32, 512) and past_actions.shape == (2, 2) and actions.shape[::2] == (25, 2)
        return np.repeat(np.repeat(self.encode(images[-1:])[None], 25, 0), actions.shape[1], 1)


class Real(Columns):
    """Returns the real later images, with the effect multiplied by scale."""

    def __init__(self, scale):
        self.scale, self.at = scale, {im[-1].tobytes(): k for k, im in enumerate(load_test()["images"])}

    def imagine(self, images, past_actions, actions):
        later = LATER[self.at[images[-1].tobytes()]]
        z = np.stack([self.encode(later[:, h]) for h in range(2)], 1)
        z = z[:1] + self.scale * (z - z[:1])
        return z[:, [0, 1, 1, 1, 1][:actions.shape[1]]]


LATER = load_test()["later_images"]


def test_a_model_that_ignores_the_action_gives_zero():
    for effect in evaluate(Columns(), states=60).values():
        assert effect.ratio == 0 and effect.correct_sign == 0


@pytest.mark.parametrize("scale", [1.0, -1.0])
def test_real_later_images_give_the_ceiling(scale):
    for effect in evaluate(Real(scale), states=60).values():
        assert effect.ratio == pytest.approx(scale * effect.ceiling)


def test_wrong_shapes_are_named():
    class Wrong(Columns):
        def imagine(self, *a):
            return super().imagine(*a)[:, 0]
    with pytest.raises(ValueError, match="imagine must return"):
        evaluate(Wrong(), states=20)


@pytest.mark.parametrize("name, accelerations", [("expert", 0.38), ("noise", 2.06)])
def test_training_images(name, accelerations):
    d = training_images(name)
    i = d["transitions"]
    assert len(i) == 100_000 and d["images"].shape[1:] == (32, 512) and len(d["images"]) == len(d["drive"]) == len(d["gap"])
    assert (d["drive"][i - 2] == d["drive"][i + 1]).all() and np.isfinite(d["action"][i - 2]).all()
    assert d["action"][i, 0].std() == pytest.approx(accelerations, abs=0.01)


def test_validation_drives():
    d = training_images("noise", split="validation")
    assert d["drive"].max() == 99 and len(d["images"]) == len(d["drive"]) == 8000 and len(d["transitions"]) == 7700


def test_wrapper_check_of_a_model_that_never_changes_its_latent():
    with pytest.warns(UserWarning, match="does not use the current action"):
        r = check_wrapper(Columns(), "noise", moments=50)
    assert r["error"] > 0 and list(r.values()) == pytest.approx([r["error"]] * 3)
