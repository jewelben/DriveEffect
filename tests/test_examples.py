"""The examples run as they are and give known answers."""
import importlib.util
import os
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).parents[1] / "examples"


def example(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("effect", [1, 0.5, 0, -1])
def test_any_model(effect):
    e = example("any_model")
    found = e.measure(e.MyModel(effect), e.moments())
    assert found.ratio == pytest.approx(effect, abs=0.02) and found.ceiling == pytest.approx(1, abs=0.02)


def test_moments_without_a_car_are_left_out():
    e = example("any_model")
    chosen = e.moments()
    chosen[0]["gap"] = 200.0  # outside of the image
    assert e.measure(e.MyModel(1), chosen).pairs == len(chosen) - 1


@pytest.mark.skipif(not os.environ.get("DRIVEEFFECT_DATA"), reason="no data")
@pytest.mark.parametrize("data", ["expert", "noise"])
def test_latent_model(data):
    from driveeffect import check_wrapper, evaluate, training_images
    model = example("latent_model").MyModel(training_images(data))
    check = check_wrapper(model, data, moments=100)
    assert check["error"] < check["error_no_change"] and check["error"] < check["error_other_actions"]
    effect = evaluate(model, states=20, progress=False)
    assert all(e.verdict == {"expert": "reversed", "noise": "correct sign"}[data] and e.ceiling == pytest.approx(1, abs=0.05) for e in effect.values())


def test_any_model_without_a_simulator():
    """With recordings, the lines about the real images are deleted, as the example says."""
    text = (EXAMPLES / "any_model.py").read_text(encoding="utf-8")
    start, middle, end = text.index("def real_image"), text.index("def moments"), text.index("def measure")
    measure = "\n".join(line for line in text[end:].split("\n") if "real" not in line)
    names = {"__name__": "copy"}
    exec(text[:start] + text[middle:end] + measure, names)
    found = names["measure"](names["MyModel"](-1), names["moments"]())
    assert found.ratio == pytest.approx(-1, abs=0.02) and found.ceiling is None
