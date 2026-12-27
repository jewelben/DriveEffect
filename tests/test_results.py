"""What surrounds the measurement: download, demo, files, seeds, figure."""
import json
import subprocess
import sys
import types

import numpy as np
import pytest

from driving_action_effect import PAPER, action_effect_ratio, compare_with_paper, load, over_seeds, plot, save
from driving_action_effect.simulator import REPOSITORY, data_file


def results(scale, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    true = rng.normal(0, 1, (60, 8))
    return {k: action_effect_ratio(true, scale / k * true + rng.normal(0, noise, true.shape), real=true, steps=k) for k in (1, 5)}


def test_saved_results_return_unchanged(tmp_path):
    before = results(-3.0)
    save(before, tmp_path / "a.json", seed=1, trained_on="expert")
    after = load(tmp_path / "a.json")
    assert after == before and list(after) == [1, 5] and after[1].verdict == "reversed"
    assert json.loads((tmp_path / "a.json").read_text())["about"] == {"seed": 1, "trained_on": "expert"}


def test_interval_over_seeds(tmp_path):
    files = []
    for seed, scale in enumerate((-1.0, -2.0, -3.0)):
        files.append(tmp_path / f"{seed}.json")
        save(results(scale, 0), files[-1])
    s = over_seeds(files)[1]
    half = 4.302652729911275 * 1 / 3 ** 0.5  # t(0.975, 2 degrees of freedom) * sd / sqrt(3)
    assert s.values == pytest.approx((-1, -2, -3)) and s.mean == pytest.approx(-2) and s.interval == pytest.approx((-2 - half, -2 + half))
    assert s.verdict == "no clear sign"  # although every single model is clearly reversed


def test_seeds_need_two_models_with_the_same_steps():
    with pytest.raises(ValueError, match="at least two"):
        over_seeds([results(1.0)])
    with pytest.raises(ValueError, match="different steps"):
        over_seeds([results(1.0), {1: results(1.0)[1]}])


def test_a_poor_reader_is_not_interpreted_over_seeds_either():
    true = np.random.default_rng(0).normal(0, 1, (60, 8))
    bad = [{1: action_effect_ratio(true, s * true, real=0.3 * true)} for s in (1.0, 1.1)]
    assert over_seeds(bad)[1].verdict.startswith("not interpreted")
    assert compare_with_paper(bad, "mine").splitlines()[-1].endswith("(not interpreted) | – |")


def test_table_with_the_paper():
    lines = compare_with_paper([results(0.9, 0), results(1.1, 0)], "mine", "three").splitlines()
    assert len(lines) == 2 + len(PAPER) + 1 and {line.count("|") for line in lines} == {6}
    assert lines[2] == "| expert (paper) | one | 8 | −14.20 ± 3.10 | −2.40 ± 0.37 |"
    assert lines[-1].startswith("| **mine** | three | 2 | 1.00 ± 1.27 |")


def test_figure(tmp_path):
    pytest.importorskip("matplotlib")
    assert len(plot(results(-3.0), tmp_path / "a.png").axes) == 2 and (tmp_path / "a.png").stat().st_size > 10_000
    assert len(plot(results(0.5)[1]).axes) == 1
    save(results(-3.0), tmp_path / "a.json")
    with pytest.raises(ValueError, match="no points"):
        plot(load(tmp_path / "a.json"))


def test_a_folder_is_used_and_never_filled(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # any import would fail
    (tmp_path / "test.npz").touch()
    monkeypatch.delenv("ACTION_EFFECT_DATA", raising=False)
    assert data_file("test.npz", tmp_path) == tmp_path / "test.npz"
    monkeypatch.setenv("ACTION_EFFECT_DATA", str(tmp_path))
    assert data_file("test.npz") == tmp_path / "test.npz"
    with pytest.raises(FileNotFoundError, match="downloaded automatically"):
        data_file("models/x.safetensors")


def test_only_the_named_file_is_downloaded(tmp_path, monkeypatch, capsys):
    asked = []
    fake = types.SimpleNamespace(try_to_load_from_cache=lambda **k: None, hf_hub_download=lambda **k: asked.append(k) or str(tmp_path / "test.npz"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", types.SimpleNamespace(GatedRepoError=KeyError))
    monkeypatch.delenv("ACTION_EFFECT_DATA", raising=False)
    monkeypatch.chdir(tmp_path)
    assert data_file("test.npz") == tmp_path / "test.npz"
    assert [(k["repo_id"], k["filename"], k["repo_type"], len(k["revision"])) for k in asked] == [(REPOSITORY, "test.npz", "dataset", 40)]
    assert "274 MB" in capsys.readouterr().out


def test_missing_access_says_what_to_do(tmp_path, monkeypatch):
    class Gated(Exception):
        pass

    def refuse(**k):
        raise Gated
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(try_to_load_from_cache=lambda **k: None, hf_hub_download=refuse))
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", types.SimpleNamespace(GatedRepoError=Gated))
    monkeypatch.delenv("ACTION_EFFECT_DATA", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(PermissionError, match="hf auth login"):
        data_file("test.npz")


def test_demo_shows_the_effect_without_data(tmp_path):
    text = subprocess.run([sys.executable, "-m", "driving_action_effect", "demo"], capture_output=True, text=True, check=True, cwd=tmp_path,
                          env={**__import__("os").environ, "ACTION_EFFECT_DATA": ""}).stdout
    assert [line.split("]")[-1].strip() for line in text.splitlines() if " image" in line and "[" in line] == ["reversed", "no clear sign", "reversed", "correct sign"]
