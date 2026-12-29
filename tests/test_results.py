"""What surrounds the measurement: download, demo, files, seeds, figure."""
import json
import subprocess
import sys
import types

import numpy as np
import pytest

from driveeffect import PAPER, action_effect_ratio, compare_with_paper, load, over_seeds, plot, save
from driveeffect.plot import CORRECT, OPEN, WRONG, sign_color
from driveeffect.simulator import REPOSITORY, data_file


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
    lines = compare_with_paper([results(0.9, 0), results(1.1, 0)], "mine", "three frames").splitlines()
    assert len(lines) == 2 + len(PAPER) + 1 and {line.count("|") for line in lines} == {6}
    assert lines[2] == "| expert (paper, predicts latents) | single frame | 8 | −14.2 ± 3.1 | −2.40 ± 0.37 |"
    assert "| expert with noise (paper, predicts images) | three frames + actions | 5 | +1.05 ± 0.01 | +1.01 ± 0.00 |" in lines
    assert lines[-1].startswith("| **mine** | three frames | 2 | +1.00 ± 1.27 |")


def test_figure(tmp_path):
    pytest.importorskip("matplotlib")
    assert len(plot(results(-3.0), tmp_path / "a.png").axes) == 2 and (tmp_path / "a.png").stat().st_size > 10_000
    assert len(plot(results(0.5)[1]).axes) == 1
    save(results(-3.0), tmp_path / "a.json")
    with pytest.raises(ValueError, match="no points"):
        plot(load(tmp_path / "a.json"))


def test_colors_of_the_figure():
    true = np.random.default_rng(0).normal(0, 1, (60, 8))
    noise = np.random.default_rng(1).normal(0, 5, true.shape)
    effect = lambda imagined, **more: action_effect_ratio(true, imagined, **more)  # noqa: E731
    assert [sign_color(e) for e in (effect(-3 * true), effect(0.5 * true), effect(noise), effect(0.5 * true, real=0.3 * true))] == [WRONG, CORRECT, OPEN, OPEN]


def test_a_folder_is_used_and_never_filled(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # any import would fail
    (tmp_path / "test.npz").touch()
    monkeypatch.delenv("DRIVEEFFECT_DATA", raising=False)
    assert data_file("test.npz", tmp_path) == tmp_path / "test.npz"
    monkeypatch.setenv("DRIVEEFFECT_DATA", str(tmp_path))
    assert data_file("test.npz") == tmp_path / "test.npz"
    with pytest.raises(FileNotFoundError, match="downloaded automatically"):
        data_file("models/x.safetensors")


def test_only_the_named_file_is_downloaded(tmp_path, monkeypatch, capsys):
    asked = []
    fake = types.SimpleNamespace(try_to_load_from_cache=lambda **k: None, hf_hub_download=lambda **k: asked.append(k) or str(tmp_path / "test.npz"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", types.SimpleNamespace(RepositoryNotFoundError=KeyError))
    monkeypatch.delenv("DRIVEEFFECT_DATA", raising=False)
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
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", types.SimpleNamespace(RepositoryNotFoundError=Gated))
    monkeypatch.delenv("DRIVEEFFECT_DATA", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(PermissionError, match="hf auth login"):
        data_file("test.npz")


def test_demo_shows_the_effect_without_data(tmp_path):
    text = subprocess.run([sys.executable, "-m", "driveeffect", "demo"], capture_output=True, text=True, check=True, cwd=tmp_path,
                          env={**__import__("os").environ, "DRIVEEFFECT_DATA": ""}).stdout
    assert [line.split("]")[-1].strip() for line in text.splitlines() if " frame" in line and "[" in line] == ["reversed", "no clear sign", "reversed", "correct sign"]


def table(tmp_path, text, *options):
    file = tmp_path / "drives.csv"
    file.write_text(text)
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "driveeffect", "dataset", str(file), *options], capture_output=True, text=True)
    assert "Traceback" not in r.stderr
    return r


def test_the_table_check_says_what_is_wrong(tmp_path):
    row = "a,{:.1f},20,10,1\n".format
    assert "Sort the rows" in table(tmp_path, "drive,time,gap,speed,car_ahead\n" + row(1) + row(.5) + row(2)).stderr
    assert "one row every 0.5 s" in table(tmp_path, "drive,time,gap,speed,car_ahead\n" + "".join(row(i / 10) for i in range(9))).stderr
    assert "Found: drive, Gap, speed" in table(tmp_path, "drive,Gap,speed\na,20,10\n").stderr
    assert "not positive" in table(tmp_path, "drive,gap,speed\na,0,10\nb,20,10\n").stderr
    assert "sorted by time" in table(tmp_path, "drive,gap,speed\na,20,10\nb,20,10\n").stderr


def test_the_limits_of_the_table_check_can_be_changed(tmp_path):
    from pathlib import Path
    import driveeffect
    text = (Path(driveeffect.__file__).parent / "demo-expert.csv").read_text()
    few, all_ = (table(tmp_path, text, "--farthest", x) for x in ("20", "200"))
    assert "beyond 20 m" in few.stdout and few.stdout != all_.stdout and "1 is correct, below 0 reversed" in all_.stdout


def test_one_result_is_not_a_list():
    with pytest.raises(TypeError, match="list"):
        over_seeds({1: None})


def test_a_quick_look_is_marked(tmp_path):
    from dataclasses import replace
    full = [{k: replace(r, states=300) for k, r in results(1.0, seed=s).items()} for s in (0, 1)]
    quick = [full[0], {k: replace(r, states=60) for k, r in full[1].items()}]
    save(quick[1], tmp_path / "quick.json")
    assert load(tmp_path / "quick.json")[1].states == 60 and over_seeds(quick)[1].states == 60
    assert "quick look" not in compare_with_paper(full) and "quick look, 60 of 300 test states" in compare_with_paper(quick)
