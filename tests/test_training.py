"""The training drives without the data: small Parquet files made here have to give the same arrays back."""
import io

import numpy as np
import pytest

from driving_action_effect import training_images

pa, pq, Image = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet"), pytest.importorskip("PIL.Image")


def test_parquet_files_give_the_same_arrays(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, (9, 32, 512), np.uint8)

    def png(x):
        out = io.BytesIO()
        Image.fromarray(x).save(out, "PNG")
        return {"bytes": out.getvalue(), "path": None}
    columns = {"image": [png(x) for x in images], "drive": [0] * 5 + [1] * 4, "step": [0, 1, 2, 3, 4, 0, 1, 2, 3], "acceleration": [1.0, 2.0, 3.0, 4.0, None, 5.0, 6.0, 7.0, None],
               "steering": [0.0] * 4 + [None] + [0.1] * 3 + [None], "gap": [None, 20.0, 21.0, 22.0, 23.0, 30.0, None, 31.0, 32.0], "car_ahead": [None, 7, 7, 7, 7, 8, None, 8, 8],
               "speed": [25.0] * 9, "transition": [False, False, True, True, False, False, False, True, False]}
    table = pa.table(columns)
    (tmp_path / "expert").mkdir()
    for i in range(3):
        pq.write_table(table.slice(3 * i, 3), tmp_path / f"expert/train_seed2-{i:05d}-of-00003.parquet")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    for _ in range(2):  # the second time from the unpacked files
        d = training_images("expert", seed=2, data=tmp_path)
        assert (d["images"] == images).all() and d["transitions"].tolist() == [2, 3, 7] and d["drive"].tolist() == columns["drive"]
        assert np.isnan(d["gap"][[0, 6]]).all() and d["gap"][1] == 20 and d["car_ahead"].tolist() == [-1, 7, 7, 7, 7, 8, -1, 8, 8]
        assert np.isnan(d["action"][[4, 8]]).all() and d["action"][2].tolist() == [3, 0]
    assert not list((tmp_path / "cache").rglob("*.tmp"))


@pytest.mark.parametrize("wrong", [{"name": "random"}, {"name": "expert", "seed": 4}, {"name": "expert", "split": "test"}, {"name": "expert", "split": "validation", "seed": 2}])
def test_wrong_names_are_refused(wrong):
    with pytest.raises(ValueError, match="must be"):
        training_images(**wrong)
