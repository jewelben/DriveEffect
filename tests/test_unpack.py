"""Training images are unpacked from Parquet files as they are on Hugging Face. Small files made here, no download."""
import io

import numpy as np
import pytest

pa, pq, Image = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet"), pytest.importorskip("PIL.Image")

from driving_action_effect import training_images  # noqa: E402


def png(image):
    out = io.BytesIO()
    Image.fromarray(image).save(out, "PNG")
    return {"bytes": out.getvalue(), "path": None}


def test_unpacked_once_and_read_again(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    (tmp_path / "noise").mkdir()
    n, rng = 12, np.random.default_rng(0)
    images = rng.integers(0, 256, (n, 32, 512), np.uint8)
    gap, acceleration = [None, *map(float, range(1, n))], [*map(float, range(n - 1)), None]
    rows = dict(image=[png(x) for x in images], drive=[0] * n, step=list(range(n)), acceleration=acceleration, steering=[0.0] * (n - 1) + [None], gap=gap,
                car_ahead=[None, *[3] * (n - 1)], speed=[20.0] * n, transition=[1 < k < n - 1 for k in range(n)])
    for part, use in enumerate((slice(0, 5), slice(5, 9), slice(9, n))):
        pq.write_table(pa.table({k: v[use] for k, v in rows.items()}), tmp_path / f"noise/train-{part:05d}-of-00003.parquet")
    for _ in range(2):  # the second time from the unpacked files
        d = training_images("noise", data=tmp_path)
        assert np.array_equal(d["images"], images) and d["transitions"].tolist() == list(range(2, n - 1))
        assert np.isnan(d["gap"][0]) and d["gap"][1:].tolist() == gap[1:] and np.isnan(d["action"][-1]).all() and d["car_ahead"][0] == -1
    assert sorted(f.name for f in next((tmp_path / "cache/driving-action-effect").glob("*/noise-train")).iterdir()) == ["drives.npz", "images.npy"]
