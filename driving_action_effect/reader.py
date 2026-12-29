"""Read a known quantity from the latents of a model with ridge regression."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .measure import array

PENALTIES = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def fit_reader(latents, values, drive):
    """Return (read, r2): a function from latents to values, and its R^2 on drives that were left out.

    The penalty with the smallest error over five folds of whole drives is used. Fit the reader on real images only, never on
    imagined ones, and on drives that are not used for the test.
    """
    latents, values, drive = array(latents), array(values, float), array(drive)
    if not (np.isfinite(latents).all() and np.isfinite(values).all() and values.std() > 0):
        raise ValueError("The latents and values must be finite, and the values must vary")
    mean, scale = values.mean(), values.std()
    target, folds = (values - mean) / scale, list(GroupKFold(5).split(latents, groups=drive))

    def error(penalty):
        return np.mean((target - cross_val_predict(make_pipeline(StandardScaler(), Ridge(alpha=penalty)), latents, target, cv=folds)) ** 2)
    errors = [error(p) for p in PENALTIES]
    model = make_pipeline(StandardScaler(), Ridge(alpha=PENALTIES[int(np.argmin(errors))])).fit(latents, target)
    return lambda z: model.predict(z) * scale + mean, float(1 - min(errors))
