# Changelog

## 0.2.0

- New name: `driving-action-effect`, imported as `driving_action_effect` (before: `action-effect`)
- `python -m driving_action_effect demo`: the reversed effect in two small tables of drives, without a download
- Data and example models are downloaded from Hugging Face when they are first needed. A folder in `data=...` or `ACTION_EFFECT_DATA` works as before
- `save`, `load`: results as JSON. `plot`: imagined against true change
- `over_seeds`: mean and interval over models trained with different seeds. `compare_with_paper`: the same in a table with the models of the paper
- Two example models that generate images, and `batch` in `evaluate_images` to test many states at once
- License of the data and models: CC BY-NC 4.0, for non-commercial use only. The code stays under MIT
- `training_images` names the two datasets if another one is asked for

The measurement itself has not changed.

## 0.1.0

- First version
