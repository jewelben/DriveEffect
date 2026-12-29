# Changelog

## 0.3.0

- Models can return PyTorch tensors, also with gradients, from a GPU or in `bfloat16`
- `check_wrapper(..., seed=2)` checks a model on the drives that it was trained on. Before, it always used those of seed 1
- The training images are also unpacked on Windows
- The README shows when to use this tool, the dataset or the code of the paper

The measurement has not changed.

## 0.2.2

- `evaluate` and `evaluate_images` accept test files with any number of changed actions per state, not only 25. The results for our test states have not changed

## 0.2.1

- The figure of `plot` shows the sign by its color, as in the paper: red for the wrong sign, blue for the correct one, gray without a clear sign or if the result is not interpreted
- `compare_with_paper` and the README also show the models that generate images, with the names of the inputs in the paper: single frame, three frames, three frames + actions
- The README shows the main figure of the paper

The measurement, the names of the functions and the names of the files have not changed.

## 0.2.0

- New name: `driving-action-effect`, imported as `driving_action_effect` (before: `action-effect`)
- `python -m driving_action_effect demo`: the reversed effect in two small tables of drives, without a download
- Data and example models are downloaded from Hugging Face when they are first needed. A folder in `data=...` or `ACTION_EFFECT_DATA` works as before
- `save`, `load`: results as JSON. `plot`: imagined against true change
- `over_seeds`: mean and interval over models trained with different seeds. `compare_with_paper`: the same in a table with the models of the paper
- Two example models that generate images, and `batch` in `evaluate_images` to test many states at once
- `examples/train_image_model.py`: train the image model of the paper and measure its effect. With noise and three frames, one run gave 1.05 after one step and 1.01 after five
- `examples/quickstart.ipynb`: the demo, the test images and two trained models in a notebook
- A shorter README. The details are now in `docs/guide.md`
- License of the data and models: CC BY-NC 4.0, for non-commercial use only. The code stays under MIT
- Training drives as Parquet files with a preview on Hugging Face, for seeds 1 to 3, and 100 validation drives per dataset:
  `training_images(name, seed=2)`, `training_images(name, split="validation")`

- `check_wrapper` needs to know the training drives (`trained_on`), and warns if the inputs look wrong
- Results below 0.1 in size are called "close to zero". The figure says when a result is not interpreted
- `dataset`: options for the limits, and clearer messages for tables that are not sorted or have other columns

The measurement itself has not changed.

## 0.1.0

- First version
