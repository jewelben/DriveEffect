# Changelog

## 0.3.1

- On PyPI: `pip install driveeffect`
- The paper is on arXiv, and the citation has its number
- The README and the description of `Effect` say more exactly what a ratio of 0 means: the model learns no effect on average. It can still react to single actions
- The README says why the effect has to be measured: the prediction error on expert driving does not reveal a reversed effect
- The README says how to download the examples, how large their data are, and which versions of Python work
- `examples/latent_model.py` shows its expected output, and says that the comparison with the paper needs at least two seeds
- The guide says how far apart the errors of `check_wrapper` are for a model that uses the action, and for one that does not

The measurement and the data have not changed.

## 0.3.0

- New name: DriveEffect, `import driveeffect`
- Models can return PyTorch tensors, also with gradients, from a GPU or in `bfloat16`
- `check_wrapper(..., seed=2)` checks a model on the drives that it was trained on. Before, it always used those of seed 1
- The training images are also unpacked on Windows
- Two new examples to copy: `examples/any_model.py` for any model and any data, and `examples/latent_model.py` for models that predict latents
- The README says how to report a result. `save` also writes the version of the data and the number of test states, and `compare_with_paper` marks results with fewer than 300 states
- A warning if the change read from the real images is more than twice the true change, which points to a wrong unit or time
- `load_test(seed=2)` gives the test states with which the paper tests its models of this seed, and `evaluate(..., test=...)` uses other test states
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

- `python -m driveeffect demo`: the reversed effect in two small tables of drives, without a download
- Data and example models are downloaded from Hugging Face when they are first needed. A folder in `data=...` or `DRIVEEFFECT_DATA` works as before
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
