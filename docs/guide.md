# Guide

Details of [DriveEffect](../README.md). In short:

1. [Any model, any data](#1-any-model-any-data): you read the gap yourself and pass arrays
2. [Train and test in our simulator](#2-train-and-test-in-our-simulator): the test does everything, for models trained on our images
3. [Check a dataset before training](#3-check-a-dataset-before-training)
4. [Data](#data): files, download by hand

## 1. Any model, any data

This is the part for large video models, or any model trained on other data. Change the action at some moments, let the model
imagine the result, and read the gap from what it imagines.

```python
from driveeffect import action_effect_ratio, true_gap_change

# gap_original, gap_changed: gap (m) read from the two imagined futures of each moment, [n]
# drive: which drive each moment comes from, [n]
# acceleration_change: how much harder the car accelerates in gap_changed (m/s², negative for braking), [n] or one number
result = action_effect_ratio(
    true=true_gap_change(acceleration_change, seconds=0.5),   # held for 0.5 s until the gap is read
    imagined=gap_changed - gap_original,                      # changed minus original: the other way round turns the sign
    drive=drive)
print(result)                                                 # AER, 95% interval, and what it means
```

`seconds` must be the time from the change of the action to the image from which the gap is read. For 1 m/s² and 0.5 s, `true_gap_change` gives 0.125 m.
In our simulator, the true change is 0.120 m, since it moves the cars in steps of 0.02 s. If you change several actions per
moment, give `true` and `imagined` as [moments, actions].

**A wrong `seconds` or unit changes the size, not the sign.** With `seconds=1` instead of 0.5, a correct model gets 0.25 and is still called "correct sign". So check both if the
ratio is far from 1.

**If your model starts from random noise, use the same noise for both futures,** or average many draws. Otherwise the difference between two random futures hides the small effect of the
action, and the interval becomes wide.

The printed words are only about the sign, and whether the interval excludes 0. The size is in the ratio: −0.03 is reversed, but close to zero.
Moments for which the gap could not be read are left out if `true` is NaN there.

**Also check how well you can read the gap.** With a poor reader, the result can be near zero or far off for *any* model. In a simulator, read the
gap in the same way from the real images after each of the two actions:

```python
    real=real_gap_changed - real_gap_original,   # [n], read from real images with the same reader
    steps=1,                                     # how often the model continued from its own prediction until the gap is read
```

The tool then also prints a *ceiling*: what a perfect model would get with this reader. If it is below 0.5 for `steps=1`, or 0.7 for more, the effect
is not interpreted, as in the paper. A model with 10 images per second, read after 0.5 s, has `steps=5`.
Do not divide by the ceiling. An effect can also be above it, since the model can be too strong.
In recordings nobody drove the changed action. There you can compare the change of the gap read from the real later images with the
measured change:

```python
ceiling = action_effect_ratio(true=measured_change, imagined=read_change, drive=drive).ratio
```

Below the same limits, do not interpret the effect.

The ratio is a least-squares slope through the origin over all moments and actions. [Donaghy (2026)](https://arxiv.org/abs/2612.11367) uses similar
coefficients for the effect on other agents.

`fit_reader(latents, gap, drive)` fits a linear reader, as used in the paper. Fit it on real images only, on drives that are not in the test.

## 2. Train and test in our simulator

Train your model on our images, then wrap it in two functions. [`examples/train_image_model.py`](../examples/train_image_model.py) shows the whole way for a small image model.

```python
from driveeffect import check_wrapper, evaluate, training_images

data = training_images("expert")               # or "noise"

class MyModel:
    def encode(self, images):                  # [n, 32, 512] uint8, gray -> [n, d]
        ...
    def imagine(self, images, past_actions, actions):
        # images: the last three, [3, 32, 512], images[-1] is now
        # past_actions: the two between them, [2, 2]
        # actions: 25 alternatives for the next steps, [25, steps, 2]
        # both: acceleration in m/s², then steering in rad
        ...                                    # -> [25, steps, d], in the space of encode

print(check_wrapper(MyModel(), trained_on="expert", seed=1))   # first: does the model receive what it was trained with?
for steps, effect in evaluate(MyModel()).items():
    print(steps, effect)
```

All inputs are NumPy arrays. Outputs can be NumPy arrays or PyTorch tensors, also from a GPU. **Run `check_wrapper` first.** With a wrong order, unit or timing of the actions, or images scaled in another
way than in training, `evaluate` still gives plausible effects. `check_wrapper` imagines one step on the training drives:

- `error` should be about as large as your prediction loss at the end of training, and below `error_no_change`.
- `error_other_actions` is the same with the actions of other moments, and should be larger than `error`. If both are nearly equal, the current action
  does not reach your model, or the model has not learned to use it yet. If it is smaller, the actions probably arrive in a wrong form, e.g. swapped.

A warning is printed if `error` is not below `error_no_change`, if the first two are exactly equal, or if `error_other_actions` is smaller. Compare them yourself if they are close.
In `examples/latent_model.py`, `error_other_actions` is 40 to 75% larger than `error` on `expert`, and 1 to 15% larger on `noise`, depending on the seed. When we trained the same model with the actions of other
moments, so that it could not learn their effect, the two differed by less than 0.5%. A difference below 1% therefore does not show that your model uses the action.

| Mistake in our examples with three frames | Error, compared with the correct wrapper |
|---|---|
| images in the wrong order | 40 to 60 times |
| images half as bright | about 8 times |
| acceleration and steering swapped | 3 to 6 times |
| each action one step too late | 1.0 to 1.2 times, but `error_other_actions` equals `error` |
| acceleration in the wrong unit (twice as large) | **1.1 times** |
| past actions missing | **1.0 to 1.2 times** |

So it does not reliably find a wrong unit or missing past actions. Compare these with your training code.

`evaluate(model, steps=(1, 5, 10))` also gives the effect after ten steps (5 s). If one and five steps disagree, the model learned the effect of a single action but loses it when it continues from its own
predictions. Report both.

A model that sees a single frame uses `images[-1]` only.

**This test is only for models that were trained on our images.** They are simple drawings from above, which a model trained on
camera images has never seen. For such a model, use part 1.

**If the result is "not interpreted"**, the gap can't be read well enough from your latents. `evaluate` fits a linear (ridge) regression from your latents to the gap on 5,000 real
images, and the ceiling is the share of the true effect that it finds in the latents of the real later images. It says nothing about the actions. A larger latent can help, or all
patch tokens in place of their mean. In any case, report the ceiling with the result.

### Models that generate images

They need no `encode`, no latents and no fitted reader. The gap is measured in the generated image itself:

```python
from driveeffect import evaluate_images

def generate(images, past_actions, actions, draw):
    # the first three as in imagine. draw: use it as the seed of your random noise,
    # and use the SAME noise for all 25 actions
    ...                                        # -> [25, steps, 32, 512], gray values from 0 to 255

for steps, effect in evaluate_images(generate, draws=8).items():
    print(steps, effect)
```

- **The same noise for all actions matters.** The true change after one step is about half a pixel, so differences between random images would hide it.
- The gap is averaged over the draws. A model without random noise can use `draws=1`.
- `batch=20` gives 20 test states at once, which is much faster on a GPU. All inputs then have the states as their first axis (`images` is [20, 3, 32, 512]), and
  the result is [20, 25, steps, 32, 512].
- On the real later images, the measured effect is 1.00 times the true one after one step, 1.01 after five and 0.93 after ten.
- A gap that jumps by more than 8 m in one step belongs to another car and is left out. If the gap is found for less than 90% of the changed
  actions, the effect is not interpreted.

`measure_gap(images)` gives the gap (m) and the position across the road (m) for any image of our simulator. It relies on how our images are drawn, so
it does not work for camera images.

### Example models

`python -m driveeffect examples` tests the four models that come with the data, each trained with one seed:

| Training data | Input | After 0.5 s | After 2.5 s |
|---|---|---|---|
| expert | single frame | −13.98 | −2.22 |
| expert with noise | single frame | −0.23 | −0.03 |
| expert | three frames + actions | −15.38 | −2.82 |
| expert with noise | three frames + actions | **+0.57** | **+0.58** |

With "+ actions", the model also sees the previous actions. The intervals of this tool cover the test drives of a single model.

Two more examples generate images: `python -m driveeffect examples image-noise-three-frames image-expert-one-frame --device cuda`. With all 300 states and 8 images per action,
each took about 20 minutes on an RTX PRO 5000 that it shared with another job. `--states 60` gives a first impression.

### Compare your method with the paper

The paper trains each setting with several seeds. The means and intervals are in the [README](../README.md#results-of-the-paper), for models that predict latents and models that generate images.

For a fair comparison, train your method three times, on `training_images(name, seed=1)`, `seed=2` and `seed=3`, take the interval over the three models, and name the training data.
Our models of seeds 1 to 3 were trained on exactly these transitions. Choose settings on the validation drives, not on the test states.

```python
from driveeffect import compare_with_paper, evaluate, plot, save

results = [evaluate(model) for model in models]                    # three models, trained on seeds 1, 2 and 3
print(compare_with_paper(results, name="my method, noise", images="three frames"))   # marked as a quick look with fewer than 300 states
save(results[0], "seed1.json")                                     # load("seed1.json") reads it again
plot(results[0], "seed1.png")                                      # imagined against true changes, needs the [plot] extra
```

`over_seeds(results)` gives the mean and the interval alone. Draw the figure before you close the program, since a saved result has no single points.

A full test needs about five minutes per example model on 12 CPU cores, or `--device cuda`. `evaluate(model, states=60)` is a quick look
with wider intervals.

### Training images

```bash
pip install "driveeffect[images] @ git+https://github.com/jewelben/DriveEffect"
```

`training_images(name, seed=1)` returns a dictionary for `expert` or `noise`. `split="validation"` gives 100 other drives that none of our models was trained on.
Rows are images, 0.5 s apart, in order within each drive. The first call downloads 1 GB and unpacks it to 1.7 GB in `~/.cache/driveeffect`,
so that single images can be read quickly. To keep them elsewhere, set `XDG_CACHE_HOME` for the unpacked images and `HF_HOME` for the downloads. The same data can be seen on [Hugging Face](https://huggingface.co/datasets/jewelben/DriveEffect) or loaded with `datasets.load_dataset`.

| Key | Shape | Content |
|---|---|---|
| `images` | [n, 32, 512] | gray, from above, 6 pixels/m along the road and 2 pixels/m across. The ego car is at 20% of the width |
| `action` | [n, 2] | acceleration (m/s²) and steering (rad) from this image to the next, NaN for the last image of a drive |
| `transitions` | [100000] or [7700] | rows `i` to train on: predict image `i+1` from image `i` (and `i-1`, `i-2`) and `action[i]` |
| `drive` | [n] | number of the drive |
| `gap`, `speed`, `car_ahead` | [n] | gap to the car ahead (m, NaN without one in view), ego speed (m/s), and which car it is (-1 without one) |

`gap`, `speed` and `car_ahead` are for analysis. **If your model is trained with them, say so**, since the examples are not.

`transitions` leaves out the first two and the last image of each drive, where an earlier image or the next one is missing.

`expert` has little variation in the actions (standard deviation of the acceleration 0.38 m/s² over `transitions`). In `noise`, strong noise is added to the actions while driving
(2.06 m/s² in total). Over all rows it is 0.65 and 2.11 m/s², since the driver often brakes hard in the first second. Nobody would drive like this on a real road.
A few drives of `noise` are not enough: in our simulator, the effect of our models that predict latents (three frames and previous actions) is still reversed after one step when 50% of the drives contain it.
Noise of 0.86 m/s² in every drive is enough, 0.43 m/s² is not. If you mix `expert` and `noise`, report the share.

### Test states

`load_test()` returns the 300 test states from 33 other drives: `images` before the action, 25 `actions`, the true `gap` and the real `later_images` after 1, 5 and 10
steps, and 5,000 images with known gaps to fit the reader. Do not train on them.

## 3. Check a dataset before training

```python
from driveeffect import check_table

print(check_table(gap, speed, drive, car_ahead, seconds=0.5))
```

or `python -m driveeffect dataset drives.csv` with these columns:

- one row every `seconds`, sorted by time within each `drive`. About 0.5 s works well. From faster recordings, keep only one row every 0.5 s
- `gap` in m, and NaN (empty in the file) without a car ahead, not 0
- `speed` of the ego car in m/s, not km/h
- `car_ahead`, which car it is. Without it, a change of the car ahead looks like a jump of the gap, which can distort the result a lot
- `time` in s (only in the file, optional), to check the distance between the rows

Moments below 3 m/s, beyond 60 m or with more than 5 m/s² are left out. Change this with `--slowest`, `--farthest` and `--strongest`, or the arguments of the
same names. For our expert drives with gaps up to 200 m (`--farthest 200`):

```
single frame   -12.71 [-13.25, -12.20]  reversed
three frames     0.01 [-0.07, 0.08]  no clear sign
```

This is a regression, not a world model. It shows what the simplest model would conclude from the data. For recorded driving it was reversed for a single frame in all nine datasets
that we tried. A positive value for three frames does **not** show that a world model with three frames learns the correct effect:
in the paper, this was often not the case. Errors in the recorded positions can also make the value for three frames positive.

## Data

Everything is in the dataset [`jewelben/DriveEffect`](https://huggingface.co/datasets/jewelben/DriveEffect) on Hugging Face. Accept the terms there once (license CC BY-NC 4.0,
non-commercial use only, and please cite the paper), with a free account, and log in with `hf auth login`. The tool then downloads the files that it needs by itself. On Windows, Hugging Face may print a warning about symlinks, which only means that its cache can take more space. To get the files by hand:

```bash
pip install huggingface_hub
hf download jewelben/DriveEffect --repo-type dataset --local-dir data                                          # all, 13 GB
hf download jewelben/DriveEffect --repo-type dataset --local-dir data --include "test.npz" --include "models/*"  # without training images, 0.7 GB
```

The data are in one folder. Give its path as `data=...`, or in the environment variable `DRIVEEFFECT_DATA`.

```
test.npz                      0.3 GB   test states
models/*.safetensors          0.4 GB   example models
{expert,noise}/*.parquet      3.0 GB each   training drives of seeds 1 to 3 (1 GB per seed), validation drives (0.1 GB)
table1/*.safetensors          3.9 GB   the models of Table 1 with expert drives and with noise, for the code of the paper
table1/test-{2..8}.npz        1.9 GB   test states for these models of seeds 2 to 8. New models are always tested on test.npz
test_states/*.parquet         9 MB     the test states as a table to look at
```
