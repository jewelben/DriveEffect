# driving-action-effect

**Does your world model know that braking opens the gap to the car ahead?**

World models trained on expert driving can learn the opposite. An expert brakes when the gap is closing, so in the data braking goes
together with a shrinking gap. A model that cannot see the closing speed then imagines that braking *causes* the gap to shrink.

This tool tests **driving world models**. It measures one number, the **action-effect ratio (AER)**: the effect of an action that the model imagines, divided by the true effect.

| AER | Meaning |
|---|---|
| 1 | correct |
| between 0 and 1 | correct direction, too weak |
| 0 | the model ignores the action |
| below 0 | **reversed**: braking closes the gap |

It accompanies the paper *Reversed Action Effects in Driving World Models*.

## Which part do you need?

| You have | Use | Needs |
|---|---|---|
| a model trained on any driving data | [`action_effect_ratio`](#1-any-model-any-data) | true, imagined and real changes as arrays |
| a method you want to train and compare | [`evaluate`](#2-train-and-test-in-our-simulator), or [`evaluate_images`](#models-that-generate-images) if it generates images | our images, one GPU |
| a dataset, and no model yet | [`check_table`](#3-check-a-dataset-before-training) | gap and speed for each moment |

## Install

```bash
git clone https://github.com/jewelben/driving-action-effect && cd driving-action-effect
pip install .              # NumPy and scikit-learn
pip install ".[examples]"  # also PyTorch, for the example models
```

## 1. Any model, any data

This is the part for large video models, or any model trained on other data. Change the action at some moments, let the model
imagine the result, and read the gap from what it imagines.

```python
from driving_action_effect import action_effect_ratio, true_gap_change

# gap_original, gap_changed: gap (m) read from the two imagined futures of each moment, [n]
# drive: which drive each moment comes from, [n]
# acceleration_change: how much harder the car accelerates in gap_changed (m/s², negative for braking), [n] or one number
result = action_effect_ratio(
    true=true_gap_change(acceleration_change, seconds=0.5),   # held for 0.5 s until the gap is read
    imagined=gap_changed - gap_original,                      # changed minus original: the other way round turns the sign
    drive=drive)
print(result)                                                 # AER, 95% interval, and what it means
```

`seconds` must be the time from the change of the action to the image from which the gap is read. If you change several actions per
moment, give `true` and `imagined` as [moments, actions].

**Also check how well you can read the gap.** With a poor reader, the result can be near zero or far off for *any* model. Give `real`, the same
change read from real images: in a simulator, the images after the changed action. The tool then also prints a *ceiling*: what a perfect
model would get with this reader. If it is below 0.5 for one step, or 0.7 for more (`steps=2` or higher), the effect is not interpreted, as in the paper.
Do not divide by the ceiling. An effect can also be above it, since the model can be too strong.
In recordings nobody drove the changed action. There you can compare the change of the gap read from the real later images with the
measured change:

```python
ceiling = action_effect_ratio(true=measured_change, imagined=read_change, drive=drive).ratio
```

The ratio is a least-squares slope through the origin over all moments and actions. [Donaghy (2026)](https://arxiv.org/abs/2612.11367) uses similar
coefficients for the effect on other agents.

`fit_reader(latents, gap, drive)` fits a linear reader, as used in the paper. Fit it on real images only, on drives that are not in the test.

## 2. Train and test in our simulator

Train your model on our images, then wrap it in two functions:

```python
from driving_action_effect import check_wrapper, evaluate, training_images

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

print(check_wrapper(MyModel(), trained_on="expert"))   # first: does the model receive what it was trained with?
for steps, effect in evaluate(MyModel()).items():
    print(steps, effect)
```

All inputs and outputs are NumPy arrays. **Run `check_wrapper` first.** With a wrong order, unit or timing of the actions, or images scaled in another
way than in training, `evaluate` still gives plausible effects. `check_wrapper` imagines one step on the training drives:

- `error` should be about as large as your prediction loss at the end of training, and below `error_no_change`.
- `error_other_actions` is the same with the actions of other moments. If it equals `error` exactly, the current action never reaches your model.

| Mistake in our examples with three images | Error, compared with the correct wrapper |
|---|---|
| images in the wrong order | 40 to 60 times |
| images half as bright | about 8 times |
| acceleration and steering swapped | 3 to 6 times |
| each action one step too late | 1.0 to 1.2 times, but `error_other_actions` equals `error` |
| acceleration in the wrong unit (twice as large) | **1.1 times** |
| past actions missing | **1.0 to 1.2 times** |

So it does not reliably find a wrong unit or missing past actions. Compare these with your training code.

If one and five steps disagree, the model learned the effect of a single action but loses it when it continues from its own
predictions. Report both.

A model that sees one image uses `images[-1]` only.

**This test is only for models that were trained on our images.** They are simple drawings from above, which a model trained on
camera images has never seen. For such a model, use part 1.

### Models that generate images

They need no `encode`, no latents and no fitted reader. The gap is measured in the generated image itself:

```python
from driving_action_effect import evaluate_images

def generate(images, past_actions, actions, draw):
    # the first three as in imagine. draw: use it as the seed of your random noise,
    # and use the SAME noise for all 25 actions
    ...                                        # -> [25, steps, 32, 512], gray values from 0 to 255

for steps, effect in evaluate_images(generate, draws=8).items():
    print(steps, effect)
```

- **The same noise for all actions matters.** The true change after one step is about half a pixel, so differences between random images would hide it.
- The gap is averaged over the draws. A model without random noise can use `draws=1`.
- On the real later images, the measured effect is 0.99 to 1.02 times the true one.
- A gap that jumps by more than 8 m in one step belongs to another car and is left out. If the gap is found for less than 90% of the changed
  actions, the effect is not interpreted.

`measure_gap(images)` gives the gap (m) and the position across the road (m) for any image of our simulator. It relies on how our images are drawn, so
it does not work for camera images.

### Example models

`python -m driving_action_effect examples` tests the four models that come with the data, each trained with one seed:

| Training data | Images the model sees | After 0.5 s | After 2.5 s |
|---|---|---|---|
| expert | one | −13.98 | −2.22 |
| expert with noise on the actions | one | −0.23 | −0.03 |
| expert | three, and the actions between them | −15.38 | −2.82 |
| expert with noise on the actions | three, and the actions between them | **0.57** | **0.58** |

The intervals of this tool cover the test drives of a single model.

### Compare your method with the paper

The paper trains each setting with several seeds. These are the means, with 95% intervals over the seeds:

| Training data | Images the model sees | Seeds | After 0.5 s | After 2.5 s |
|---|---|---|---|---|
| expert | one | 8 | −14.2 ± 3.1 | −2.40 ± 0.37 |
| expert | three | 5 | −10.3 ± 1.5 | −2.24 ± 0.26 |
| expert | three, and the actions between them | 5 | −13.6 ± 2.2 | −2.49 ± 0.33 |
| expert with noise | one | 8 | −0.17 ± 0.05 | −0.03 ± 0.01 |
| expert with noise | three | 5 | 0.37 ± 0.13 | 0.17 ± 0.03 |
| expert with noise | three, and the actions between them | 5 | **0.58 ± 0.13** | **0.62 ± 0.04** |

For a fair comparison, train your method three times, on `training_images(name, seed=1)`, `seed=2` and `seed=3`, take the interval over the three models, and name the training data.
Our models of seeds 1 to 3 were trained on exactly these transitions. Choose settings on the validation drives, not on the test states.

A full test needs about five minutes per example model on 12 CPU cores, or `--device cuda`. `evaluate(model, states=60)` is a quick look
with wider intervals.

### Training images

```bash
pip install "driving-action-effect[images] @ git+https://github.com/jewelben/driving-action-effect"
```

`training_images(name, seed=1)` returns a dictionary for `expert` or `noise`. `split="validation"` gives 100 other drives that none of our models was trained on.
Rows are images, 0.5 s apart, in order within each drive. The first call downloads 1 GB and unpacks it to 1.7 GB in `~/.cache/driving-action-effect`,
so that single images can be read quickly. The same data can be seen on [Hugging Face](https://huggingface.co/datasets/jewelben/driving-action-effect) or loaded with `datasets.load_dataset`.

| Key | Shape | Content |
|---|---|---|
| `images` | [n, 32, 512] | gray, from above, 6 pixels/m along the road and 2 pixels/m across. The ego car is at 20% of the width |
| `action` | [n, 2] | acceleration (m/s²) and steering (rad) from this image to the next, NaN for the last image of a drive |
| `transitions` | [100000] or [7700] | rows `i` to train on: predict image `i+1` from image `i` (and `i-1`, `i-2`) and `action[i]` |
| `drive` | [n] | number of the drive |
| `gap`, `speed`, `car_ahead` | [n] | gap to the car ahead (m, NaN without one in view), ego speed (m/s), and which car it is (-1 without one) |

`gap`, `speed` and `car_ahead` are for analysis. **If your model is trained with them, say so**, since the examples are not.

`expert` has little variation in the actions (standard deviation 0.38 m/s²). In `noise`, strong noise is added to the actions while driving
(2.06 m/s² in total). Nobody would drive like this on a real road.
A few drives of `noise` are not enough: in our simulator, the effect of our models (three frames and previous actions) is still reversed after one step when half of the drives contain it.
Noise of 0.86 m/s² in every drive is enough, 0.43 m/s² is not. If you mix `expert` and `noise`, report the share.

### Test states

`load_test()` returns the 300 test states from 33 other drives: `images` before the action, 25 `actions`, the true `gap` and the real `later_images` after 1, 5 and 10
steps, and 5,000 images with known gaps to fit the reader. Do not train on them.

## 3. Check a dataset before training

```python
from driving_action_effect import check_table

print(check_table(gap, speed, drive, car_ahead, seconds=0.5))
```

or `python -m driving_action_effect dataset drives.csv` with these columns:

- one row every `seconds`, in order within each `drive`. About 0.5 s works well
- `gap` in m, and NaN (empty in the file) without a car ahead, not 0
- `speed` of the ego car in m/s, not km/h
- `car_ahead`, which car it is. Without it, a change of the car ahead looks like a jump of the gap, which can distort the result a lot
- `time` in s (only in the file, optional), to check the distance between the rows

Moments below 3 m/s, beyond 60 m or with more than 5 m/s² are left out, which you can change. For our expert drives with gaps up to 200 m:

```
one image      -12.71 [-13.25, -12.20]  reversed
three images     0.01 [-0.07, 0.08]  no clear sign
```

This is a regression, not a world model. It shows what the simplest model would conclude from the data. For recorded driving it was reversed for one image in all nine datasets
that we tried. A positive value for three images does **not** show that a world model with three images learns the correct effect:
in the paper, this was often not the case. Errors in the recorded positions can also make the value for three images positive.

## Data

Everything is in the dataset [`jewelben/driving-action-effect`](https://huggingface.co/datasets/jewelben/driving-action-effect) on Hugging Face. Accept the terms there once (license CC BY-NC 4.0,
non-commercial use only, and please cite the paper), with a free account, and log in with `hf auth login`. The tool then downloads the files that it needs by itself. To get them by hand:

```bash
pip install huggingface_hub
hf download jewelben/driving-action-effect --repo-type dataset --local-dir data                                          # all, 7 GB
hf download jewelben/driving-action-effect --repo-type dataset --local-dir data --include "test.npz" --include "models/*"  # without training images, 0.7 GB
```

The data are in one folder. Give its path as `data=...`, or in the environment variable `ACTION_EFFECT_DATA`.

```
test.npz                      0.3 GB   test states
models/*.safetensors          0.3 GB   example models
{expert,noise}/*.parquet      3.0 GB each   training drives of seeds 1 to 3 (1 GB per seed), validation drives (0.1 GB)
test_states/*.parquet         9 MB     the test states as a table to look at
```

## What this tool does not tell you

- It measures the effect of the ego car's actions on the gap to the car ahead, over 0.5 to 5 s. A good value says nothing about other effects.
- A correct effect does not make a model safe to plan with. In the paper, the planner with the noise model that sees three images still crashed in 47% of the starts.
- `true_gap_change` assumes that the car ahead does not react to the car behind it.

## Citation

```bibtex
@misc{benny2027reversed,
  author = {Benny, Jewel and Mishra, Romala},
  title  = {Reversed Action Effects in Driving World Models},
  year   = {2027}
}
```

## License

Code: MIT. Images, test states and model weights: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), for non-commercial use only. The example models use the architecture of [LeWorldModel](https://github.com/lucas-maes/le-wm) (MIT, see `LICENSE-le-wm`). The simulator is based on
[HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv) (MIT).
