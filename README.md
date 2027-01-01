# DriveEffect

[Paper](https://arxiv.org/abs/2612.50937) · [Project page](https://jewelben.vercel.app/reversed-action-effects) · [Tool](https://github.com/jewelben/DriveEffect) · [Code](https://github.com/jewelben/reversed-action-effects) · [Data](https://huggingface.co/datasets/jewelben/DriveEffect)

![Problem: a world model trained on an expert driver imagines that braking harder reduces the gap to the car ahead. Cause: the expert brakes when it closes in fast, which a single frame only partly shows. Fix: strong noise on the actions and visible motion together correct the sign](docs/teaser.png)

**Does your driving world model know that braking opens the gap to the car ahead?**

World models trained on expert driving can learn the opposite. An expert brakes when the gap is closing, so in the data braking goes
together with a shrinking gap. A model that cannot see the closing speed then imagines that braking *causes* the gap to shrink.

The prediction error on expert driving does not reveal this. After one step in our simulator, it was about four times lower for our models with the reversed effect than for those trained with noise.

This tool measures the **action-effect ratio (AER)**: the effect of an action that the model imagines, divided by the true effect.
**1** is correct, **0** means that the model learns no effect on average, and **below 0** the effect is reversed. It accompanies the paper *Reversed Action Effects in Driving World Models*.

| To … | use |
|---|---|
| test your own world model, or check a dataset before training | **the tool, this repository** |
| repeat the results of the paper | [the code of the paper](https://github.com/jewelben/reversed-action-effects) |
| train on our drives, or download our models | [the dataset on Hugging Face](https://huggingface.co/datasets/jewelben/DriveEffect) |

## Try it

```bash
pip install driveeffect
python -m driveeffect demo
```

This takes a few seconds and needs no download and no GPU. It fits a simple regression to two small tables of drives, once for an expert and once for the same expert with noise on the actions. Among other lines, it prints:

```
Drives of an expert, who brakes when the gap to the car ahead closes:
single frame   -11.80 [-13.61, -10.37]  reversed
three frames     0.12 [-0.14, 0.35]  no clear sign

The same expert, with strong noise added to the actions while driving:
single frame    -0.22 [-0.28, -0.16]  reversed
three frames     0.94 [0.92, 0.97]  correct sign
```

"Single frame" sees the current gap, "three frames" also how it changed before. 1 is correct.

The notebook [`examples/quickstart.ipynb`](examples/quickstart.ipynb) goes one step further: it shows the test images and tests two trained world models ([open in Colab](https://colab.research.google.com/github/jewelben/DriveEffect/blob/main/examples/quickstart.ipynb)).

## Evaluate your own world model

| Your model | Copy this file and replace the model in it |
|---|---|
| any model, trained on any driving data | [`examples/any_model.py`](examples/any_model.py), runs in a second without data |
| predicts latents, trained on our drives | [`examples/latent_model.py`](examples/latent_model.py), runs on a CPU. Downloads 1.3 GB for one seed, 3.2 GB for all three |
| generates images, trained on our drives | [`examples/train_image_model.py`](examples/train_image_model.py), needs a GPU |

The examples are not part of the installed package. This downloads one of them (in PowerShell, write `curl.exe`):

```bash
curl -O https://raw.githubusercontent.com/jewelben/DriveEffect/main/examples/any_model.py
```

### Trained on any driving data

Change the action at some moments, let the model imagine the result, and read the gap from what it imagines.

```python
from driveeffect import action_effect_ratio, true_gap_change

print(action_effect_ratio(
    true=true_gap_change(acceleration_change, seconds=0.5),  # m/s², negative for braking, held for 0.5 s
    imagined=gap_changed - gap_original,                     # m, one value per moment
    drive=drive))                                            # which drive each moment comes from
```

This prints the ratio, its 95% interval, and what it means. [Also check how well you can read the gap](docs/guide.md#1-any-model-any-data): with a poor reader, the value can be far off for any model (argument `real=`).

### Trained on our drives

Train on [our simulated drives](https://huggingface.co/datasets/jewelben/DriveEffect), then test on 300 moments where the true outcome of 25 actions is known.

```python
from driveeffect import evaluate, evaluate_images, training_images

data = training_images("noise", seed=1)      # images, actions, and which transitions to train on
result = evaluate(model)                     # a model with latents: encode(images), imagine(images, past_actions, actions)
result = evaluate_images(generate)           # or a model that generates images
for steps, effect in result.items():
    print(steps, effect)                     # after 1 step (0.5 s) and 5 steps (2.5 s)
```

The training images need the extra `[images]`, see [Install](#install). [The guide](docs/guide.md#2-train-and-test-in-our-simulator) describes the inputs, `check_wrapper` against common mistakes, and our example
models: `python -m driveeffect examples`.

### A dataset, before you train on it

```bash
python -m driveeffect dataset drives.csv      # columns: drive, gap, speed, car_ahead
```

[What the columns mean](docs/guide.md#3-check-a-dataset-before-training).

## Results of the paper

World models trained and tested in our simulator, 0.5 s (one step) and 2.5 s (five steps) after the action is changed. Mean and 95% interval over five models with different seeds,
and over eight for those that predict latents from a single frame:

| Training data | Input | Predicts latents: 0.5 s | 2.5 s | Generates images: 0.5 s | 2.5 s |
|---|---|---|---|---|---|
| expert | single frame | −14.2 ± 3.1 | −2.40 ± 0.37 | −17.5 ± 1.2 | −2.99 ± 0.21 |
| expert | three frames | −10.3 ± 1.5 | −2.24 ± 0.26 | +0.83 ± 0.11 | +0.68 ± 0.08 |
| expert | three frames + actions | −13.6 ± 2.2 | −2.49 ± 0.33 | +0.87 ± 0.16 | +0.83 ± 0.12 |
| expert with noise | single frame | −0.17 ± 0.05 | −0.03 ± 0.01 | −0.08 ± 0.03 | −0.02 ± 0.01 |
| expert with noise | three frames | +0.37 ± 0.13 | +0.17 ± 0.03 | +0.99 ± 0.02 | +0.78 ± 0.02 |
| expert with noise | three frames + actions | **+0.58 ± 0.13** | **+0.62 ± 0.04** | **+1.05 ± 0.01** | **+1.01 ± 0.00** |

A negative value is the wrong sign. With "+ actions", the model also sees the previous actions. Noise and visible motion together correct it for both types of model. The model that generates images also learns the correct sign from motion alone, but only because of
other cars, to which the expert hardly reacts. With images of only the car ahead, its effect is reversed as well (−8.6 after 0.5 s).

The models behind these rows are in the [dataset](https://huggingface.co/datasets/jewelben/DriveEffect#models-of-table-1), and the [code of the paper](https://github.com/jewelben/reversed-action-effects) tests them.

## Report a result

So that results can be compared:

1. Train three models on `expert`, on `noise`, or three on each, with `seed=1`, `2` and `3`. Choose settings on the validation drives (`split="validation"`), not on the test states.
2. Test each model on the 300 test states, which are the same for everyone.
3. Report the effect after 0.5 s and 2.5 s, as the mean and the 95% interval over the three models. The interval that `evaluate` prints only covers the test drives of one model.
4. Say which drives the model was trained on, what it sees, and which version of this tool you used. DriveEffect 0.3.1 uses version v1.1 of the data, and `save` writes both into the file.

```python
from driveeffect import compare_with_paper, save

save(result, "mine-1.json", seed=1)          # for each of the three models
print(compare_with_paper(["mine-1.json", "mine-2.json", "mine-3.json"], name="my method", images="three frames"))
```

This prints the results of the paper with your method in the last row. An effect is not interpreted if the gap can't be read accurately enough from the model, and the table says so.

## Install

Python 3.10 or newer, on Linux, Windows or macOS.

```bash
pip install driveeffect                          # NumPy, SciPy and scikit-learn
pip install "driveeffect[images,examples,plot]"  # training images, PyTorch, figures
```

The data need a free Hugging Face account. Accept the terms once on the [dataset page](https://huggingface.co/datasets/jewelben/DriveEffect), then log in with `hf auth login`.
The tool downloads the files that it needs by itself.

## What this tool does not tell you

- It measures the effect of the ego car's actions on the gap to the car ahead, over 0.5 to 5 s. A good value says nothing about other effects.
- Models with a more accurate effect also keep the gap to the car ahead better in planning, on recorded highD drives and in our simulator ([all values](https://github.com/jewelben/reversed-action-effects/blob/main/results/README.md#planning)). However, a correct effect does not make a model safe to plan with: for a goal of 35 m, the planner still crashed in 47% of the starts with the model that predicts latents, was trained with noise and sees three frames and the previous actions, since it is inaccurate for short gaps.
- `true_gap_change` assumes that the car ahead does not react to the car behind it.

## Citation

```bibtex
@misc{benny2026driveeffect,
  author = {Benny, Jewel},
  title  = {Reversed Action Effects in Driving World Models},
  year   = {2026},
  eprint = {2612.50937},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url    = {https://arxiv.org/abs/2612.50937}
}
```

## License

Code: MIT. Images, test states and model weights: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), for non-commercial use only. The example models use the architecture of [LeWorldModel](https://github.com/lucas-maes/le-wm) (MIT, see `LICENSE-le-wm`). The simulator is based on
[HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv) (MIT).
