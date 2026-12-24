<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/logo-dark.svg">
  <img src="docs/media/logo-light.svg" alt="" height="64">
</picture>

# Scriptify

Type a line of text and a neural network writes it by hand, stroke by stroke.

**[Try it in your browser](https://scriptify.h3nok.dev/)**

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/writing-dark.svg">
  <img src="docs/media/writing-light.svg" alt="The words “Thank you for everything” being written by hand, one pen stroke at a time" width="760">
</picture>

<br>

</div>

The writing above is output from the model. Scriptify doesn't use a handwriting font: it predicts where the pen moves next, one small movement at a time, so the same words come out a little different every time.

This repository has the whole project: the PyTorch code that trains the model, the API that serves it, and the web app.

## Samples

Ask for the same line twice and you get two different takes:

| First take | Second take |
| :---: | :---: |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/take-1-dark.svg"><img src="docs/media/take-1-light.svg" alt="“A letter from the sea” in upright, rounded handwriting" width="380"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/take-2-dark.svg"><img src="docs/media/take-2-light.svg" alt="“A letter from the sea” in lighter, slanted handwriting" width="380"></picture> |

One setting, called *bias*, controls how carefully the model writes:

| Loose (0.8) | Natural (1.1) | Neat (5) |
| :---: | :---: | :---: |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/loose-dark.svg"><img src="docs/media/loose-light.svg" alt="“hello” in loose handwriting" width="244"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/natural-dark.svg"><img src="docs/media/natural-light.svg" alt="“hello” in natural handwriting" width="244"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/neat-dark.svg"><img src="docs/media/neat-light.svg" alt="“hello” in neat handwriting" width="244"></picture> |

These are good takes picked from a few tries. Some takes have a misshapen or missing letter.

## The web app

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/app-dark.png">
  <img src="docs/media/app-light.png" alt="The Scriptify web app, with “Meet me by the old bridge” written in blue ink above the text box">
</picture>
</p>

- Pick an ink, a pen width and how neat the writing is.
- Watch the line being written, and replay it at half, normal or double speed.
- Download the result as a PNG or SVG, on paper or with a transparent background.

The [live demo](https://scriptify.h3nok.dev/) runs on a small shared server, so it can be slow, and lines are limited to 30 characters.

## How it works

1. **Read the text.** An attention layer keeps track of which letter is being written.
2. **Move the pen.** A 3-layer LSTM predicts the next pen movement as a mixture of 20 Gaussians, plus the chance that the pen lifts. One movement is sampled, fed back in, and the process repeats until the line is done.
3. **Lay down the ink.** The web app turns those movements into fountain pen strokes that thicken when the pen slows down and thin out when it speeds up.

The model follows Alex Graves' paper [Generating Sequences With Recurrent Neural Networks](https://arxiv.org/abs/1308.0850) and is trained on the [IAM On-Line Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database).

## Run the web app

You need Node 18 or newer. The app uses the hosted model by default, so there is nothing to train.

```bash
git clone https://github.com/h3nock/scriptify.git
cd scriptify/frontend
npm install
npm run dev
```

Then open http://localhost:5173.

## Train and serve your own model

You need Conda and, for training, an NVIDIA GPU. The trained model isn't included in this repository.

### 1. Prepare the data

Request the [IAM On-Line Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database) and unpack it into `ml/data/raw`:

```
ml/data/raw/
├── ascii/
├── lineStrokes/
└── original/
```

Then create the environment and process the data:

```bash
cd ml
conda env create -f environment.yml
conda activate scriptify_ml_env
python -m src.data.dataset
```

### 2. Train

```bash
bash scripts/run.sh
```

Training logs to [Weights & Biases](https://wandb.ai). Run `wandb login` first, or set `wandb.enabled` to `false` in `ml/config/config.yaml`.

<details>
<summary>Train on several GPUs or machines</summary>

<br>

Copy `ml/.env.example` to `ml/.env` and set the address of the main machine, the number of machines, and the number of GPUs in each. Then run this on every machine, with its own rank (0, 1, and so on):

```bash
bash scripts/run_ddp.sh 0
```

The script was written for a cluster that uses environment modules. Change its `module load`, `source activate` and `CUDA_VISIBLE_DEVICES` lines to match yours.

</details>

### 3. Try it from the command line

```bash
python -m src.predict --text "hello" --bias 1.1
```

The picture is saved in the training run's `plots/samples` folder.

### 4. Package the model

This saves the latest checkpoint to `ml/packaged_models`, where the API looks for it:

```bash
python -m src.package_model --pkg_name handwriting_model
```

To package a different one, add `--checkpoint <path>` and `--config <path>`.

### 5. Start the API

From the root of the repository, in a new Python 3.9+ environment:

```bash
cd api
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
cd src
python main.py
```

The API runs at http://localhost:8000, with interactive docs at `/docs`. To check it:

```bash
curl http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"text": "hello", "bias": 1.1}'
```

The response lists the pen positions as `[x, y, pen_up]`.

### 6. Connect the web app

Create `frontend/.env` with this line, then restart `npm run dev`:

```bash
VITE_API_BASE_URL=http://localhost:8000
```

## Configuration

Model and training settings are in [`ml/config/config.yaml`](ml/config/config.yaml). To use another file, set `SCRIPTIFY_CONFIG_PATH`.

| Setting | What it controls |
| --- | --- |
| `paths.raw_data_root` | Where the IAM files are |
| `paths.processed_data_dir` | Where processed data is saved |
| `paths.outputs_dir` | Where training runs and checkpoints are saved |
| `dataset.alphabet_string` | The characters the model can write |
| `dataset.max_text_len` | The longest line, in characters |
| `model_params` | The size of the network |
| `training_params` | Batch sizes, learning rates and the number of steps |

## Project structure

```
scriptify/
├── ml/          Training: data, model, checkpoints (PyTorch)
├── api/         Serving: the model behind an HTTP API (FastAPI)
└── frontend/    The web app (React, TypeScript)
```
