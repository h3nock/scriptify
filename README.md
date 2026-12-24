<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/logo-dark.svg">
  <img src="docs/media/logo-light.svg" alt="" height="64">
</picture>

# Scriptify

Handwriting synthesis in PyTorch, with an inference API and a web app.

**[Live demo](https://scriptify.h3nok.dev/)**

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/writing-dark.svg">
  <img src="docs/media/writing-light.svg" alt="Animated model output: “Thank you for everything”" width="760">
</picture>

<br>

</div>

Scriptify generates handwriting from text as a sequence of pen strokes. The model is an LSTM with attention, trained on the [IAM On-Line Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database) and based on Alex Graves' paper [Generating Sequences With Recurrent Neural Networks](https://arxiv.org/abs/1308.0850).

## Samples

Output varies between runs. The same line, generated twice:

| Run 1 | Run 2 |
| :---: | :---: |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/take-1-dark.svg"><img src="docs/media/take-1-light.svg" alt="“A letter from the sea” in upright, rounded handwriting" width="380"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/take-2-dark.svg"><img src="docs/media/take-2-light.svg" alt="“A letter from the sea” in lighter, slanted handwriting" width="380"></picture> |

The sampling bias controls how neat the writing is:

| Loose (0.8) | Natural (1.1) | Neat (5) |
| :---: | :---: | :---: |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/loose-dark.svg"><img src="docs/media/loose-light.svg" alt="“hello” in loose handwriting" width="244"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/natural-dark.svg"><img src="docs/media/natural-light.svg" alt="“hello” in natural handwriting" width="244"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/neat-dark.svg"><img src="docs/media/neat-light.svg" alt="“hello” in neat handwriting" width="244"></picture> |

These samples were picked from several runs. Some outputs have malformed or missing letters.

## Web app

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/app-dark.png">
  <img src="docs/media/app-light.png" alt="The Scriptify web app, with “Meet me by the old bridge” written in blue ink above the text box">
</picture>
</p>

- Ink color, pen width and neatness settings
- Replay at 0.5×, 1× or 2× speed
- PNG and SVG export, with a paper or transparent background

The hosted demo runs on a small shared server, so it can be slow, and lines are limited to 30 characters.

## Model

- 3-layer LSTM with soft attention over the characters
- Each step outputs a mixture of 20 Gaussians for the next pen offset (dx, dy) and a pen-up probability
- Strokes are sampled one step at a time, and each sample is the input to the next step

The model only outputs pen positions. The web app draws them with a line width based on pen speed and direction.

## Run the web app

Requires Node 18+. The app uses the hosted API by default.

```bash
git clone https://github.com/h3nock/scriptify.git
cd scriptify/frontend
npm install
npm run dev
```

The dev server runs at http://localhost:5173.

## Train and serve a model

Requires Conda, and an NVIDIA GPU for training. Trained weights are not included in this repository.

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

The script is written for a cluster with environment modules. Adjust its `module load`, `source activate` and `CUDA_VISIBLE_DEVICES` lines to match yours.

</details>

### 3. Generate a sample

```bash
python -m src.predict --text "hello" --bias 1.1
```

The plot is saved in the training run's `plots/samples` folder.

### 4. Package the model

This packages the latest checkpoint into `ml/packaged_models`, which the API loads from:

```bash
python -m src.package_model --pkg_name handwriting_model
```

For a specific checkpoint, pass `--checkpoint <path>` and `--config <path>`.

### 5. Start the API

From the root of the repository, in a new Python 3.9+ environment:

```bash
cd api
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
cd src
python main.py
```

The API runs at http://localhost:8000, with docs at `/docs`. Example request:

```bash
curl http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"text": "hello", "bias": 1.1}'
```

`strokes` in the response is a list of `[x, y, pen_up]` points.

### 6. Connect the web app

Create `frontend/.env` with this line, then restart `npm run dev`:

```bash
VITE_API_BASE_URL=http://localhost:8000
```

## Configuration

Edit [`ml/config/config.yaml`](ml/config/config.yaml), or set `SCRIPTIFY_CONFIG_PATH` to use another file.

| Setting | Description |
| --- | --- |
| `paths.raw_data_root` | IAM dataset root |
| `paths.processed_data_dir` | Output of the data processing step |
| `paths.outputs_dir` | Training runs and checkpoints |
| `dataset.alphabet_string` | Supported characters |
| `dataset.max_text_len` | Maximum line length, in characters |
| `model_params` | Network size |
| `training_params` | Batch sizes, learning rates and number of steps |

## Project structure

```
scriptify/
├── ml/          Training pipeline (PyTorch)
├── api/         Inference service (FastAPI)
└── frontend/    Web app (React, TypeScript)
```
