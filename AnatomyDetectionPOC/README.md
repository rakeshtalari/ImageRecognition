# Fetal ultrasound anatomy & standard-plane POC

A local Streamlit proof of concept for classifying a fetal ultrasound PNG/JPEG
image with **SonoNet-16**, **FetalCLIP**, **Qwen3-VL-2B-Instruct**, or
**MedGemma 2 E4B**. It presents the original image, anatomy, supported
standard plane, top three model scores, inference time, device, and possible
measurement names. It does **not** diagnose, segment anatomy, draw calipers,
or calculate measurements.

## What is implemented

- Isolated Python environment at `.venv` (created with the existing Apple
  Silicon Python 3.14; no global packages were installed).
- MPS-first PyTorch execution with safe CPU fallback.
- An adapter-based model layer: UI and services depend on `BaseClassifier`, not
  on SonoNet-specific code.
- Official Apache-2.0 SonoNet-16 `.npz` weights, downloaded explicitly and run
  locally. The POC converts the documented Lasagne checkpoint tensors directly
  in memory; it does not use an unverified converted checkpoint.
- FetalCLIP zero-shot anatomy matching against the nine official candidate
  prompt groups, and separate transthalamic/transcerebellar/transventricular
  matching when the anatomy prediction is brain. Its 1.71 GB checkpoint and
  prompts are **CC BY-NC 4.0**, which restricts commercial use.
- Qwen3-VL-2B is a general vision-language model. It generates one answer
  without a validated score or top-three ranking and is not validated for fetal ultrasound.
- MedGemma 2 E4B is an experimental, quantized medical vision-language model.
  Its gated weights need separate access approval; its inference path has not yet
  been verified on the local machine. It generates no validated score or top-three ranking.
- A comparison button runs the selected models on the same image. Class vocabularies
  and preprocessing differ; raw scores cannot be compared between models.
- Explicit output semantics, score caveats, low-score suppression, and an
  `Background / other view` outcome.
- Deterministic configurable measurement recommendations in
  `config/measurement_mapping.json`.
- A benchmark primitive that keeps model-load and warm-up time separate from
  normal inference time.

## Why SonoNet-16 is the first model

The upstream SonoNet project provides pretrained weights for the `16`, `32`,
and `64` width variants under Apache-2.0. All three have the same 14 output
classes. SonoNet-16 is selected for this first Mac laptop POC because its
narrower VGG-like CNN is the lightest option and preserves all available class
coverage, making local installation and MPS/CPU fallback more reliable. This
is a deployment choice, **not** a claim that SonoNet-16 is more accurate than
the wider variants. A labelled benchmark is required before choosing a model
for accuracy.

Its exact classes are: `3VV`, `4CH`, `Abdominal`, `Background`, `Brain (Cb.)`,
`Brain (Tv.)`, `Femur`, `Kidneys`, `Lips`, `LVOT`, `Profile`, `RVOT`,
`Spine (cor.)`, and `Spine (sag.)`. The model does not have independent
anatomy and plane heads; each output is a joint standard-view label. It can
report transcerebellar and transventricular brain views, but **not** a
transthalamic plane.

## Setup

The virtual environment has already been created. Install the project
dependencies, then download the model assets:

```bash
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python scripts/download_sononet_assets.py
./.venv/bin/python scripts/download_fetalclip_assets.py
./.venv/bin/python scripts/download_qwen_assets.py
./.venv/bin/python scripts/verify_sononet_samples.py
./.venv/bin/python -m pytest
./.venv/bin/streamlit run app.py
```

`download_sononet_assets.py` obtains the model and reference images only from
the official SonoNet weights repository. It is intentionally an explicit step:
the UI never sends images or fetches weights. After it completes, inference has
no cloud dependency.

FetalCLIP's download is separate because the official checkpoint is 1.71 GB
and has non-commercial terms. The script checks the checkpoint's published
SHA-256. Both models run locally after the assets are downloaded. FetalCLIP
matches fixed candidate descriptions; it has no validated unknown detector.
The brain subplane comparison always chooses between three prompts, and does
not establish that the input is a suitable standard plane.

Qwen's official Apache-2.0 checkpoint is about 4.3 GB. Inference reads local
files only and uses MPS when available, with CPU fallback. On an 8 GB Mac it
may run slowly or use swap. Models are evicted from the cache as other models
load to reduce memory pressure. Qwen's generated labels and brain plane are
not validated for fetal ultrasound, and do not trigger measurement suggestions.

### Optional MedGemma 2 setup

1. Sign in and accept the [MedGemma LiteRT-LM model conditions](https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm).
2. Run `./.venv/bin/huggingface-cli login` and enter your Hugging Face access token in the terminal; do not paste it into chat.
3. Run `./.venv/bin/python scripts/download_medgemma_assets.py` to download the approximately 4.7 GB quantized bundle.
4. Restart the app and select MedGemma 2 E4B from the dropdown or comparison selector.

Google recommends at least 12 GB total RAM on shared-memory devices for this
model; this Mac has 8 GB. Local execution may be very slow or fail, and has not
been verified until a real sample succeeds. Its output is not clinically
validated and does not trigger measurement recommendations. Weights are governed
by Google's [Health AI Developer Foundations terms](https://developers.google.com/health-ai-developer-foundations/terms).
The model is released after each analysis to conserve memory; its displayed
inference time includes model loading and is not directly comparable with the
other models' warm inference timings.

`verify_sononet_samples.py` is a model-wiring check against 13 official
reference examples, not an accuracy benchmark or clinical validation.

If Metal is available, the app displays `mps`; otherwise it displays `cpu`.
MPS is Apple’s PyTorch backend for the Mac GPU. The computation is the same
model either way; MPS normally makes the tensor operations faster, whereas CPU
is the compatibility fallback.

## Reading the result

`prediction_score` is a softmax score over SonoNet’s 14 trained output classes
or, for FetalCLIP, over the configured text prompts.
Softmax turns the model’s raw numbers into positive values summing to one; it
does not prove the model is correct. Scores below 55%, or SonoNet's `Background` top
class, deliberately suppress anatomy, plane, and measurement recommendations.
The top-three list remains visible so a reviewer can understand ambiguity.

For supported, above-threshold results the app produces a structure such as:

```json
{
  "model": "SonoNet-16",
  "anatomy": "Fetal Abdomen",
  "standard_plane": "Standard abdominal plane",
  "prediction_score": 0.81,
  "inference_time_ms": 42,
  "device": "mps",
  "recommended_measurements": ["AC — abdominal circumference"],
  "warnings": ["Model scores are normalized outputs ..."]
}
```

Those numbers are illustrative only. The UI values come from the actual local
model run. A suggestion such as `AC` says only that the anatomy/plane is a
candidate for review; it does not establish measurement suitability or draw a
measurement.

## Small practical glossary

- **Preprocessing** converts an upload into the form the model saw in training:
  SonoNet converts to grayscale, resizes to 224×288, then normalizes each
  image’s brightness variation. The bundled official 975×735 examples also use
  the source repository's fixed border crop; other image sizes remain
  resize-only because applying a scanner-specific crop to an arbitrary upload
  could remove anatomy. It prevents irrelevant source size and overall
  brightness from dominating the CNN.
- A **tensor** is a multidimensional numeric array. Here the input tensor has
  shape `[image, channel, height, width] = [1, 1, 224, 288]`.
- A **CNN** applies many learned small filters across the image, producing
  visual features and ultimately class scores. SonoNet is a CNN.
- A **vision-language model** (for example FetalCLIP) embeds an image and text
  prompts into a shared space, enabling zero-shot prompt-based classification.
  That flexibility comes with much larger weights and prompt sensitivity.

## Project map

```text
app.py                         Streamlit UI
models/base_classifier.py       Common model contract
models/classifiers/sononet.py   SonoNet architecture, preprocessing, loading, labels
models/model_registry.py        Registered adapters
services/                       Image, inference, measurement, benchmarking services
config/measurement_mapping.json Deterministic recommendations
scripts/                        Explicit asset bootstrap
MODEL_RESEARCH.md               Model + dataset research and licensing notes
```

## Safety and scope

This is research software, not a medical device. Do not use it for diagnosis,
patient management, or an automated clinical measurement. Use only approved,
de-identified data. DICOM pixel spacing and verified calibration are mandatory
before any later phase reports physical lengths or circumferences.

## Sources

- [Official SonoNet weights and model definitions](https://github.com/baumgach/SonoNet-weights)
- [SonoNet paper](https://arxiv.org/abs/1612.05601)
- [FetalCLIP official repository](https://github.com/BioMedIA-MBZUAI/FetalCLIP)
- [FETAL_PLANES_DB Zenodo record](https://doi.org/10.5281/zenodo.3904280)
- [HC18 challenge](https://hc18.grand-challenge.org/Home/)
