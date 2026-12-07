# Model and dataset research — December 2026

This document separates published claims from what this repository has actually
measured. No model is clinically validated by this POC.

## Decision: local adapters

FetalCLIP has also been added as a second, optional local adapter for comparison.
It uses the official nine anatomy prompt groups and three separate brain plane
prompt groups. Its non-commercial licence and 1.71 GB checkpoint remain material
constraints. Local sample results are smoke tests, not clinical validation.

Qwen3-VL-2B-Instruct is included as a third, general-purpose vision-language
comparison. It uses a prompt specifying seven fetal anatomy categories plus
unknown, and three possible brain subplanes. These are application prompt
choices, not verified training classes. Its output is generated text rather
than a calibrated class score. The official 4.3 GB checkpoint is Apache-2.0:
https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct. Its performance on fetal
ultrasound has not been established by this POC.

Local smoke test on this Mac: the SonoNet abdomen reference image was classified
by Qwen as fetal head / transcerebellar, so it was wrong on that example.
The first load and inference took about 118 seconds on MPS. This is a pipeline
check, not an accuracy or timing benchmark.

**Selected: SonoNet-16.** The official SonoNet repository releases its
architecture definitions and `.npz` weights for SonoNet-16/-32/-64 under
Apache-2.0. Its 14 standard-view outputs overlap well with the requested
second-trimester POC scope, including abdomen, femur, heart views, kidneys,
face/lips/profile, spine, transcerebellar brain, and transventricular brain.

Why `16` rather than automatically choosing `32`:

- It is the narrowest official variant, thus the most sensible initial target
  for an M2 laptop and CPU fallback.
- Its class vocabulary is the same as the wider variants.
- The POC must establish a reproducible model-loading and local-inference path
  before making performance claims.
- There is no local labelled benchmark in this repository yet. It would be
  misleading to declare a width variant more accurate for this application
  before evaluating it on a defined, patient-aware test set.

The project contains a fresh PyTorch implementation of the official graph and
loads the official checkpoint directly. The upstream example uses a fixed crop
for its 975×735 acquired frames; the adapter reproduces it only for that exact
geometry and does **not** apply a vendor-specific crop to arbitrary uploads.
It therefore needs explicit local evaluation before any comparison with
published results.

## Candidate assessment

| Candidate | Architecture / original purpose | Weights and local execution | Classes / planes relevant to this POC | Evidence, licence, enterprise note | Decision |
|---|---|---|---|---|---|
| **SonoNet 16/32/64** (2016/17) | VGG-style fully convolutional CNN for real-time fetal standard-plane detection and weakly supervised localization | Official `.npz` checkpoints and definitions available. Original code uses Theano/Lasagne, so this POC implements the published graph in PyTorch; MPS should be used when the installed PyTorch reports it, otherwise CPU. | 14 joint labels: 3VV, 4CH, Abdominal, Background, Brain (Cb.), Brain (Tv.), Femur, Kidneys, Lips, LVOT, Profile, RVOT, coronal/sagittal spine. No independent anatomy head and no transthalamic label. | Official repo: Apache-2.0. The paper/repo are authoritative for the model; do not assume its historical benchmark applies to arbitrary uploaded images. Appropriate licensing is comparatively clear, but product/regulatory validation remains separate. | **Implemented: SonoNet-16** |
| **FetalCLIP** (2025; journal publication 2026) | CLIP-style fetal-ultrasound vision-language foundation model: ViT-L/14 image encoder (24 layers) + 12-layer text transformer, 768-d shared space | Official code and a 1.71 GB checkpoint are available. This integration has been run locally on CPU; MPS has not been validated here. | Official repo supplies zero-shot scripts/prompts for five-plane and brain-subplane tasks and prompts for abdomen, brain, femur, heart, kidney, lips/nose, profile, spine, cervix. It offers flexible zero-shot classes, not a calibrated fixed clinical classifier. | Code/checkpoint are CC-BY-NC-4.0; no commercial use without a separate licence. Official reported zero-shot F1 is 97.27 for its fetal-plane task and 70.15 for its brain-subplane task — paper protocol only, **not locally reproduced here**. | Implemented as an optional, non-commercial research comparison adapter. |
| **FPUS23 models** (2023) | ResNet-34 task-specific models trained on a 23-week fetal phantom dataset | Paper says dataset and pretrained models are public through GitHub. Must verify exact checkpoint metadata/terms before integrating. | Plane, orientation, anatomy-feature, and bounding-box tasks; six plane classes. A phantom is useful for controlled engineering checks but is not a substitute for clinical image validation. | Dataset is reported as CC-BY-4.0 in later documentation, but integration should check the original repo and weight licence. 15,728 phantom images. | Candidate for benchmark tooling only, after licence/weight audit. |
| **FADA** (2026) | Selectively distilled fetal ultrasound vision-language model; substantially larger than a small CNN | Project advertises Apache-2.0 weights including a mobile GGUF form. It is a newer VLM with a different inference stack and has not been locally checked here. | Broad interpretation/annotation tasks; FPUS23 six-plane classification among its reported data sources. | Weight terms look promising, but task prompts and output validation must be independently evaluated. | Future research candidate, not a fast first adapter. |
| **MedSigLIP / MedGemma / Qwen-VL** | General medical or general-purpose vision-language models, not fetal-plane classifiers | Local execution on Apple Silicon would require model-specific quantized/runtime choices; no fetal-plane checkpoint was identified in this review. | No verified, fixed fetal ultrasound plane label set or pretrained calibration found. | Each has its own current model terms; broad VLM capability is not evidence of reliable fetal standard-plane recognition. | Do not substitute for an ultrasound-specific classifier without task validation. |

### Published results vs local results

| Item | Published evidence | Locally measured in this repository |
|---|---|---|
| SonoNet | The original work reports real-time detection/localization experiments; official weights are available. | 13/13 official examples matched their labels on CPU. This is a wiring check, not generalization accuracy. |
| FetalCLIP | Official repository reports zero-shot F1 97.27 (five fetal planes) and 70.15 (brain subplanes) for its evaluation setup. | CPU smoke test: the official SonoNet abdomen image was classified as abdomen, but its transventricular brain example was classified as heart. These two examples do not measure accuracy. |
| FPUS23 | Paper describes ResNet34 evaluations on a 15,728-image fetal phantom dataset. | Not integrated or measured. |

Never compare a SonoNet softmax score and a FetalCLIP prompt-similarity score as
though they mean the same thing. Use the same labelled images, a documented
split, class-wise metrics, and confidence intervals.

## Dataset options

| Dataset | Data / annotations | Availability and licence | Best future use | Important caution |
|---|---|---|---|---|
| **FETAL_PLANES_DB** | 12,400 2D maternal-fetal images from 1,792 patients. Six top-level categories: abdomen, brain (with trans-thalamic/trans-cerebellar/trans-ventricular subplanes), femur, thorax, maternal cervix, and other. Metadata includes patient, scanner/operator; image/label CSV split is available. | Public Zenodo record: DOI 10.5281/zenodo.3904280. Licence reporting is inconsistent: a FetalVision reproducibility card says the original Zenodo record has no machine-readable licence, while another later project lists CC-BY-4.0. | Primary plane-classification benchmark. | Verify the original current terms before downloading, redistributing, training, or commercial use. Use patient-level splits; do not trust a random image split. |
| **HC18** | 1,334 standard-plane fetal-head images: 999 training and 335 test. Training data includes expert head-circumference ellipse outlines, pixel spacing, and HC in mm. | Official Grand Challenge / Zenodo. The current Zenodo record is CC-BY-4.0. | Future head segmentation, ellipse fitting, and calibration-aware HC evaluation. | Not an anatomy/plane benchmark. Test outlines and HC ground truth are held by organizers. |
| **FPUS23** | 15,728 fetal phantom ultrasound images; labels cover plane, orientation, anatomy features, and boxes at 23 weeks. | Official paper links to public GitHub. Confirm the original repository’s current terms and model-weight licence. | Pipeline and task-interface checks; potential controlled benchmark. | A static phantom’s image distribution does not establish performance on real clinical examinations. |
| **Fetal abdominal structures dataset** | 700 images reported with abdominal-structure segmentation annotations. | Public source cited by FADA; verify original Mendeley terms before use. | Future abdomen segmentation / AC landmark research. | Not downloaded for this POC. |

No whole dataset is downloaded by this project. The only optional demo samples are
the small files that the official SonoNet repository itself distributes. Do not
use company data or identifiable patient data on this laptop.

## Sources

- [SonoNet official weights, code and Apache-2.0 licence](https://github.com/baumgach/SonoNet-weights)
- [SonoNet paper — Baumgartner et al.](https://arxiv.org/abs/1612.05601)
- [FetalCLIP official repository and benchmarks](https://github.com/BioMedIA-MBZUAI/FetalCLIP)
- [FetalCLIP checkpoint card (1.71 GB, CC-BY-NC-4.0)](https://huggingface.co/numansaeed/fetalclip-model)
- [FetalCLIP paper](https://doi.org/10.1038/s41746-026-02907-9)
- [FPUS23 paper and public-resource statement](https://arxiv.org/abs/2303.07852)
- [FETAL_PLANES_DB Zenodo record](https://doi.org/10.5281/zenodo.3904280)
- [FetalVision data-card licence caveat](https://huggingface.co/datasets/Tiendat88/FetalVision-Fetal-Planes)
- [HC18 official challenge details](https://hc18.grand-challenge.org/Home/)
- [HC18 current Zenodo record](https://zenodo.org/records/1327317)
- [FADA repository and data-licence summary](https://github.com/mahmoodphd/FADA)
