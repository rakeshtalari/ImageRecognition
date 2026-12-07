# Project context

## Current objective

This repository is a local, standalone POC for **fetal ultrasound anatomy and
standard-plane classification**. It accepts PNG/JPEG images and reports the
top three scores, timing, selected device, and deterministic measurement
recommendations. It is not a clinical product and it does not measure anatomy.

## Deliberate architectural boundary

```text
Streamlit UI
    -> Image loader (PNG/JPEG validation)
    -> Inference service (normalizes response + safety handling)
    -> BaseClassifier interface
       -> SonoNet-16 adapter (its own preprocessing, weights, output mapping)
    -> Measurement recommendation service (JSON mapping; no LLM)
```

Each model adapter owns preprocessing, label semantics, and device choice.
SonoNet-32 or another adapter can be registered through the same interface.

## Current model boundary

SonoNet-16 reports one of 14 joint standard-view labels. FetalCLIP ranks nine
anatomy prompt groups and, for brain images, three separate subplane groups.
Qwen3-VL-2B generates one experimental label from the prompt's vocabulary;
it has no calibrated score, top-three ranking, or measurement recommendations.
The latter has no validated unknown detector and its weights/prompts are
CC BY-NC 4.0. Both models have an unvalidated POC threshold. SonoNet's result is mapped
to anatomy and plane only when the top score clears the POC review threshold
and is not `Background`. It has no separate anatomy head and no transthalamic
class. The score is a softmax distribution over these 14 output classes; it is
not a validated probability of correctness.

## Future phases

1. Add a second independently reproducible local classifier and benchmark it on
   labelled, patient-level held-out images.
2. Add segmentation adapters and visual overlays, evaluated separately.
3. Add landmark/geometry models; only then consider measurement drawings.
4. Require valid DICOM spatial calibration (or verified equivalent metadata)
   before calculating any physical measurement.
5. Expose the normalized `InferenceResult.to_dict()` contract through FastAPI
   for the Angular application, with clinician review controls.
