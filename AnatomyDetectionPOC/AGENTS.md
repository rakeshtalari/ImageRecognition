# Development notes

- Keep inference local. Do not add cloud inference or upload images to third parties.
- Treat all output as a research demonstration, never as a diagnosis or a measurement.
- A classifier adapter must implement `BaseClassifier`; keep model-specific transforms inside it.
- Do not commit downloaded weights, datasets, or ultrasound images.
- Verify an upstream model and dataset's licence and clinical claims before adding it to the registry.
- Run `pytest` before handoff. For a real model change, run the UI against an approved local sample too.
