# Model weights

Model files are deliberately excluded from Git. Download the official
Apache-2.0 SonoNet-16 `.npz` checkpoint with:

```bash
./.venv/bin/python scripts/download_sononet_assets.py --weights
```

The UI never downloads model assets. Once this file is present, inference is
fully local and requires no network connection.

To add the optional FetalCLIP model and official prompts, run
`./.venv/bin/python scripts/download_fetalclip_assets.py`. Its checkpoint and
prompts are CC BY-NC 4.0 and require separate rights for commercial use.

Download Qwen3-VL-2B with `./.venv/bin/python scripts/download_qwen_assets.py`.
The official model is Apache-2.0 and occupies approximately 4.3 GB.

MedGemma 2 uses the separately gated, quantized official bundle. See
`README.md` for license acceptance, login, and download instructions. Google
recommends 12 GB total memory on shared-memory devices; this computer has 8 GB.
