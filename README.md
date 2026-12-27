<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg">
    <img src="assets/banner-dark.svg" width="100%" alt="Yassien Wasfy, AI geek. SSS: I make models smaller, speedy and smarter.">
  </picture>
</p>

```python
from yassien import AIGeek

me = AIGeek(city="Cairo", mission="SSS")
me.ask("What is SSS?")
# Smaller: quantize, prune and distill models until they fit cheap hardware.
# Speedy:  write kernels and fix the serving stack (vLLM, ONNX, OpenVINO).
# Smarter: fine-tune and evaluate them on real tasks, Arabic first.
```

I work where models meet systems: architectures, kernels, serving and production backends. Code merged into [Google's KerasHub](https://github.com/keras-team/keras-hub), [ONNX](https://github.com/onnx/onnx), [vLLM](https://github.com/vllm-project/vllm), [Keras OpenVINO](https://github.com/keras-team/keras-openvino) and [Pipecat](https://github.com/pipecat-ai/docs).

- 📖 Reading *Designing Data-Intensive Applications*, *Fluent Python*, *Fundamentals of Software Engineering*
- 💬 Open to junior AI and Python backend roles in Cairo, and to freelance work

<a href="https://www.linkedin.com/in/yassien-wasfy-315ab5349"><img src="https://img.shields.io/badge/LinkedIn-161b22?style=for-the-badge&logo=linkedin&logoColor=58a6ff" alt="LinkedIn" /></a>
<a href="https://kaggle.com/yassienwasfy"><img src="https://img.shields.io/badge/Kaggle-161b22?style=for-the-badge&logo=kaggle&logoColor=58a6ff" alt="Kaggle" /></a>
<a href="https://huggingface.co/masterofaudio2077"><img src="https://img.shields.io/badge/Hugging%20Face-161b22?style=for-the-badge&logo=huggingface&logoColor=FFD21E" alt="Hugging Face" /></a>
<a href="mailto:yassienashraf2025@gmail.com"><img src="https://img.shields.io/badge/Email-161b22?style=for-the-badge&logo=gmail&logoColor=bc8cff" alt="Email" /></a>

## 🧩 Open source

Pull requests to the libraries I use, merged unless marked in review. Each tile opens its pull request.

<p align="center">
  <a href="https://github.com/keras-team/keras-hub/pull/2699"><img src="assets/tiles/blip2.svg" width="32%" alt="BLIP-2, vision and text, KerasHub, merged July 2026"></a>
  <a href="https://github.com/keras-team/keras-hub/pull/2932"><img src="assets/tiles/t5-kv-cache.svg" width="32%" alt="T5 KV cache and Seq2SeqLM, KerasHub, merged August 2026"></a>
  <a href="https://github.com/vllm-project/vllm/pull/66289"><img src="assets/tiles/vllm-triton.svg" width="32%" alt="vLLM T4 fix with a Triton kernel, merged November 2026"></a>
  <a href="https://github.com/onnx/onnx/pull/8266"><img src="assets/tiles/onnx-geglu.svg" width="32%" alt="ONNX GeGLU operator at opset 29, merged November 2026"></a>
  <a href="https://github.com/keras-team/keras-openvino/pull/66"><img src="assets/tiles/openvino-topk.svg" width="32%" alt="OpenVINO top_k fix for bfloat16, merged November 2026"></a>
  <a href="https://github.com/keras-team/keras-hub/pull/3186"><img src="assets/tiles/qwen3-vl.svg" width="32%" alt="Qwen3-VL for KerasHub, merged November 2026"></a>
  <a href="https://github.com/vllm-project/vllm/pull/71707"><img src="assets/tiles/vllm-sirocco.svg" width="32%" alt="Sirocco-ASR-v1 support in vLLM, merged December 2026"></a>
  <a href="https://github.com/keras-team/keras-hub/pull/3184"><img src="assets/tiles/keras-hub-tests.svg" width="32%" alt="Shared generate and early stopping test helpers, KerasHub, merged December 2026"></a>
  <a href="https://github.com/microsoft/onnxruntime/pull/34507"><img src="assets/tiles/ort-groupnorm.svg" width="32%" alt="Native CPU and CUDA GroupNorm kernels, ONNX Runtime, in review"></a>
</p>

- **New models in KerasHub:** BLIP-2 and Qwen3-VL, about 14.6K lines with weight converters, plus KV caching for T5.
- **Serving fixes in vLLM:** Qwen3.5 starts on T4 GPUs again, and Sirocco-ASR-v1 loads directly from its original checkpoint.
- **Operators and kernels:** GeGLU is now part of the ONNX standard (opset 29). Native CPU and CUDA GroupNorm kernels for ONNX Runtime are in review.
- **Beyond PRs:** 18 [Keras model ports on Kaggle](https://www.kaggle.com/yassienwasfy/models) and 24 issues filed across Keras, JAX and vLLM.

<details>
<summary><b>Every contribution, with details</b></summary>

- **BLIP-2** ([#2699](https://github.com/keras-team/keras-hub/pull/2699)): a vision-language model with weight-conversion scripts and numerical-parity tests against OPT-2.7B/6.7B and Flan-T5-XL/XXL checkpoints (5.0K lines, 32 files).
- **T5 KV caching and a `Seq2SeqLM` task** ([#2932](https://github.com/keras-team/keras-hub/pull/2932)): removes redundant recomputation during autoregressive decoding.
- **vLLM** ([#66289](https://github.com/vllm-project/vllm/pull/66289), bug [#66288](https://github.com/vllm-project/vllm/issues/66288)): Qwen3.5 compiled GPU kernels at startup and could fail to build on T4 GPUs. The fix uses a Triton kernel on GPUs older than SM80, so nothing needs compiling.
- **ONNX** ([#8266](https://github.com/onnx/onnx/pull/8266)): added GeGLU as a function operator at opset 29.
- **Keras OpenVINO** ([#66](https://github.com/keras-team/keras-openvino/pull/66)): fixed `top_k` on bfloat16 inputs, which was breaking KerasHub's OpenVINO CI.
- **Qwen3-VL for KerasHub** ([#3186](https://github.com/keras-team/keras-hub/pull/3186)): the dense vision-language backbone, causal LM and Hugging Face converter (9.6K lines, 33 files).
- **vLLM Sirocco-ASR** ([#71707](https://github.com/vllm-project/vllm/pull/71707), issue [#71706](https://github.com/vllm-project/vllm/issues/71706)): vLLM now loads the original Sirocco-ASR-v1 checkpoint directly, mapping its Transformers weights onto the Cohere ASR model and dropping the unused CTC head, so no converted branch is needed.
- **KerasHub test helpers** ([#3184](https://github.com/keras-team/keras-hub/pull/3184), issue [#3185](https://github.com/keras-team/keras-hub/issues/3185)): shared `generate` and early-stopping helpers in the base `TestCase`, replacing tests that were copy-pasted across models.
- **Pipecat docs** ([#2008](https://github.com/pipecat-ai/docs/pull/2008), [#2073](https://github.com/pipecat-ai/docs/pull/2073)): listed my [pipecat-zonos3](https://github.com/yassienashrafwasfy/pipecat-zonos3) package as a community text-to-speech integration, with its own service page.
- **In review:**
  - **TorchTPU:** `torch.erfc` on Google's PyTorch backend for TPUs, tested on a TPU v5e ([#7901](https://github.com/google-pytorch/torch_tpu/pull/7901)).
  - **KerasHub:** the GLM-OCR model ([#3396](https://github.com/keras-team/keras-hub/pull/3396)).
  - **vLLM-Omni:** ZONOS3-Mini text-to-speech served through the OpenAI-compatible `/v1/audio/speech` endpoint, as a two-stage talker + codec pipeline ([#12159](https://github.com/vllm-project/vllm-omni/pull/12159)).
  - **ONNX Runtime:** native CPU and CUDA kernels for `GroupNormalization`-21, so a Stable Diffusion VAE decoder stays at 170 nodes instead of being inlined to 1,160 ([#34507](https://github.com/microsoft/onnxruntime/pull/34507)).
  - **keras.io:** a 2D multi-organ segmentation example with TransUNet ([#2361](https://github.com/keras-team/keras-io/pull/2361)).
- **vLLM beam search prototype** ([#72256](https://github.com/vllm-project/vllm/pull/72256), [#73450](https://github.com/vllm-project/vllm/pull/73450)): opt-in early stopping once enough beams have finished, which took a Qwen3.5-2B beam search run from 1,018 s to 18 s, and a fix for grammar-terminated beams being returned twice.
- **[Keras model ports on Kaggle](https://www.kaggle.com/yassienwasfy/models)** (18 models): Stable Diffusion 1.4, 2.1 and 2.1 Base, BLIP-2 (OPT-2.7B, OPT-6.7B, Flan-T5-XL, Flan-T5-XXL), InstructBLIP Vicuna-7B, Qwen3-VL, TinyCLIP, MobileCLIP-B, DC-AE, TAESD, CNN14 (PANNs), a compressed BK-SDM-Tiny, plus Arabic book OCR and PII masking models.
- Filed 24 issues across Keras, KerasHub, keras-io, JAX, vLLM and Keras OpenVINO. Maintainers merged fixes for 5 of my bug reports in KerasHub and keras-io, and I fixed 2 more myself (vLLM and Keras OpenVINO, above).

</details>

## 🛠️ Projects

<p align="center">
  <a href="https://github.com/yassienashrafwasfy/PII-Masking-System"><img src="assets/tiles/pii-masking.svg" width="32%" alt="PII Masking System, FastAPI, GLiNER, XLM-R"></a>
  <a href="https://github.com/yassienashrafwasfy/hadith-search"><img src="assets/tiles/hadith-search.svg" width="32%" alt="Hadith Search, pgvector, LangGraph"></a>
  <a href="https://github.com/yassienashrafwasfy/bugscout"><img src="assets/tiles/bugscout.svg" width="32%" alt="BugScout, MCP server for AI bug hunting"></a>
  <a href="https://github.com/yassienashrafwasfy/freeflow"><img src="assets/tiles/freeflow.svg" width="32%" alt="FreeFlow, self-hosted image labeling"></a>
  <a href="https://github.com/yassienashrafwasfy/pipecat-zonos3"><img src="assets/tiles/pipecat-zonos3.svg" width="32%" alt="pipecat-zonos3, streaming ZONOS3-Mini text-to-speech for Pipecat"></a>
  <a href="https://huggingface.co/masterofaudio2077"><img src="assets/tiles/hf-models.svg" width="32%" alt="Hugging Face models and datasets"></a>
</p>

- **PII Masking System:** finds and masks personal data in PDF, text, CSV and JSON files.
- **Hadith Search:** hybrid Arabic search over the six hadith books.
- **BugScout:** 47 MCP tools that let coding agents hunt bugs inside a Docker sandbox.
- **FreeFlow:** self-hosted image labeling with reproducible dataset versions.
- **pipecat-zonos3:** streaming multilingual speech for voice agents, on PyPI and in the official Pipecat docs.
- **Hugging Face:** Arabic embedding, OCR and speech models, plus 1,778 hours of Egyptian Arabic speech.

<details>
<summary><b>How each project works</b></summary>

- **[PII Masking System](https://github.com/yassienashrafwasfy/PII-Masking-System):** masks personal data in PDF, text, CSV and JSON. One gateway routes each request to a private per-team model service (XLM-RoBERTa, GLiNER, MedRoBERTa) that runs a shared detection and redaction pipeline, then returns masked files with consistent fake replacements. Comes with an evaluation leaderboard, CI/CD and VPS deployment.
- **[AI-powered Hadith Search](https://github.com/yassienashrafwasfy/hadith-search):** full-stack Arabic search over the six hadith books with FastAPI, PostgreSQL, pgvector, React, TypeScript and LangGraph. Hybrid BM25 + vector search with rank fusion, spelling suggestions and a reranker; the embedding model is shrunk and served with ONNX Runtime.
- **[BugScout](https://github.com/yassienashrafwasfy/bugscout):** an MCP server that lets Claude Code or Codex hunt bugs in Python code and REST APIs. Target code runs in a locked-down Docker sandbox; Postgres keeps an asset graph and exploration tree so the agent doesn't repeat itself; failures are re-run before they count, so flaky tests aren't reported as bugs. 47 tools covering static analysis, property tests, security probes and performance regressions.
- **[FreeFlow](https://github.com/yassienashrafwasfy/freeflow):** self-hosted image labeling with frozen, reproducible dataset versions and COCO / YOLO / VOC import and export. FastAPI, PostgreSQL, MinIO and a React canvas labeler, with an optional Rust (PyO3) accelerator for the VOC and COCO hot paths.
- **[pipecat-zonos3](https://github.com/yassienashrafwasfy/pipecat-zonos3):** streams speech from Zyphra's multilingual ZONOS3-Mini into [Pipecat](https://github.com/pipecat-ai/pipecat) voice-agent pipelines. Works with Zyphra's ggml, CUDA sgl and Apple Silicon mlx servers, or runs the model in-process; reports time-to-first-byte metrics. Published on [PyPI](https://pypi.org/project/pipecat-zonos3/) and listed in the official Pipecat docs.
- **[Models and datasets on Hugging Face](https://huggingface.co/masterofaudio2077):** [FADA](https://huggingface.co/masterofaudio2077/Fada_ar_embedding), an Arabic embedding model (similarity score 48.5 → 69.1, ahead of multilingual-e5-small); an [Arabizi to Arabic converter](https://huggingface.co/masterofaudio2077/byt5-small-arabizi-word); an [Arabic book OCR model](https://huggingface.co/masterofaudio2077/arabic-nougat-base-books-ocr) (0.9% character error rate); an [Egyptian Arabic text-to-speech model](https://huggingface.co/masterofaudio2077/voicetut-egyptian-tashkeel) fine-tuned on 59 hours of voweled speech; labelled Egyptian Arabic datasets such as [2,466 PII call scripts](https://huggingface.co/datasets/masterofaudio2077/egyptian-pii-call-scripts); and Egyptian Arabic speech corpora for ASR and TTS, including [EGY_Speech (1,778 hours)](https://huggingface.co/datasets/masterofaudio2077/EGY_Speech_1778_hours), its [VAD-segmented clips](https://huggingface.co/datasets/masterofaudio2077/EGY_Speech_pulse_stage1) (3.8K downloads) and [Egyptian podcasts for TTS](https://huggingface.co/datasets/masterofaudio2077/egyptian-podcasts-tts) (3.1K downloads).

</details>

## 📈 In numbers

<p align="center">
  <a href="https://huggingface.co/masterofaudio2077"><img src="assets/tiles/stat-hf.svg" width="32%" alt="31.3K all-time downloads across 67 Hugging Face models and datasets"></a>
  <a href="https://kaggle.com/yassienwasfy"><img src="assets/tiles/stat-kaggle.svg" width="32%" alt="921 forks on Kaggle, 18 models, 119 upvotes"></a>
  <a href="https://github.com/yassienashrafwasfy"><img src="assets/tiles/stat-oss.svg" width="32%" alt="10 merged pull requests in Keras, ONNX, vLLM, OpenVINO and Pipecat"></a>
</p>

<sub>Hugging Face counts are all-time downloads from the Hub API on 16 Dec 2026. Kaggle figures are from my Kaggle profile.</sub>

## 💼 Experience

**AI Engineer Intern** | Cegedim, Cairo, Egypt | Jul 2026 – Sep 2026

Personal-data masking platform for Dutch, French and English medical letters and PDFs, used by 3 AI teams. Team of 6.

- Wrote 49% of its Python (24,863 of 50,897 lines by `git blame`), the most of the 6 engineers.
- Cut text-processing time 30% (1,189 to 835 ms) and cache memory 57% (15.4 to 6.7 MB) after profiling with Scalene.
- Wrote about half of all tests, fixed about 39 bugs, and closed a leak that saved detected personal data in clear text.

<details>
<summary><b>More from this internship</b></summary>

- Added French and English support, new ID types (SSN, NPI, NHS number, GMC) and scanned-page reading; routed each document to the right language model with a rollback switch (XLM-RoBERTa, ONNX Runtime, PP-OCRv6).
- Wrote the training code and datasets for the detector, the versioned API contracts (v1.2 to v1.4) and the PDF redaction that keeps the page layout.

</details>

**AI Trainee** | NAID, New Capital, Egypt | Jul 2025 – Sep 2025

**Full-Stack Trainee** | NAID, New Capital, Egypt | Jul 2024 – Sep 2024

## 🧰 Toolkit

Python, PyTorch, JAX, Keras 3, vLLM, ONNX Runtime, OpenVINO, FastAPI, PostgreSQL and Docker.

<details>
<summary><b>Full toolkit</b></summary>

**Languages & backend** &nbsp;
<img src="https://img.shields.io/badge/Python-161b22?style=flat-square&logo=python&logoColor=4584b6" alt="Python" />
<img src="https://img.shields.io/badge/FastAPI-161b22?style=flat-square&logo=fastapi&logoColor=009485" alt="FastAPI" />
<img src="https://img.shields.io/badge/Django-161b22?style=flat-square&logo=django&logoColor=44B78B" alt="Django" />
<img src="https://img.shields.io/badge/PostgreSQL-161b22?style=flat-square&logo=postgresql&logoColor=4169E1" alt="PostgreSQL" />
<img src="https://img.shields.io/badge/React-161b22?style=flat-square&logo=react&logoColor=61DAFB" alt="React" />
<img src="https://img.shields.io/badge/TypeScript-161b22?style=flat-square&logo=typescript&logoColor=3178C6" alt="TypeScript" />

**ML frameworks** &nbsp;
<img src="https://img.shields.io/badge/JAX-161b22?style=flat-square&logo=google&logoColor=58a6ff" alt="JAX" />
<img src="https://img.shields.io/badge/Keras%203-161b22?style=flat-square&logo=keras&logoColor=FF4B4B" alt="Keras 3" />
<img src="https://img.shields.io/badge/TensorFlow-161b22?style=flat-square&logo=tensorflow&logoColor=FF6F00" alt="TensorFlow" />
<img src="https://img.shields.io/badge/PyTorch-161b22?style=flat-square&logo=pytorch&logoColor=EE4C2C" alt="PyTorch" />
<img src="https://img.shields.io/badge/Hugging%20Face-161b22?style=flat-square&logo=huggingface&logoColor=FFD21E" alt="Hugging Face" />
<img src="https://img.shields.io/badge/scikit--learn-161b22?style=flat-square&logo=scikitlearn&logoColor=F7931E" alt="scikit-learn" />

**Data** &nbsp;
<img src="https://img.shields.io/badge/NumPy-161b22?style=flat-square&logo=numpy&logoColor=4DABCF" alt="NumPy" />
<img src="https://img.shields.io/badge/Pandas-161b22?style=flat-square&logo=pandas&logoColor=F03FA0" alt="Pandas" />
<img src="https://img.shields.io/badge/Polars-161b22?style=flat-square&logo=polars&logoColor=CD792C" alt="Polars" />
<img src="https://img.shields.io/badge/Roboflow-161b22?style=flat-square&logo=roboflow&logoColor=A351FB" alt="Roboflow" />

**Training at scale** &nbsp;
<img src="https://img.shields.io/badge/TPU%20v5e--8-161b22?style=flat-square&logo=googlecloud&logoColor=4285F4" alt="TPU v5e-8" />
<img src="https://img.shields.io/badge/Multi--GPU-161b22?style=flat-square&logo=nvidia&logoColor=76B900" alt="Multi-GPU" />
<img src="https://img.shields.io/badge/Weights%20%26%20Biases-161b22?style=flat-square&logo=weightsandbiases&logoColor=FFBE00" alt="Weights and Biases" />
<img src="https://img.shields.io/badge/MLflow-161b22?style=flat-square&logo=mlflow&logoColor=0194E2" alt="MLflow" />
<img src="https://img.shields.io/badge/LoRA%20%2F%20QLoRA-161b22?style=flat-square&logoColor=bc8cff" alt="LoRA and QLoRA" />

**Deploy & optimize** &nbsp;
<img src="https://img.shields.io/badge/vLLM-161b22?style=flat-square&logoColor=bc8cff" alt="vLLM" />
<img src="https://img.shields.io/badge/ONNX%20Runtime-161b22?style=flat-square&logo=onnx&logoColor=e6edf3" alt="ONNX Runtime" />
<img src="https://img.shields.io/badge/OpenVINO-161b22?style=flat-square&logo=intel&logoColor=0071C5" alt="OpenVINO" />
<img src="https://img.shields.io/badge/TensorRT-161b22?style=flat-square&logo=nvidia&logoColor=76B900" alt="TensorRT" />
<img src="https://img.shields.io/badge/Quantization-161b22?style=flat-square&logoColor=bc8cff" alt="Quantization" />
<img src="https://img.shields.io/badge/Docker-161b22?style=flat-square&logo=docker&logoColor=2496ED" alt="Docker" />
<img src="https://img.shields.io/badge/GitLab%20CI-161b22?style=flat-square&logo=gitlab&logoColor=FC6D26" alt="GitLab CI" />
<img src="https://img.shields.io/badge/Gradio-161b22?style=flat-square&logo=gradio&logoColor=F97316" alt="Gradio" />
<img src="https://img.shields.io/badge/Streamlit-161b22?style=flat-square&logo=streamlit&logoColor=FF4B4B" alt="Streamlit" />
<img src="https://img.shields.io/badge/Git-161b22?style=flat-square&logo=git&logoColor=F05032" alt="Git" />
<img src="https://img.shields.io/badge/Linux-161b22?style=flat-square&logo=linux&logoColor=FCC624" alt="Linux" />

</details>
