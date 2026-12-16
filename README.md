<p align="center">
  <a href="https://github.com/baidu/Unlimited-SVG"><img src="assets/logo.png" width="34%" align="middle" alt="Baidu | ERNIE" /></a>
  &emsp;
  <a href="https://unlimited-svg.github.io/#case-gallery"><img src="assets/unlimited-logo.jpg" width="13%" align="middle" alt="Unlimited SVG" /></a>
</p>

<hr>

<h1 align="center">Unlimited SVG Works</h1>

<div align="center">
<a href="https://trendshift.io/repositories/390540?utm_source=trendshift-badge&amp;utm_medium=badge&amp;utm_campaign=badge-trendshift-390540" target="_blank" rel="noopener noreferrer"><img src="https://trendshift.io/api/badge/trendshift/repositories/390540/daily?language=Python" alt="baidu%2FUnlimited-SVG | Trendshift" width="250" height="55"/></a>
</div>

<div align="center">
  <a href="https://github.com/baidu/Unlimited-SVG">
    <img alt="GitHub" src="https://img.shields.io/badge/GitHub-Code-181717?logo=github&logoColor=white" />
  </a>
  <a href="https://huggingface.co/baidu/Unlimited-SVG">
    <img alt="Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-ffc107?color=ffc107&logoColor=white" />
  </a>
 <a href="https://modelscope.cn/models/baidu/Unlimited-SVG">
   <img src="https://img.shields.io/badge/ModelScope-Model-624aff?logo=modelscope" />
 </a>
</div>

<div align="center">
  <a href="https://Unlimited-SVG.github.io" target="_blank">
    <img alt="Blog" src="https://img.shields.io/badge/Blog-Unlimited--SVG-5B5BD6?logo=gitbook&logoColor=white" />
  </a>
  <a href="https://arxiv.org/abs/2612.24780">
    <img alt="arXiv" src="https://img.shields.io/badge/arXiv-Technical Report-b31b1b?logo=arxiv&logoColor=white" />
  </a>
  <a href="https://x.com/Baidu_Inc" target="_blank">
    <img alt="Twitter Follow" src="https://img.shields.io/badge/Twitter-Baidu Inc.-white?logo=x&logoColor=white" />
  </a>
</div>



<h3 align="center">Unlimited SVG Works: Trace On — Projection of Visual Worlds into SVG-Anything.</h3>

<div align="center">




<img src="assets/unlimited-svg-case-studies.gif" width="100%" alt="Unlimited-SVG case studies" />

</div>




## Release

- [2026/12/16] 📊 We introduce [**Unlimited SVG Bench**](https://github.com/ernie-research/Unlimited-SVG-Bench), an image-to-SVG benchmark featuring **500 images across 15 categories**, **22,796 fine-grained visual checks**, and **multimodal roundtable evaluation** to assess visual fidelity and semantic accuracy.
- [2026/12/16] 📄 Our paper is now available on [arXiv](https://arxiv.org/abs/2612.24780).
- [2026/12/01] 🤝 Thanks to [AK](https://x.com/_akhaliq) and [Hugging Face](https://huggingface.co/) for creating a demo for us. It is now available at [Hugging Face Spaces](https://huggingface.co/spaces/akhaliq/Unlimited-SVG-ZeroGPU).
- [2026/12/01] 🤝 Thanks to the [ModelScope community](https://github.com/modelscope) for their support. Our model is now available at [ModelScope](https://modelscope.cn/models/baidu/Unlimited-SVG).
- [2026/12/01] 🚀 We present [Unlimited-SVG](https://github.com/baidu/Unlimited-SVG/), a multimodal model that redraws any image as a structured, editable SVG using just 0.5B activated parameters.

## Overview

Generating a complete SVG for a complex image often exceeds 10,000 tokens—a long-context regime where large models quickly become slow and prohibitive. Built on DeepSeek-OCR, Unlimited SVG breaks this bottleneck from both ends.

On the input side, DeepEncoder compresses an entire 2048 × 2048 image into just 1024 vision tokens while preserving fine details such as small text, thin strokes, and exact spatial coordinates—dramatically shrinking the visual prefix before decoding even begins.

On the decoding side, its mixture-of-experts (MoE) architecture activates only ~0.5B parameters per token. Minimal visual prefix meets sparse active compute: Unlimited SVG sustains real-time generation well past 10,000 tokens—making long-horizon, complex SVG conversion practical on a compact, locally deployable model rather than relying on heavy frontier APIs like GPT-6.2 Astra, Claude Fable 5.2 and Gemini 4 Argon.

## Unlimited SVG Bench

Unlimited SVG scores **68.6/100** on [Unlimited SVG Bench](https://arxiv.org/abs/2612.24780), ranking **third among eight models** behind GPT-6.2 Astra (77.7) and Gemini 4 Carbon (76.4). Across the five visual dimensions, Unlimited SVG achieves its highest pass rate on layout (87.0%) and its lowest on attributes (60.8%).

Higher scores are better across all columns. Bold scores mark the best result for each metric.

| Model | Role | Overall (95% CI) | Visual P (/100) | LPIPS (/25) | PSNR (/25) | Attr. | Action | Layout | Scene | Rel. |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-6.2 Astra | R | **77.7** [76.6, 78.7] | 85.0 | **19.2** | **16.0** | 79.2 | 89.0 | **93.4** | 79.8 | 85.7 |
| Gemini 4 Carbon | R | 76.4 [75.5, 77.3] | **88.0** | 18.2 | 14.2 | **84.4** | **90.1** | 92.8 | **84.2** | **89.7** |
| **Unlimited SVG** | Ours | 68.6 [67.5, 69.7] | 70.9 | 18.2 | 14.9 | 60.8 | 74.3 | 87.0 | 66.4 | 67.5 |
| Claude Opus 5.5 | R | 46.6 [45.0, 48.2] | 45.0 | 13.2 | 10.9 | 30.8 | 42.4 | 72.7 | 29.5 | 47.6 |
| Qwen4 Max | R | 45.8 [44.2, 47.4] | 44.1 | 13.5 | 10.2 | 32.9 | 42.4 | 72.2 | 26.3 | 43.1 |
| GLM-5.4 | E | 38.9 [37.3, 40.6] | 37.5 | 10.9 | 9.3 | 29.5 | 37.0 | 47.6 | 28.5 | 41.8 |
| Kimi K3.1 Pro | E | 34.5 [33.2, 35.8] | 32.5 | 9.8 | 8.5 | 25.5 | 31.9 | 41.6 | 26.2 | 36.0 |
| DeepSeek V4.1 Flash | R | 26.6 [25.7, 27.6] | 16.9 | 9.6 | 8.6 | 13.2 | 16.4 | 20.3 | 17.2 | 18.9 |

- **Scoring** — Overall = 0.50 × Visual P + LPIPS + PSNR. The LPIPS and PSNR columns report mean point contributions, each worth up to 25 points. Components and totals are rounded independently.
- **Evaluation** — R denotes a roundtable member and E an external baseline. All five roundtable members evaluate Unlimited SVG. No member judges its own output.
- **Confidence intervals** — Brackets show 95% bootstrap confidence intervals for the overall score, computed from 5,000 resamples of the 500 test images with replacement.
- **Visual dimensions** — The last five columns report pass rates (%) for attributes (Attr.), actions, layout, scene, and relations (Rel.).

For more details, see the [Unlimited SVG Bench repository](https://github.com/ernie-research/Unlimited-SVG-Bench).

## Inference

Run from the repository root on x86-64 Linux with `uv`, a compatible NVIDIA
driver, and a free BF16-capable GPU. Use the Hugging Face model `baidu/Unlimited-SVG`, which supports
2048 × 2048 global inference. All examples use `ImageOps.pad` to resize
the long edge to 2048 pixels while preserving the aspect ratio, then center
the image on a gray **2048 × 2048** canvas without tiling. Transparent pixels
are composited onto white first, so images with alpha do not turn black.
The [MLX](#mlx-apple-silicon) example runs on Apple Silicon Macs instead.

### Temperature

All examples run greedily by default (`do_sample=False` in Transformers,
`temperature=0` in vLLM, `--temperature 0` in MLX) for deterministic output. Tune the sampling
temperature to the image type:

- **CAD, diagrams, charts, and other images that need exact detail
  consistency**: keep the temperature low (e.g., `0–0.3`) to preserve
  precise geometry and text.
- **Natural scenes and photos**: raise the temperature (e.g., `0.5–0.8`) to
  avoid repetitive loops and encourage more varied strokes.

To sample with Transformers, pass `do_sample=True` and a `temperature`
instead of the greedy override above; with vLLM, set `temperature` in the
request; with MLX, pass `--temperature`.

### Transformers

Install dependencies.

```bash
uv venv .venv-svg-hf --python 3.12
uv pip install --python .venv-svg-hf/bin/python \
  torch==2.6.0 torchvision==0.21.0 transformers==4.46.3 tokenizers==0.20.3 \
  safetensors==0.8.0 pillow==13.0.0 einops==0.8.2 addict==2.4.0 \
  easydict==1.14 accelerate==1.16.0 requests==2.34.2 \
  huggingface_hub==0.36.0
```

Save the following code as `infer_hf.py`.

```python
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import torch
from PIL import Image, ImageOps
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

model_name = "baidu/Unlimited-SVG"
image_path = sys.argv[1]


def flatten_alpha(image):
    """Composite transparent pixels onto white so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


model_path = snapshot_download(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
options = {"low_cpu_mem_usage": True}
weights = list(Path(model_path).glob("model*.safetensors"))
if len(weights) == 1:
    with safe_open(weights[0], framework="pt", device="cpu") as shard:
        metadata = shard.metadata()
    if metadata is None:
        options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}

model = AutoModel.from_pretrained(
    model_path, trust_remote_code=True, use_safetensors=True,
    torch_dtype=torch.bfloat16, attn_implementation="eager", **options,
).eval().cuda()
original_generate = model.generate

def generate(*args, **kwargs):
    kwargs.pop("temperature", None)
    kwargs.update(max_new_tokens=30000, no_repeat_ngram_size=0,
                  do_sample=False, repetition_penalty=1)
    return original_generate(*args, **kwargs)

model.generate = generate
with TemporaryDirectory() as directory:
    prepared = Path(directory) / "input.png"
    with Image.open(image_path) as image:
        ImageOps.pad(
            flatten_alpha(ImageOps.exif_transpose(image)), (2048, 2048),
            method=Image.Resampling.BICUBIC, color=(127, 127, 127),
        ).save(prepared)
    with torch.inference_mode():
        raw = model.infer(
            tokenizer, prompt="<image> SVG:", image_file=str(prepared),
            output_path=directory, base_size=2048, image_size=2048,
            crop_mode=False, eval_mode=True,
        )

Path("output.txt").write_text(raw, encoding="utf-8")
match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
if match is None:
    raise RuntimeError("Incomplete SVG. See output.txt.")
svg = match.group()
ElementTree.fromstring(svg)
Path("output.svg").write_text(svg, encoding="utf-8")
```

```bash
CUDA_VISIBLE_DEVICES=0 .venv-svg-hf/bin/python infer_hf.py /path/to/image.png
```

The first run downloads the model weights from Hugging Face and stores them in
the local Hugging Face cache. Subsequent runs reuse the cached files.

### vLLM

Install dependencies.

```bash
uv venv .venv-svg-vllm --python 3.12
uv pip install --python .venv-svg-vllm/bin/python \
  vllm==0.33.0 torch==2.14.0 nvidia-cudnn-cu13==9.24.0.43 \
  openai==3.60.0 pillow==13.0.0
```

Set the server image processor to 2048 × 2048 without tiling.

```bash
.venv-svg-vllm/bin/python - <<'PY'
import re
import sysconfig
from pathlib import Path

path = Path(sysconfig.get_path("purelib")) / "vllm/transformers_utils/processors/deepseek_ocr.py"
source = path.read_text()
for name, value in {"BASE_SIZE": 2048, "IMAGE_SIZE": 2048, "CROP_MODE": False}.items():
    source, count = re.subn(rf"^{name} = .+$", f"{name} = {value}", source, flags=re.M)
    if count != 1:
        raise RuntimeError(f"Cannot configure {name}")
temporary = path.with_suffix(".py.tmp")
temporary.write_text(source)
temporary.replace(path)
PY
```

Start the server in a terminal.

```bash
VLLM_CUDNN_LIB="$PWD/.venv-svg-vllm/lib/python3.12/site-packages/nvidia/cudnn/lib"
LD_LIBRARY_PATH="$VLLM_CUDNN_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  CUDA_VISIBLE_DEVICES=0 VLLM_USE_V2_MODEL_RUNNER=0 TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1 \
  .venv-svg-vllm/bin/vllm serve baidu/Unlimited-SVG \
  --served-model-name Unlimited-SVG --trust-remote-code \
  --no-enable-prefix-caching --mm-processor-cache-gb 0 \
  --limit-mm-per-prompt '{"image":1}' --max-model-len 32768 --max-num-seqs 1 \
  --gpu-memory-utilization 0.8 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}' \
  --host 127.0.0.1 --port 10000
```

Save the following code as `infer_vllm.py`.

```python
import base64
import io
import re
import sys
from pathlib import Path
from xml.etree import ElementTree

from openai import OpenAI
from PIL import Image, ImageOps


def flatten_alpha(image):
    """Composite transparent pixels onto white so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


buffer = io.BytesIO()
with Image.open(sys.argv[1]) as image:
    ImageOps.pad(
        flatten_alpha(ImageOps.exif_transpose(image)), (2048, 2048),
        method=Image.Resampling.BICUBIC, color=(127, 127, 127),
    ).save(buffer, format="PNG")
url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
client = OpenAI(base_url="http://127.0.0.1:10000/v1", api_key="EMPTY", timeout=6000)
raw_path = Path("output-vllm.txt")
with client.chat.completions.create(
    model="Unlimited-SVG",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "<image> SVG:"},
    ]}],
    temperature=0, top_p=1, max_tokens=30000, stream=True,
    extra_body={"top_k": 0, "repetition_penalty": 1},
) as stream, raw_path.open("w", encoding="utf-8") as output:
    for chunk in stream:
        if chunk.choices:
            output.write(chunk.choices[0].delta.content or "")

match = re.search(r"<svg\b.*?</svg>", raw_path.read_text(encoding="utf-8"), re.DOTALL)
if match is None:
    raise RuntimeError("Incomplete SVG. See output-vllm.txt.")
svg = match.group()
ElementTree.fromstring(svg)
Path("output-vllm.svg").write_text(svg, encoding="utf-8")
```

Run inference in a second terminal once the server is ready.

```bash
.venv-svg-vllm/bin/python infer_vllm.py /path/to/image.png
```

### MLX (Apple Silicon)

Run on an Apple Silicon Mac with `uv`. This example uses
[`Xylolabs/Unlimited-SVG-MLX-bf16`](https://huggingface.co/Xylolabs/Unlimited-SVG-MLX-bf16),
a community MLX conversion of `baidu/Unlimited-SVG` in bfloat16 without
quantization, and [`infer_mlx.py`](infer_mlx.py), adapted from the script
Xylolabs publishes with the weights. Peak memory is about 9 GB.

`infer_mlx.py` declares its dependencies inline, so `uv run` installs them
into a cached environment on the first run.

```bash
uv run infer_mlx.py /path/to/image.png --out output.svg
```

To use a virtual environment instead, install the same versions.

```bash
uv venv .venv-svg-mlx --python 3.12
uv pip install --python .venv-svg-mlx/bin/python \
  mlx-vlm==0.8.1 mlx==0.32.5 numpy==2.5.5 pillow==13.0.0 \
  huggingface_hub==2.6.0
.venv-svg-mlx/bin/python infer_mlx.py /path/to/image.png --out output.svg
```

The script reads the weights from the local Hugging Face cache when they are
there and downloads them otherwise. It writes the raw model output next to
the SVG (`output.txt`) and prints load, prefill and decode times. Add
`--temperature 0.5` for natural scenes and photos (see
[Temperature](#temperature)), `--max-tokens` to cap the output length, or
`--model` to load the weights from another repository or a local directory.

## Citation

```bibtex
@misc{liu2026unlimitedsvg,
  title = {Unlimited SVG Works: Trace On - Projection of Visual Worlds into SVG-Anything},
  author = {Fanfan Liu and Youyang Yin and Mingxin Huang and Jinyue Chen and
            Xin Zhao and Kangheng Lin and Yichen Zhang and Zefeng Zhang and
            Shuaiyi Nie and Zhenyu Zhang and YY},
  year = {2026},
  eprint = {2612.24780},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.24780}
}
```
