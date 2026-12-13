import argparse
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import torch
from PIL import Image, ImageOps
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

from fast_decode import fast_generate
from ops_opt import apply_optimizations

MODEL_NAME = "baidu/Unlimited-SVG"


def flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite transparent pixels onto white so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unlimited-SVG Transformers inference")
    parser.add_argument("image_path", type=str, help="Path to input image")
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default="output.svg",
        help="Output SVG file path (default: output.svg)",
    )
    parser.add_argument(
        "--opt-backend",
        choices=["auto", "triton", "pytorch", "none"],
        default="auto",
        help="Runtime operator optimization backend (default: auto)",
    )
    parser.add_argument(
        "--fast-decode",
        action="store_true",
        help="Use Static KV Cache + CUDA Graphs + Split-K FlashDecoding for LLM decode",
    )
    parser.add_argument(
        "--spec-draft",
        type=int,
        default=0,
        help="Optional lossless N-gram speculative draft length (requires --fast-decode, e.g. 4)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model_path = snapshot_download(MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    options = {"low_cpu_mem_usage": True}
    weights = list(Path(model_path).glob("model*.safetensors"))
    if len(weights) == 1:
        with safe_open(weights[0], framework="pt", device="cpu") as shard:
            metadata = shard.metadata()
        if metadata is None:
            options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}

    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        **options,
    ).eval().cuda()

    apply_optimizations(model, backend=args.opt_backend)

    original_generate = model.generate

    def generate(*g_args, **g_kwargs):
        g_kwargs.pop("temperature", None)
        if args.fast_decode:
            inp_ids = g_args[0] if g_args else g_kwargs.get("input_ids")
            return fast_generate(
                model,
                input_ids=inp_ids,
                images=g_kwargs.get("images"),
                images_seq_mask=g_kwargs.get("images_seq_mask"),
                images_spatial_crop=g_kwargs.get("images_spatial_crop"),
                max_new_tokens=30000,
                eos_token_id=g_kwargs.get("eos_token_id"),
                temperature=0.0,
                use_cuda_graph=True,
                speculative_draft_len=args.spec_draft,
            )
        g_kwargs.update(
            max_new_tokens=30000,
            no_repeat_ngram_size=0,
            do_sample=False,
            repetition_penalty=1,
        )
        return original_generate(*g_args, **g_kwargs)

    model.generate = generate
    with TemporaryDirectory() as directory:
        prepared = Path(directory) / "input.png"
        with Image.open(args.image_path) as image:
            ImageOps.pad(
                flatten_alpha(ImageOps.exif_transpose(image)),
                (2048, 2048),
                method=Image.Resampling.BICUBIC,
                color=(127, 127, 127),
            ).save(prepared)
        ctx = torch.no_grad() if args.fast_decode else torch.inference_mode()
        with ctx:
            raw = model.infer(
                tokenizer,
                prompt="<image> SVG:",
                image_file=str(prepared),
                output_path=directory,
                base_size=2048,
                image_size=2048,
                crop_mode=False,
                eval_mode=True,
            )

    out_svg = Path(args.output)
    out_svg.with_suffix(".txt").write_text(raw, encoding="utf-8")
    match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
    if match is None:
        raise RuntimeError(f"Incomplete SVG. See {out_svg.with_suffix('.txt')}.")
    svg = match.group()
    ElementTree.fromstring(svg)
    out_svg.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
