# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "mlx-vlm==0.8.1",
#     "mlx==0.32.5",
#     "numpy==2.5.5",
#     "pillow==13.0.0",
#     "huggingface_hub==2.6.0",
# ]
# ///
"""Unlimited-SVG with MLX on Apple Silicon: one image in, one SVG out.

    uv run infer_mlx.py IMAGE [--model REPO_OR_PATH] [--out output.svg]
                              [--max-tokens 30000] [--temperature 0]

Adapted, with the authors' permission, from unlimited_svg_mlx.py,
Copyright (c) 2026 Xylolabs, published with the MLX conversion of the weights
at https://huggingface.co/Xylolabs/Unlimited-SVG-MLX-bf16 and used under the
MIT License (the same terms as this repository; see LICENSE).
--model defaults to that repo and is read from the local Hugging Face cache
when it is there.

Written for mlx-vlm 0.8.1. The image is composited on white, EXIF-transposed
and padded to one 2048 x 2048 view on gray (127, 127, 127) with bicubic
resampling; the prompt is "<image> SVG:"; decoding is greedy unless
--temperature is set. The vision encoder and the projector run in float32.
"""

import argparse
import re
import sys
import time
from pathlib import Path
from xml.etree import ElementTree

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from mlx.utils import tree_map
from mlx_vlm import load
from mlx_vlm.models.cache import KVCache
from mlx_vlm.models.deepseekocr import sam
from PIL import Image, ImageOps

DEFAULT_MODEL = "Xylolabs/Unlimited-SVG-MLX-bf16"
SIZE = 2048
PROMPT = "<image> SVG:"
EOS = 1
ROWS = 8  # query rows of the 128 x 128 SAM grid per attention chunk
# Decoding steps between clears of MLX's buffer cache. The KV cache grows in
# 256-token steps and MLX keeps each outgrown buffer for reuse, so without
# clearing, the cache grows with the square of the drawing's length: over
# 100 GB for a 30,000-token drawing.
CLEAR_EVERY = 256


def sam_global_attention(self, x):
    """SAM attention with the relative-position bias built in row chunks.

    The stock layer builds heads x N x N bias values at once (N = 16,384
    tokens at 2048 px). The result is the same; only the peak memory differs.
    """
    batch, height, width, _ = x.shape
    tokens = height * width
    if not self.use_rel_pos or tokens <= 4096:
        return _stock_attention(self, x)
    heads = self.num_heads
    qkv = (
        self.qkv(x)
        .reshape(batch, tokens, 3, heads, -1)
        .transpose(2, 0, 3, 1, 4)
    )
    q, k, v = qkv[0], qkv[1], qkv[2]
    dim = q.shape[-1]
    rel_h = sam.get_rel_pos(height, height, self.rel_pos_h)
    rel_w = sam.get_rel_pos(width, width, self.rel_pos_w)
    grid = q.reshape(batch, heads, height, width, dim)
    out = []
    for top in range(0, height, ROWS):
        rows = grid[:, :, top : top + ROWS]
        n = rows.shape[2]
        bias_h = mx.einsum("bnhwc,hkc->bnhwk", rows, rel_h[top : top + n])
        bias_w = mx.einsum("bnhwc,wkc->bnhwk", rows, rel_w)
        bias = (bias_h[..., :, None] + bias_w[..., None, :]).reshape(
            batch, heads, n * width, tokens
        )
        part = mx.fast.scaled_dot_product_attention(
            rows.reshape(batch, heads, n * width, dim),
            k,
            v,
            scale=self.scale,
            mask=bias.astype(q.dtype),
        )
        mx.eval(part)
        out.append(part)
    y = mx.concatenate(out, axis=2)
    y = (
        y.reshape(batch, heads, height, width, dim)
        .transpose(0, 2, 3, 1, 4)
        .reshape(batch, height, width, -1)
    )
    return self.proj(y)


_stock_attention = sam.Attention.__call__
sam.Attention.__call__ = sam_global_attention


def prepare_image(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, (255, 255, 255))
            image.paste(rgba, mask=rgba.getchannel("A"))
        else:
            image = image.convert("RGB")
        return ImageOps.pad(
            image,
            (SIZE, SIZE),
            method=Image.Resampling.BICUBIC,
            color=(127, 127, 127),
        )


def resolve_model(model):
    """Return a local directory for MODEL.

    A directory is used as given; a repo ID is read from the Hugging Face
    cache, and downloaded only when it is not cached.
    """
    path = Path(model).expanduser()
    if path.is_dir():
        return str(path)
    try:
        return snapshot_download(model, local_files_only=True)
    except LocalEntryNotFoundError:
        print(
            f"{model} is not in the Hugging Face cache; downloading",
            file=sys.stderr,
        )
        return snapshot_download(model)


def load_model(path):
    model, processor = load(resolve_model(path))
    for part in (model.sam_model, model.vision_model, model.projector):
        part.update(
            tree_map(lambda p: p.astype(mx.float32), part.parameters())
        )
    return model, processor


def prefill(model, processor, image):
    """Run the image and the prompt.

    Returns the next-token logits and the KV cache.
    """
    inputs = processor(
        text=PROMPT,
        images=[image],
        inference_mode=False,
        image_size=SIZE,
        base_size=SIZE,
        cropping=False,
    )
    pixels = mx.array(np.asarray(image, dtype=np.float32) / 127.5 - 1.0)
    pixels = pixels.transpose(2, 0, 1)[None]
    embeds = model.get_input_embeddings(
        inputs["input_ids"],
        [inputs["images"][0], pixels],
        inputs["images_spatial_crop"],
        inputs["images_seq_mask"],
    ).inputs_embeds
    mx.eval(embeds)
    cache = [KVCache() for _ in model.language_model.layers]
    logits = model.language_model(
        inputs["input_ids"], inputs_embeds=embeds, cache=cache
    ).logits[:, -1]
    return logits, cache


def generate(model, processor, image, max_tokens=30000, temperature=0.0):
    logits, cache = prefill(model, processor, image)
    for step in range(1, max_tokens + 1):
        if temperature > 0:
            token = mx.random.categorical(
                logits.astype(mx.float32) / temperature
            )
        else:
            token = mx.argmax(logits, axis=-1)
        mx.eval(token)
        if token.item() == EOS:
            return
        yield token.item()
        if step % CLEAR_EVERY == 0:
            mx.clear_cache()
        logits = model.language_model(token[None], cache=cache).logits[:, -1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default="output.svg")
    parser.add_argument("--max-tokens", type=int, default=30000)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    load_start = time.perf_counter()
    model, processor = load_model(args.model)
    load_seconds = time.perf_counter() - load_start
    print(f"mlx: model loaded in {load_seconds:.1f}s", file=sys.stderr)
    tokenizer = processor.tokenizer
    image = prepare_image(args.image)
    ids = []
    prefill_start = start = last = time.perf_counter()
    for token in generate(
        model, processor, image, args.max_tokens, args.temperature
    ):
        ids.append(token)
        last = time.perf_counter()
        if len(ids) == 1:
            start = last
        elif len(ids) % 200 == 0:
            rate = (len(ids) - 1) / (last - start)
            print(f"{len(ids)} tokens, {rate:.1f} tokens/s", file=sys.stderr)
    text = tokenizer.decode(ids)
    if ids:
        rate = (len(ids) - 1) / (last - start) if len(ids) > 1 else 0.0
        prefill_seconds = start - prefill_start
        decode_seconds = last - start
        print(
            f"load {load_seconds:.1f}s | prefill {prefill_seconds:.1f}s | "
            f"decode {len(ids)} tokens in {decode_seconds:.1f}s "
            f"({rate:.1f} tokens/s) | "
            f"total {time.perf_counter() - load_start:.1f}s, "
            f"peak memory {mx.get_peak_memory() / 2**30:.1f} GB"
        )

    out = Path(args.out)
    out.with_suffix(".txt").write_text(text, encoding="utf-8")
    match = re.search(r"<svg\b.*?</svg>", text, re.DOTALL)
    if match is None:
        raise SystemExit(
            f"Incomplete SVG; the raw output is {out.with_suffix('.txt')}"
        )
    ElementTree.fromstring(match.group())
    out.write_text(match.group(), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
