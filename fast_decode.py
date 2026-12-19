"""Static KV Cache, Bucketed CUDA Graph Decoder, and Lossless N-gram Speculative Decoding.

Designed for baidu/Unlimited-SVG (DeepSeek-V2 MoE LLM) to eliminate per-token
Python / WDDM kernel-launch overhead and accelerate repetitive SVG generation
without altering greedy output distribution.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

try:
    from transformers.cache_utils import Cache as _HFCache
except Exception:  # pragma: no cover
    _HFCache = object


class BucketedStaticKVCache(_HFCache):
    """Pre-allocated static KV cache with bucketed active length for CUDA Graphs.

    During prefill (`prefill_mode=True`), returns the exact `[1, H, prefill_len, D]`
    slice so FlashAttention causal prefill runs without a padded mask.
    During decode (`prefill_mode=False`), performs zero-allocation `index_copy_`
    and returns the fixed-shape `[1, H, active_len, D]` view so CUDA Graphs capture
    cleanly while keeping SDPA KV bandwidth proportional to the current bucket.
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        max_total_len: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if _HFCache is not object:
            super().__init__()
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_total_len = max_total_len
        self.dtype = dtype
        self.device = device
        self.active_len = max_total_len
        self.prefill_mode = True
        self._seen_tokens = 0
        self.cur_len_gpu = torch.zeros((1,), dtype=torch.int64, device=device)
        self.flash_mid_out = torch.empty((num_kv_heads, 8, head_dim), dtype=torch.float32, device=device)
        self.flash_mid_lse = torch.empty((num_kv_heads, 8), dtype=torch.float32, device=device)

        self.key_cache: List[torch.Tensor] = [
            torch.zeros((1, num_kv_heads, max_total_len, head_dim), dtype=dtype, device=device)
            for _ in range(num_layers)
        ]
        self.value_cache: List[torch.Tensor] = [
            torch.zeros((1, num_kv_heads, max_total_len, head_dim), dtype=dtype, device=device)
            for _ in range(num_layers)
        ]

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        return self._seen_tokens

    def get_max_length(self) -> Optional[int]:
        return self.max_total_len

    def get_usable_length(self, new_seq_length: int, layer_idx: Optional[int] = 0) -> int:
        return self._seen_tokens

    def __len__(self) -> int:
        return self.num_layers

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        k_buf = self.key_cache[layer_idx]
        v_buf = self.value_cache[layer_idx]

        if self.prefill_mode:
            seq_len = key_states.shape[-2]
            k_buf[:, :, :seq_len, :].copy_(key_states)
            v_buf[:, :, :seq_len, :].copy_(value_states)
            if layer_idx == 0:
                self._seen_tokens = seq_len
            return key_states, value_states

        cache_position = cache_kwargs["cache_position"]
        k_buf.index_copy_(2, cache_position, key_states)
        v_buf.index_copy_(2, cache_position, value_states)
        return (
            k_buf[:, :, : self.active_len, :],
            v_buf[:, :, : self.active_len, :],
        )


def _select_bucket(needed_len: int, max_total_len: int) -> int:
    for bucket in (2048, 4096, 8192, 16384, 32768):
        if needed_len <= bucket:
            return min(bucket, max_total_len)
    return max_total_len


class _CUDAGraphStep:
    """Captures a fixed-shape `(q_len, active_len)` LLM decode step in a CUDA Graph."""

    def __init__(
        self,
        model: nn.Module,
        cache: BucketedStaticKVCache,
        cos_table: torch.Tensor,
        sin_table: torch.Tensor,
        q_len: int,
        active_len: int,
        greedy: bool = True,
    ) -> None:
        self.model = model
        self.cache = cache
        self.cos_table = cos_table
        self.sin_table = sin_table
        self.q_len = q_len
        self.active_len = active_len
        self.greedy = greedy
        self.device = cache.device

        self.static_input_ids = torch.zeros((1, q_len), dtype=torch.long, device=self.device)
        self.static_cache_pos = torch.arange(q_len, dtype=torch.long, device=self.device)
        self.pos_range = torch.arange(active_len, dtype=torch.long, device=self.device).view(
            1, 1, 1, active_len
        )
        self.graph: Optional[torch.cuda.CUDAGraph] = None
        self.static_logits: Optional[torch.Tensor] = None
        self.static_next_tokens: Optional[torch.Tensor] = None

        self._capture()

    def _forward_body(self) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        lm = self.model.model
        self.cache.active_len = self.active_len
        self.cache.prefill_mode = False

        pos_ids = self.static_cache_pos.view(1, self.q_len)
        cos = self.cos_table[pos_ids]
        sin = self.sin_table[pos_ids]
        attn_mask = self.pos_range <= self.static_cache_pos.view(1, 1, self.q_len, 1)

        hidden_states = lm.embed_tokens(self.static_input_ids)
        for layer in lm.layers:
            residual = hidden_states
            hidden_states = layer.input_layernorm(hidden_states)
            hidden_states, _, _ = layer.self_attn(
                hidden_states=hidden_states,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                past_key_value=self.cache,
                use_cache=True,
                cache_position=self.static_cache_pos,
                position_embeddings=(cos, sin),
            )
            hidden_states = residual + hidden_states

            residual = hidden_states
            hidden_states = layer.post_attention_layernorm(hidden_states)
            hidden_states = layer.mlp(hidden_states)
            hidden_states = residual + hidden_states

        hidden_states = lm.norm(hidden_states)
        logits = self.model.lm_head(hidden_states)
        if self.greedy:
            next_tokens = logits.argmax(dim=-1)
            return logits, next_tokens
        return logits, None

    def _capture(self) -> None:
        # Warmup on a side stream (required by PyTorch CUDA Graph capture)
        # Note: use the last valid slot (active_len - q_len) for warmup so we
        # never overwrite populated prompt KV slots [0 .. prompt_len - 1].
        warmup_start = max(self.active_len - self.q_len, 0)
        self.static_cache_pos.copy_(
            torch.arange(warmup_start, warmup_start + self.q_len, device=self.device, dtype=torch.long)
        )
        self.cache.cur_len_gpu.fill_(warmup_start + self.q_len)
        self.static_input_ids.zero_()

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s), torch.no_grad(), torch.autocast("cuda", dtype=self.cache.dtype):
            for _ in range(3):
                self._forward_body()
        torch.cuda.current_stream(self.device).wait_stream(s)

        self.graph = torch.cuda.CUDAGraph()
        with (
            torch.cuda.graph(self.graph),
            torch.no_grad(),
            torch.autocast("cuda", dtype=self.cache.dtype),
        ):
            self.static_logits, self.static_next_tokens = self._forward_body()

    def run(self, input_ids: torch.Tensor, start_pos: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        self.static_input_ids.copy_(input_ids)
        if self.q_len == 1:
            self.static_cache_pos.fill_(start_pos)
            self.cache.cur_len_gpu.fill_(start_pos + 1)
        else:
            self.static_cache_pos.copy_(
                torch.arange(start_pos, start_pos + self.q_len, device=self.device, dtype=torch.long)
            )
            self.cache.cur_len_gpu.fill_(start_pos + self.q_len)
        self.graph.replay()
        return self.static_logits, self.static_next_tokens


def _build_rope_tables(
    model: nn.Module, max_len: int, device: torch.device, dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute `[max_len, head_dim]` RoPE cos/sin tables once."""
    first_attn = model.model.layers[0].self_attn
    pos_ids = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0)
    dummy = torch.empty((1, 1, max_len, first_attn.head_dim), device=device, dtype=dtype)
    cos, sin = first_attn.rotary_emb(dummy, pos_ids)
    return cos[0].contiguous(), sin[0].contiguous()


def _find_ngram_draft(
    tokens: List[int],
    draft_len: int = 4,
    ngram_sizes: Tuple[int, ...] = (5, 4, 3, 2),
    window: int = 2048,
) -> Optional[List[int]]:
    """Find the most recent matching n-gram suffix in generated SVG tokens."""
    n_tok = len(tokens)
    for n in ngram_sizes:
        if n_tok < n + draft_len + 1:
            continue
        suffix = tokens[n_tok - n :]
        start_search = max(0, n_tok - window)
        # Search backwards for the most recent occurrence (highest SVG locality)
        for idx in range(n_tok - n - 1, start_search - 1, -1):
            if tokens[idx : idx + n] == suffix:
                cand = tokens[idx + n : idx + n + draft_len]
                if len(cand) == draft_len:
                    return cand
    return None


@torch.no_grad()
def fast_generate(
    model: nn.Module,
    input_ids: torch.Tensor,
    images: Any = None,
    images_seq_mask: Optional[torch.Tensor] = None,
    images_spatial_crop: Optional[torch.Tensor] = None,
    max_new_tokens: int = 8192,
    eos_token_id: Optional[int] = None,
    temperature: float = 0.0,
    use_cuda_graph: bool = True,
    speculative_draft_len: int = 0,
    stats_out: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """Fast single-sequence generation with Static KV Cache, CUDA Graphs & N-gram Speculation.

    When `temperature == 0.0` (greedy), both CUDA Graph decode and N-gram speculative
    decoding are mathematically lossless (identical token decisions to standard greedy).
    """
    device = input_ids.device
    assert input_ids.shape[0] == 1, "fast_generate currently supports batch_size=1"

    cfg = getattr(model.config, "language_config", model.config)
    if isinstance(cfg, dict):
        num_layers = cfg["num_hidden_layers"]
        num_kv_heads = cfg["num_key_value_heads"]
        head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]
        max_pos = cfg.get("max_position_embeddings", 32768)
    else:
        num_layers = cfg.num_hidden_layers
        num_kv_heads = cfg.num_key_value_heads
        head_dim = cfg.hidden_size // cfg.num_attention_heads
        max_pos = getattr(cfg, "max_position_embeddings", 32768)
    prompt_len = input_ids.shape[1]
    max_total_len = min(max_pos, prompt_len + max_new_tokens + speculative_draft_len + 16)
    dtype = torch.bfloat16 if device.type == "cuda" else next(model.parameters()).dtype
    greedy = temperature <= 0.0

    cache = BucketedStaticKVCache(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        max_total_len=max_total_len,
        dtype=dtype,
        device=device,
    )

    # 1. Vision + Prefill (exact original forward pass)
    with torch.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
        prefill_out = model(
            input_ids=input_ids,
            images=images,
            images_seq_mask=images_seq_mask,
            images_spatial_crop=images_spatial_crop,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )

    next_logits = prefill_out.logits[:, -1, :]
    if greedy:
        first_tok = int(next_logits.argmax(dim=-1).item())
    else:
        probs = torch.softmax(next_logits.float() / temperature, dim=-1)
        first_tok = int(torch.multinomial(probs, num_samples=1).item())

    generated: List[int] = [first_tok]
    if eos_token_id is not None and first_tok == eos_token_id:
        out_ids = torch.cat(
            [input_ids, torch.tensor([generated], dtype=torch.long, device=device)], dim=1
        )
        return out_ids

    # 2. Precompute RoPE tables and initialize bucketed CUDA Graph steps
    can_graph = use_cuda_graph and device.type == "cuda"
    cos_table, sin_table = _build_rope_tables(model, max_total_len, device, dtype)

    cur_pos = prompt_len
    active_bucket = _select_bucket(cur_pos + 256, max_total_len)
    step1_graph: Optional[_CUDAGraphStep] = None
    step_spec_graph: Optional[_CUDAGraphStep] = None
    use_spec = greedy and speculative_draft_len > 0

    def _ensure_bucket(needed_end: int) -> None:
        nonlocal active_bucket, step1_graph, step_spec_graph
        if needed_end > active_bucket or step1_graph is None:
            active_bucket = _select_bucket(needed_end, max_total_len)
            if can_graph:
                step1_graph = _CUDAGraphStep(
                    model, cache, cos_table, sin_table, q_len=1, active_len=active_bucket, greedy=greedy
                )
                if use_spec:
                    step_spec_graph = _CUDAGraphStep(
                        model,
                        cache,
                        cos_table,
                        sin_table,
                        q_len=speculative_draft_len + 1,
                        active_len=active_bucket,
                        greedy=True,
                    )

    _ensure_bucket(cur_pos + speculative_draft_len + 2)

    tok_buf_1 = torch.empty((1, 1), dtype=torch.long, device=device)
    tok_buf_spec = (
        torch.empty((1, speculative_draft_len + 1), dtype=torch.long, device=device)
        if use_spec
        else None
    )

    spec_attempts = 0
    spec_accepted = 0
    forward_steps = 0

    def _eager_step(inp: torch.Tensor, start_p: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        q_l = inp.shape[1]
        cache.active_len = active_bucket
        cache.prefill_mode = False
        cache.cur_len_gpu.fill_(start_p + q_l)
        cache_pos = torch.arange(start_p, start_p + q_l, device=device, dtype=torch.long)
        pos_ids = cache_pos.view(1, q_l)
        cos = cos_table[pos_ids]
        sin = sin_table[pos_ids]
        pos_range = torch.arange(active_bucket, device=device, dtype=torch.long).view(
            1, 1, 1, active_bucket
        )
        attn_mask = pos_range <= cache_pos.view(1, 1, q_l, 1)
        lm = model.model
        with torch.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
            h = lm.embed_tokens(inp)
            for layer in lm.layers:
                res = h
                h = layer.input_layernorm(h)
                h, _, _ = layer.self_attn(
                    hidden_states=h,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    past_key_value=cache,
                    use_cache=True,
                    cache_position=cache_pos,
                    position_embeddings=(cos, sin),
                )
                h = res + h
                res = h
                h = layer.post_attention_layernorm(h)
                h = layer.mlp(h)
                h = res + h
            h = lm.norm(h)
            logits = model.lm_head(h)
        next_toks = logits.argmax(dim=-1) if greedy else None
        return logits, next_toks

    # 3. Autoregressive Decode Loop
    while len(generated) < max_new_tokens:
        remaining = max_new_tokens - len(generated)

        # Try lossless N-gram speculative step when enabled and enough room remains
        draft = (
            _find_ngram_draft(generated, draft_len=speculative_draft_len)
            if (use_spec and remaining > speculative_draft_len)
            else None
        )

        if draft is not None:
            spec_attempts += 1
            _ensure_bucket(cur_pos + speculative_draft_len + 1)
            tok_buf_spec[0, 0] = generated[-1]
            for i, d_tok in enumerate(draft):
                tok_buf_spec[0, i + 1] = d_tok

            if can_graph and step_spec_graph is not None:
                _, pred_toks = step_spec_graph.run(tok_buf_spec, cur_pos)
            else:
                _, pred_toks = _eager_step(tok_buf_spec, cur_pos)
            forward_steps += 1

            preds = pred_toks[0].tolist()
            # Verify draft[0..K-1] against preds[0..K-1]
            n_match = 0
            hit_eos = False
            for i in range(speculative_draft_len):
                p_tok = preds[i]
                generated.append(p_tok)
                if eos_token_id is not None and p_tok == eos_token_id:
                    hit_eos = True
                    n_match = i
                    break
                if p_tok == draft[i]:
                    n_match += 1
                else:
                    break

            if hit_eos:
                spec_accepted += n_match
                cur_pos += n_match + 1
                break

            if n_match == speculative_draft_len:
                # All K draft tokens matched! Bonus token preds[K] is also free!
                spec_accepted += speculative_draft_len
                bonus_tok = preds[speculative_draft_len]
                generated.append(bonus_tok)
                cur_pos += speculative_draft_len + 1
                if eos_token_id is not None and bonus_tok == eos_token_id:
                    break
            else:
                spec_accepted += n_match
                cur_pos += n_match + 1
            continue

        # Standard single-token decode step
        _ensure_bucket(cur_pos + 1)
        tok_buf_1[0, 0] = generated[-1]
        if can_graph and step1_graph is not None:
            logits, pred_toks = step1_graph.run(tok_buf_1, cur_pos)
        else:
            logits, pred_toks = _eager_step(tok_buf_1, cur_pos)
        forward_steps += 1
        cur_pos += 1

        if greedy:
            next_tok = int(pred_toks[0, 0].item())
        else:
            probs = torch.softmax(logits[0, 0].float() / temperature, dim=-1)
            next_tok = int(torch.multinomial(probs, num_samples=1).item())

        generated.append(next_tok)
        if eos_token_id is not None and next_tok == eos_token_id:
            break

    if stats_out is not None:
        stats_out["new_tokens"] = len(generated)
        stats_out["forward_steps"] = forward_steps
        stats_out["spec_attempts"] = spec_attempts
        stats_out["spec_accepted"] = spec_accepted
        stats_out["tokens_per_step"] = len(generated) / max(forward_steps, 1)
        stats_out["final_bucket"] = active_bucket

    out_ids = torch.cat(
        [input_ids, torch.tensor([generated], dtype=torch.long, device=device)], dim=1
    )
    return out_ids
