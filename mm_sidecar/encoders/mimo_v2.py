"""MiMo-V2.6 vision + audio + video encoder (`mimo_v2`).

Covers:
  - MiMo-V2.6-Flash-MOPD          (visual.* 364 + audio_encoder.* 75 + speech_embeddings.0..19, H=4096)
  - MiMo-V2.6-Pro-MOPD            (visual.* 364 + audio_encoder.* 75 + speech_embeddings.0..19, H=6144)
  - MiMo-V2.6-Pro-MOPD-mlx-vlm    (converted MLX layout)

Architecture highlights:
  - Vision: 28-layer MiMoVL ViT with alternating row/column window attention + sinks + 2x2 merger.
  - Audio: Two-stage pipeline:
      1. Lazy-loaded encoder-only `MiMoAudioTokenizer` from `<model_dir>/audio_tokenizer`
         (loads ONLY `encoder.*` 449/828 tensors -> skips decoder weights, saves ~1 GiB RAM!).
         Encodes 16 kHz mono float32 audio -> 20-channel discrete RVQ codes.
      2. `speech_embeddings[0..19]` + `audio_encoder` (grouped by `group_size=4` -> LLM hidden_size).
  - Video: Qwen2.5-VL contiguous `<|vision_start|><|video_pad|>*N<|vision_end|>` expansion.
  - LLM RoPE/Mask: Standard 1D RoPE + standard causal attention (no M-RoPE, no bidirectional mask).
"""

from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from mlx_vlm.models.base import load_chat_template
from mlx_vlm.models.mimo_v2.audio import AudioEncoder, build_speech_embeddings
from mlx_vlm.models.mimo_v2.config import (
    AudioConfig,
    ModelConfig,
    TextConfig,
    VisionConfig,
)
from mlx_vlm.models.mimo_v2.vision import VisionModel
from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import (
    Qwen3VLImageProcessor,
    Qwen3VLVideoProcessor,
)

from .base import (
    MM_TYPE_AUDIO,
    MM_TYPE_IMAGE,
    MM_TYPE_VIDEO,
    BaseMultimodalEncoder,
    EncodeResult,
    MediaSpec,
    ParsedRequestMeta,
    apply_selective_quantization,
    detect_in_thinking,
    load_audio_waveform,
    load_pil_image,
    load_selected_weights,
    load_video_frames,
    mlx_to_bf16_u16,
    read_safetensors_selected,
)

_MM_PREFIXES = (
    "visual.",
    "vision_tower.",
    "audio_encoder.",
    "speech_embeddings.",
)


class MiMoV2Encoder(BaseMultimodalEncoder):
    """Vision + Audio + Video persistent MLX encoder for MiMo-V2.6 (Flash & Pro)."""

    family = "mimo_v2"
    modalities = ("image", "video", "audio")

    def __init__(self, model_dir: Path, config_dict: Dict[str, Any]):
        super().__init__(model_dir, config_dict)
        self.cfg = ModelConfig.from_dict(dict(config_dict))
        if isinstance(self.cfg.text_config, dict):
            self.cfg.text_config = TextConfig.from_dict(self.cfg.text_config)
        if isinstance(self.cfg.vision_config, dict):
            self.cfg.vision_config = VisionConfig.from_dict(self.cfg.vision_config)
        if isinstance(self.cfg.audio_config, dict):
            self.cfg.audio_config = AudioConfig.from_dict(self.cfg.audio_config)
        self.hidden_size = int(self.cfg.text_config.hidden_size)
        self.image_token_id = int(self.cfg.image_token_id)
        self.video_token_id = int(self.cfg.video_token_id)
        self.audio_token_id = int(self.cfg.audio_token_id)

        # 1. Load tokenizer + chat_template.jinja (fast tokenizer avoids trust_remote_code prompt)
        if (self.model_dir / "tokenizer.json").exists():
            self.tokenizer = PreTrainedTokenizerFast.from_pretrained(
                str(self.model_dir), local_files_only=True
            )
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_dir), local_files_only=True, trust_remote_code=True
            )
        load_chat_template(self.tokenizer, self.model_dir)

        # 2. Pure-NumPy Qwen3VLImageProcessor / Qwen3VLVideoProcessor configured from MiMo preprocessor_config.json
        pp_path = self.model_dir / "preprocessor_config.json"
        img_cfg = json.loads(pp_path.read_text(encoding="utf-8")) if pp_path.exists() else {}
        img_cfg.setdefault("patch_size", self.cfg.vision_config.patch_size)
        img_cfg.setdefault("temporal_patch_size", self.cfg.vision_config.temporal_patch_size)
        img_cfg.setdefault("merge_size", self.cfg.vision_config.spatial_merge_size)
        img_cfg.setdefault("image_mean", [0.485, 0.456, 0.406])
        img_cfg.setdefault("image_std", [0.229, 0.224, 0.225])
        img_cfg.setdefault("min_pixels", 8192)
        img_cfg.setdefault("max_pixels", 8388608)
        self.image_processor = Qwen3VLImageProcessor(**img_cfg)
        self.video_processor = Qwen3VLVideoProcessor(**img_cfg)

        # 3. Instantiate ONLY vision_tower eagerly; lazy-load audio_encoder + speech_embeddings + audio_tokenizer
        # on the first audio request (keeps image/video-only RSS ~1.6 GiB and full multimodal < 2.9 GiB!).
        self.vision_tower = (
            None if self.cfg.skip_vision else VisionModel(self.cfg.vision_config)
        )
        self.speech_embeddings = None
        self.audio_encoder = None

        # 4. Selective safetensors loading for vision weights ONLY
        if self.vision_tower is not None:
            raw_weights = load_selected_weights(
                self.model_dir,
                lambda k: k.startswith(("visual.", "vision_tower.")),
            )
            if not raw_weights:
                raise ValueError(f"No MiMo-V2.6 vision weights found in {self.model_dir}")

            vis_w: Dict[str, mx.array] = {}
            for k, v in raw_weights.items():
                if k.startswith("visual."):
                    vis_w[k[len("visual.") :]] = v
                elif k.startswith("vision_tower."):
                    vis_w[k[len("vision_tower.") :]] = v

            quant_cfg = config_dict.get("quantization") or config_dict.get("quantization_config")
            vis_w = self.vision_tower.sanitize(vis_w)
            apply_selective_quantization(self.vision_tower, vis_w, quant_cfg, prefix="vision_tower.")
            self.vision_tower.load_weights(list(vis_w.items()), strict=True)
            self.vision_tower.eval()
            mx.eval(self.vision_tower.parameters())
            del raw_weights, vis_w

        self.vision_dtype = (
            self.vision_tower.patch_embed.proj.weight.dtype
            if self.vision_tower is not None
            else mx.bfloat16
        )

        # Lazy audio codec tokenizer + audio encoder (loaded ONLY on first audio request!)
        self.audio_tokenizer_path = self.model_dir / "audio_tokenizer"
        self._audio_tokenizer = None

    def _ensure_audio_loaded(self):
        if self.audio_encoder is None or self.speech_embeddings is None:
            self.speech_embeddings = build_speech_embeddings(self.cfg.audio_config)
            self.audio_encoder = AudioEncoder(self.cfg.audio_config)
            raw_weights = load_selected_weights(
                self.model_dir,
                lambda k: k.startswith(("audio_encoder.", "speech_embeddings.")),
            )
            aud_w: Dict[str, mx.array] = {}
            speech_w: Dict[int, mx.array] = {}
            for k, v in raw_weights.items():
                if k.startswith("audio_encoder."):
                    aud_w[k[len("audio_encoder.") :]] = v
                elif k.startswith("speech_embeddings."):
                    speech_w[int(k.split(".")[1])] = v
            quant_cfg = self.config_dict.get("quantization") or self.config_dict.get("quantization_config")
            apply_selective_quantization(self.audio_encoder, aud_w, quant_cfg, prefix="audio_encoder.")
            self.audio_encoder.load_weights(list(aud_w.items()), strict=True)
            self.audio_encoder.eval()
            for idx, emb_mod in enumerate(self.speech_embeddings):
                if idx not in speech_w:
                    raise ValueError(f"Missing speech_embeddings.{idx}.weight in {self.model_dir}")
                emb_mod.load_weights([("weight", speech_w[idx])], strict=True)
                emb_mod.eval()
            mx.eval(self.audio_encoder.parameters(), *[e.parameters() for e in self.speech_embeddings])
            del raw_weights, aud_w, speech_w
            gc.collect()
            mx.clear_cache()

    def _run_vision_chunked(self, pixel_values: mx.array, grid_thw) -> mx.array:
        """Exact MiMo VisionModel forward with periodic mx.eval every 4 blocks to cap activation RAM."""
        vt = self.vision_tower
        grid_list = [tuple(int(v) for v in row) for row in grid_thw.tolist()]
        x = vt.patch_embed(pixel_values)

        rotary = vt._rot_pos_emb(grid_list)
        emb = mx.concatenate([rotary, rotary], axis=-1)
        row_cos, row_sin = mx.cos(emb), mx.sin(emb)
        col_index = vt._window_index(grid_list)
        reverse_index = mx.argsort(col_index)
        col_emb = vt._apply_index(emb, col_index)
        col_cos, col_sin = mx.cos(col_emb), mx.sin(col_emb)

        cu_seqlens, total = [0], 0
        for t, h, w in grid_list:
            for _ in range(t):
                total += h * w
                cu_seqlens.append(total)

        types = vt.window_attn_types
        for i, block in enumerate(vt.blocks):
            if types[i] == 1 and (i == 0 or types[i - 1] != 1):
                x = vt._apply_index(x, col_index)
            elif i > 0 and types[i] != 1 and types[i - 1] == 1:
                x = vt._apply_index(x, reverse_index)
            cos, sin = (col_cos, col_sin) if types[i] == 1 else (row_cos, row_sin)
            x = block(x, cos, sin, i in vt.fullatt_block_indexes, cu_seqlens)
            if (i + 1) % 4 == 0:
                mx.eval(x)

        out = vt.merger(x)
        mx.eval(out)
        return out

    def _get_audio_tokenizer(self):
        if self._audio_tokenizer is None:
            if not self.audio_tokenizer_path.is_dir():
                raise FileNotFoundError(
                    f"MiMo audio_tokenizer directory missing at {self.audio_tokenizer_path}"
                )
            import mlx.nn as nn
            from mlx_audio.codec.models.mimo_audio_tokenizer import MiMoAudioTokenizer
            from mlx_audio.codec.models.mimo_audio_tokenizer.model import (
                AudioEncoder as CodecAudioEncoder,
            )
            from mlx_audio.codec.models.mimo_audio_tokenizer.config import (
                ModelConfig as AudioTokConfig,
            )
            from mlx_audio.utils import load_config

            class _EncoderOnlyAudioTokenizer(MiMoAudioTokenizer):
                def __init__(self, config: AudioTokConfig):
                    nn.Module.__init__(self)
                    self.config = config
                    # Instantiate ONLY the encoder — never allocate the ~1.2 GiB unused decoder!
                    self.encoder = CodecAudioEncoder(config)

            tok_cfg = AudioTokConfig.from_dict(load_config(self.audio_tokenizer_path))
            tok_model = _EncoderOnlyAudioTokenizer(tok_cfg)

            # Load ONLY encoder.* weights from audio_tokenizer/model.safetensors
            enc_raw: Dict[str, mx.array] = {}
            for st_path in sorted(self.audio_tokenizer_path.glob("*.safetensors")):
                enc_raw.update(
                    read_safetensors_selected(st_path, lambda k: k.startswith("encoder."))
                )

            sanitized = tok_model.sanitize(enc_raw)
            del enc_raw
            expected = {key for key, _ in tree_flatten(tok_model.parameters())}
            if not expected.issubset(sanitized):
                missing = sorted(expected - sanitized)
                raise ValueError(f"MiMoAudioTokenizer encoder missing weights: {missing[:10]}")

            weights = {
                key: (
                    val.astype(mx.float32) if ".quantizer." in key else val.astype(mx.bfloat16)
                )
                for key, val in sanitized.items()
                if key in expected
            }
            del sanitized
            tok_model.load_weights(list(weights.items()), strict=True)
            del weights
            tok_model.eval()
            mx.eval(tok_model.encoder.parameters())
            gc.collect()
            mx.clear_cache()
            self._audio_tokenizer = tok_model
        return self._audio_tokenizer

    def _render_prompt(
        self, messages: List[Dict[str, Any]], meta: ParsedRequestMeta
    ) -> tuple[str, bool]:
        kw: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": meta.add_generation_prompt,
        }
        if meta.tools is not None:
            kw["tools"] = meta.tools
        if meta.enable_thinking is not None:
            kw["enable_thinking"] = meta.enable_thinking
        try:
            prompt_str = self.tokenizer.apply_chat_template(messages, **kw)
        except TypeError:
            kw.pop("enable_thinking", None)
            prompt_str = self.tokenizer.apply_chat_template(messages, **kw)
        return prompt_str, detect_in_thinking(prompt_str)

    def _per_image_max_pixels(
        self, images: List[MediaSpec], sizes: List[tuple[int, int]], meta: ParsedRequestMeta
    ) -> List[int]:
        factor = self.cfg.vision_config.patch_size * self.cfg.vision_config.spatial_merge_size
        px_per_tok = factor * factor
        default_cap = int(self.image_processor.max_pixels)

        caps: List[int] = []
        for spec in images:
            if spec.max_pixels is not None and spec.max_pixels > 0:
                caps.append(int(spec.max_pixels))
            elif meta.max_image_pixels is not None and meta.max_image_pixels > 0:
                caps.append(int(meta.max_image_pixels))
            elif spec.detail == "low":
                caps.append(min(default_cap, 512 * 512))
            else:
                caps.append(default_cap)

        env_budget = int(os.environ.get("MM_MAX_TOTAL_TOKENS", "24576"))
        budget = meta.max_total_mm_tokens
        if budget is None and len(images) > 1 and env_budget > 0:
            budget = env_budget
        if budget is not None and budget > 0 and len(images) > 0:
            est_tokens = sum(
                max(1, math.ceil(min(w * h, cap) / px_per_tok))
                for (w, h), cap in zip(sizes, caps)
            )
            if est_tokens > budget:
                per_img_px = max(65536, (budget // len(images)) * px_per_tok)
                caps = [min(c, per_img_px) for c in caps]
        return caps

    def _encode_vision_per_item(self, pixel_values: mx.array, grid_thw: mx.array) -> mx.array:
        rows = grid_thw.tolist()
        if len(rows) <= 1:
            return self._run_vision_chunked(pixel_values.astype(self.vision_dtype), grid_thw)
        feats: List[mx.array] = []
        offset = 0
        for row in rows:
            t, h, w = int(row[0]), int(row[1]), int(row[2])
            n_patches = t * h * w
            pv_slice = pixel_values[offset : offset + n_patches].astype(self.vision_dtype)
            offset += n_patches
            out_i = self._run_vision_chunked(pv_slice, mx.array([[t, h, w]], dtype=mx.int32))
            mx.eval(out_i)
            feats.append(out_i)
            mx.clear_cache()
        return mx.concatenate(feats, axis=0)

    def encode(
        self,
        messages: List[Dict[str, Any]],
        images: List[MediaSpec],
        videos: List[MediaSpec],
        audios: List[MediaSpec],
        meta: ParsedRequestMeta,
    ) -> EncodeResult:
        prompt_str, in_thinking = self._render_prompt(messages, meta)
        base_ids = [int(x) for x in self.tokenizer.encode(prompt_str, add_special_tokens=False)]
        merge_unit = self.cfg.vision_config.spatial_merge_size ** 2

        # 1. Process & encode images one-by-one (streams large 50MP batches with minimal RSS!)
        img_feats: Optional[mx.array] = None
        img_counts: List[int] = []
        if images:
            if self.vision_tower is None:
                raise ValueError("Vision tower is disabled in this MiMo checkpoint")
            # For multi-image batches, compute uniform per-image cap without holding all decoded bitmaps
            if len(images) > 1:
                est_sizes = [(4096, 4096)] * len(images)
                caps = self._per_image_max_pixels(images, est_sizes, meta)
            else:
                im0 = load_pil_image(images[0])
                caps = self._per_image_max_pixels(images, [(im0.width, im0.height)], meta)
                im0.close()
                del im0
            feat_list: List[mx.array] = []
            for spec, cap in zip(images, caps):
                pil_im = load_pil_image(spec, draft_max_pixels=cap)
                out = self.image_processor(images=[pil_im], max_pixels=cap)
                pil_im.close()
                del pil_im
                pv_i = mx.array(out["pixel_values"]).astype(self.vision_dtype)
                g_i = mx.array(out["image_grid_thw"], dtype=mx.int32)
                t, h, w = [int(x) for x in g_i[0].tolist()]
                img_counts.append((t * h * w) // merge_unit)
                f_i = self._run_vision_chunked(pv_i, g_i)
                mx.eval(f_i)
                feat_list.append(f_i)
                del pv_i, g_i, out
            if len(feat_list) > 1:
                gc.collect()
                mx.clear_cache()
            img_feats = mx.concatenate(feat_list, axis=0) if len(feat_list) > 1 else feat_list[0]
            mx.eval(img_feats)

        # 2. Process & encode videos (Qwen2.5-VL contiguous video_pad expansion!)
        vid_feats: Optional[mx.array] = None
        vid_counts: List[int] = []
        if videos:
            if self.vision_tower is None:
                raise ValueError("Vision tower is disabled in this MiMo checkpoint")
            vid_fps = meta.video_fps or 2.0
            max_frames = meta.max_video_frames or int(os.environ.get("MM_MAX_VIDEO_FRAMES", "32"))
            pv_list, grid_list = [], []
            for spec in videos:
                vdata = load_video_frames(
                    spec,
                    default_fps=vid_fps,
                    min_frames=4,
                    max_frames=max_frames,
                    max_frame_pixels=1024 * 1024,
                )
                v_out = self.video_processor(videos=[vdata.to_numpy_tchw()])
                for fr in vdata.frames:
                    fr.close()
                del vdata
                pv_list.append(mx.array(v_out["pixel_values_videos"]))
                grid_list.append(mx.array(v_out["video_grid_thw"], dtype=mx.int32))
            vid_pv = mx.concatenate(pv_list, axis=0)
            vid_grid = mx.concatenate(grid_list, axis=0)
            vid_counts = [int(t * h * w) // merge_unit for t, h, w in vid_grid.tolist()]
            vid_feats = self._encode_vision_per_item(vid_pv, vid_grid)
            mx.eval(vid_feats)

        # 3. Process & encode audio (lazy MiMoAudioTokenizer + AudioEncoder)
        aud_feats: Optional[mx.array] = None
        aud_counts: List[int] = []
        if audios:
            self._ensure_audio_loaded()
            audio_tok = self._get_audio_tokenizer()
            group_size = int(self.cfg.audio_config.group_size)
            n_ch = int(self.cfg.audio_config.audio_channels)
            aud_feat_list: List[mx.array] = []
            for spec in audios:
                wav = load_audio_waveform(spec, sample_rate=16000)
                codes = audio_tok.encode(wav, sample_rate=16000, num_quantizers=n_ch)
                mx.eval(codes)
                # codes shape: [n_ch, n_frames] -> transpose to [n_frames, n_ch]
                n_frames = int(codes.shape[1])
                n_toks = (n_frames + group_size - 1) // group_size
                aud_counts.append(n_toks)
                emb = self.audio_encoder(codes.T, self.speech_embeddings)
                mx.eval(emb)
                assert int(emb.shape[0]) == n_toks, f"Audio emb len {emb.shape[0]} != {n_toks}"
                aud_feat_list.append(emb)
            aud_feats = mx.concatenate(aud_feat_list, axis=0)
            mx.eval(aud_feats)
            # Release 635 MB codec tokenizer by default so MiMo stays < 2.6 GiB RSS even with both
            # vision + audio active (reloads from OS page cache via lazy mx.load in ~80 ms on next audio call).
            if os.environ.get("MM_KEEP_AUDIO_TOKENIZER", "0") != "1":
                self._audio_tokenizer = None
                del audio_tok
                gc.collect()
                mx.clear_cache()

        # 4. Expand image, video, and audio placeholders in token space
        expanded_ids: List[int] = []
        ic = vc = ac = 0
        for tok in base_ids:
            if tok == self.image_token_id:
                if ic >= len(img_counts):
                    raise ValueError("More image placeholders than images")
                expanded_ids.extend([self.image_token_id] * img_counts[ic])
                ic += 1
            elif tok == self.video_token_id:
                if vc >= len(vid_counts):
                    raise ValueError("More video placeholders than videos")
                expanded_ids.extend([self.video_token_id] * vid_counts[vc])
                vc += 1
            elif tok == self.audio_token_id:
                if ac >= len(aud_counts):
                    raise ValueError("More audio placeholders than audio inputs")
                expanded_ids.extend([self.audio_token_id] * aud_counts[ac])
                ac += 1
            else:
                expanded_ids.append(tok)

        if ic != len(img_counts):
            raise ValueError(f"Image placeholder count ({ic}) != images ({len(img_counts)})")
        if vc != len(vid_counts):
            raise ValueError(f"Video placeholder count ({vc}) != videos ({len(vid_counts)})")
        if ac != len(aud_counts):
            raise ValueError(f"Audio placeholder count ({ac}) != audios ({len(aud_counts)})")

        # 5. Assemble sorted (mm_positions, mm_embeds_bf16, mm_token_types)
        input_ids_arr = np.asarray(expanded_ids, dtype=np.int32)
        mm_token_types = np.zeros(len(expanded_ids), dtype=np.uint8)
        pos_parts: List[np.ndarray] = []
        emb_parts: List[np.ndarray] = []

        if img_feats is not None:
            img_pos = np.where(input_ids_arr == self.image_token_id)[0].astype(np.int32)
            assert len(img_pos) == int(img_feats.shape[0])
            mm_token_types[img_pos] = MM_TYPE_IMAGE
            pos_parts.append(img_pos)
            emb_parts.append(mlx_to_bf16_u16(img_feats))

        if vid_feats is not None:
            vid_pos = np.where(input_ids_arr == self.video_token_id)[0].astype(np.int32)
            assert len(vid_pos) == int(vid_feats.shape[0])
            mm_token_types[vid_pos] = MM_TYPE_VIDEO
            pos_parts.append(vid_pos)
            emb_parts.append(mlx_to_bf16_u16(vid_feats))

        if aud_feats is not None:
            aud_pos = np.where(input_ids_arr == self.audio_token_id)[0].astype(np.int32)
            assert len(aud_pos) == int(aud_feats.shape[0])
            mm_token_types[aud_pos] = MM_TYPE_AUDIO
            pos_parts.append(aud_pos)
            emb_parts.append(mlx_to_bf16_u16(aud_feats))

        if pos_parts:
            all_pos = np.concatenate(pos_parts, axis=0)
            all_emb = np.concatenate(emb_parts, axis=0)
            order = np.argsort(all_pos, kind="stable")
            mm_positions = np.ascontiguousarray(all_pos[order], dtype=np.int32)
            mm_embeds_bf16 = np.ascontiguousarray(all_emb[order], dtype=np.uint16)
        else:
            mm_positions = np.zeros((0,), dtype=np.int32)
            mm_embeds_bf16 = np.zeros((0, self.hidden_size), dtype=np.uint16)

        return EncodeResult(
            input_ids=input_ids_arr,
            mm_positions=mm_positions,
            mm_embeds_bf16=mm_embeds_bf16,
            hidden_size=self.hidden_size,
            position_ids_3d=None,
            mrope_delta=0,
            mm_token_types=mm_token_types,
            bidir_spans=None,
            embeds_post_scale=False,
            in_thinking=in_thinking,
        )
