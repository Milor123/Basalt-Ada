"""A museglimmer pack from LoyalAI/Loyal-Puli-1.5-30B (the `glimmer-ternary-v1` release): Meta's Muse Glimmer 1.5 30B
whose projection matrices are ternary blocks (ggml type 144, TQ1_G) in a rotated basis.

The release is a directory of safetensors shards beside its own loaders, not a transformers checkpoint: `embedding.st`
(the token embedding: 3-bit affine codes, a per-row factor `.d` and per-128 scales), `head.st` (the output head: 4-bit
affine codes, the same companions, the final norm), `scales.st` (per-layer norms, the ternary projections' log scales
`.s` and per-input-channel scales `.d`, the k/v projections' scales and per-row factors) and `layer-NN.st` (one per
layer: the ternary projections' `.q` trit bytes, `.g` gain indices and `.r` per-row factors, and the k/v codes).

The pack keeps every projection ternary; the rotation and the scales are the graph's, not baked into the weights
(models/museglimmer/kernels/tq1g.cu):

  TQ1_G (type 144)  the six layer projections (q, attn-gate, o, ffn gate/up/down): the release's ternary blocks (the
                    `.q` base-3 bytes repacked into TQ1_0's digit order, `.g` and `.s` beside them).
  <proj>.in_scale   F32 [K]: the release's per-input-channel scale `.d`; the graph multiplies the activation by it
                    before the 512-point Hadamard rotation.
  <proj>.out_scale  F32 [rows]: the release's per-row factor `.r`; the graph multiplies the product by it.
  Q8_0 (type 8)     the k and v projections: the release's 4-bit affine codes (group of 64) rounded to Q8_0 once here,
                    the per-row factor `.d` folded into the row's blocks.
  Q4_0 (type 2)     the token embedding (the release's 3-bit affine codes, group of 128) and the output head (its
                    4-bit affine codes): both rotated and scaled by `.d` and rounded to Q4_0 here, so the rotation and
                    the per-input-channel factor are baked into the weights and the graph runs them plain.
  F32 norms         the layer norms as the engine reads them: 1 + w for a layer's centered norms, w for the final one.
  tokenizer/*, meta from the release's config.json, generation_config.json, tokenizer.json, tokenizer_config.json and
                    chat_template.jinja.

The release is text only: no vision tower. Its matching DFlash 2 drafter, when given with --drafter DIR
(meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant), is converted as the `dflash.*` tensors: its NVFP4 projections kept
as ggml NVFP4 blocks (type 40, the block layout of the release's codes and scale bytes) with their tensor scale as
`<name>.scale`, its convolutions, norms and selector BF16 as stored. The pack carries no `v.*` tensors.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import struct
import sys
import tempfile
import time

import numpy as np

import checkpoint as C
import checkpoint_file as CF
import fp8_fp4_codecs
import model_sections as S
from model_file import TENSOR_ALIGN, Stream

ARCH = "museglimmer"
A = "museglimmer."
TEXT = "model.language_model."
H, FF, V, L, NH, NKV, HD = 6656, 19968, 202048, 52, 32, 2, 128
WINDOW = 2048
# the release's pre-tokenizer split (OpenAI's o200k expression, digits in threes from the left)
SPLIT = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
         r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
         r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")

TYPE_ID = {"F32": 0, "Q4_0": 2, "Q8_0": 8, "BF16": 30, "NVFP4": 40, "NVFP4_PLANES": 45, "MXFP8": 46,
           "I8_ROWS": 47, "TQ1_G": 144}
TQ1_BLOCK = 58          # bytes of a 256-value TQ1_G block
GAIN_LUT = np.array([0.62, 0.86, 1.12, 1.48], np.float32)

# the ternary matrices of a layer: (pack name, release name, rows, K)
TERNARY = (
    ("attn_q", "self_attn.q_proj", NH * HD, H),
    ("attn_gate", "self_attn.gate_proj", NH * HD, H),
    ("attn_output", "self_attn.o_proj", H, NH * HD),
    ("ffn_gate", "mlp.gate_proj", FF, H),
    ("ffn_up", "mlp.up_proj", FF, H),
    ("ffn_down", "mlp.down_proj", H, FF),
)
KV = (("attn_k", "self_attn.k_proj", NKV * HD, H), ("attn_v", "self_attn.v_proj", NKV * HD, H))
NORMS = (
    ("attn_norm", "input_layernorm", True),
    ("post_attention_norm", "post_attention_layernorm", True),
    ("ffn_norm", "pre_feedforward_layernorm", True),
    ("post_ffw_norm", "post_feedforward_layernorm", True),
)


def check(ok, message):
    if not ok:
        raise S.ConvertError(message)


def pad128(n: int) -> int:
    return (n + 127) // 128 * 128


class Shards:
    """The release's safetensors shards (`embedding.st`, `head.st`, `scales.st`, `layer-NN.st`): tensor name ->
    (file, absolute data offset, dtype, shape, bytes).  Names are the shards' own (`lm_head.weight.q`,
    `0.self_attn.q_proj.weight.d`, `model.language_model.embed_tokens.weight.q`)."""

    def __init__(self, d):
        self.dir = pathlib.Path(d)
        self.t = {}
        for p in sorted(self.dir.glob("*.st")):
            head, base = S.read_safetensors_header(p)
            # a layer shard's names are its own (`mlp.down_proj.weight.q`): prefix them with the layer number
            m = re.fullmatch(r"layer-(\d+)\.st", p.name)
            prefix = f"{int(m.group(1))}." if m else ""
            for k, v in head.items():
                if k == "__metadata__":
                    continue
                name = prefix + k
                check(name not in self.t, f"{p.name}: duplicate tensor {name}")
                a, b = v["data_offsets"]
                self.t[name] = (p, base + a, v["dtype"], list(v["shape"]), b - a)
        check(self.t, f"{self.dir}: no .st shards (a glimmer-ternary-v1 release)")
        cfg = self.dir / "config.json"
        self.config = json.loads(cfg.read_text(encoding="utf-8")) if cfg.is_file() else {}
        self.text = self.config.get("text_config", self.config)   # checkpoint.tokenizer_kv reads it

    def need(self, name, dtype, shape=None):
        check(name in self.t, f"{self.dir.name}: no tensor {name}")
        _, _, dt, sh, n = self.t[name]
        check(dt == dtype, f"{name} is {dt}, expected {dtype}")
        if shape is not None:
            check(sh == list(shape), f"{name} is {sh}, expected {list(shape)}")
        return self.t[name]

    def raw(self, name):
        p, off, _, _, n = self.t[name]
        with open(p, "rb") as f:
            f.seek(off)
            return f.read(n)

    def rows(self, name, row0, rows, row_bytes):
        p, off, _, _, _ = self.t[name]
        return np.fromfile(p, dtype=np.uint8, count=rows * row_bytes, offset=off + row0 * row_bytes).reshape(rows, row_bytes)

    def u8(self, name, shape=None):
        return np.frombuffer(self.raw(name), np.uint8).reshape(shape if shape is not None else self.need(name, "U8")[3])

    def f16(self, name, shape=None):
        return np.frombuffer(self.raw(name), "<f2").astype(np.float32).reshape(shape if shape is not None else self.need(name, "F16")[3])

    def bf16(self, name, shape=None):
        u = np.frombuffer(self.raw(name), "<u2")
        f = (u.astype(np.uint32) << 16).view(np.float32)
        return f.reshape(shape if shape is not None else self.need(name, "BF16")[3])


class Release:
    """The release's geometry, checked against what this converter reads."""

    def __init__(self, sh: Shards):
        self.sh = sh
        cfg_path = sh.dir / "config.json"
        check(cfg_path.is_file(), f"{sh.dir}: no config.json")
        self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
        tc = self.config.get("text_config", {})
        check(self.config.get("model_type") == "muse_glimmer" and tc.get("model_type") == "muse_glimmer_text",
              "config.json: not a muse_glimmer / muse_glimmer_text model")
        got = (int(tc["hidden_size"]), int(tc["intermediate_size"]), int(tc["vocab_size"]), int(tc["num_hidden_layers"]),
               int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"]),
               int(tc["sliding_window"]))
        check(got == (H, FF, V, L, NH, NKV, HD, WINDOW), f"config.json: geometry {got}, expected Glimmer 1.5 30B")
        kinds = list(tc["layer_types"])
        thetas = [float(t) for t in tc["layer_rope_theta"]]
        check(len(kinds) == L and len(thetas) == L, "config.json: layer_types / layer_rope_theta do not cover every layer")
        for l, (k, t) in enumerate(zip(kinds, thetas)):
            check((k, t) in (("sliding_attention", float(tc["rope_parameters"]["rope_theta"])), ("full_attention", 0.0)),
                  f"config.json: layer {l} is {k} with rope theta {t}")
        check(tc.get("attention_bias") is False and tc.get("hidden_activation") == "silu" and tc.get("tie_word_embeddings") is False,
              "config.json: expected no attention bias, silu, untied embeddings")
        check(tc.get("rope_parameters", {}).get("rope_type", "default") == "default", "config.json: expected the default rotation")
        self.kinds = kinds
        self.eps = float(tc["rms_norm_eps"])
        self.post_eps = float(tc["post_norm_eps"])
        self.q_scale = float(tc["qk_scale_factor"])
        self.out_mult = float(tc["output_multiplier"])
        self.softcap = float(tc["final_logit_softcapping"])
        self.theta = float(tc["rope_parameters"]["rope_theta"])
        self.context = int(tc["max_position_embeddings"])
        # a text-only release: config.json keeps the base's vision_config as a leftover, but no shard holds a tower
        check(not any(k.startswith(("v.", "mm.")) for k in sh.t), "the release carries vision tensors; this converter is text only")
        check(self.config.get("image_token_id") is not None, "config.json: no image_token_id")


class Plan:
    """The pack's `gguf` tensors in order: (name, type, type_id, ne [K, rows] or [n], bytes, chunks fn, how)."""

    def __init__(self, sh: Shards, g: Release):
        self.sh, self.g = sh, g
        self.items: list[tuple] = []
        self.draft = None
        self.kv = self._kv()
        self.tokens = sh.dir / "tokenizer.json"
        check(self.tokens.is_file(), f"{sh.dir}: no tokenizer.json")
        self._text()
        if self.draft is not None:
            add_draft(self, self.draft)

    def _kv(self):
        """The GGUF metadata the engine reads, from the release's config.json, generation_config.json, tokenizer and card."""
        sh, g = self.sh, self.g
        d = sh.dir
        gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8")) if (d / "generation_config.json").is_file() else {}
        kv = {"general.architecture": ARCH, "general.type": "model", "general.name": "Loyal Puli 1.5 30B"}
        for k, key in (("top_k", "general.sampling.top_k"), ("top_p", "general.sampling.top_p"),
                       ("temperature", "general.sampling.temp")):
            if k in gen:
                kv[key] = int(gen[k]) if k == "top_k" else C.f32(gen[k])
        kv.update({
            A + "block_count": L,
            A + "context_length": g.context,
            A + "embedding_length": H,
            A + "feed_forward_length": FF,
            A + "vocab_size": V,
            A + "attention.head_count": NH,
            A + "attention.head_count_kv": NKV,
            A + "attention.key_length": HD,
            A + "attention.value_length": HD,
            A + "attention.sliding_window": WINDOW,
            A + "attention.sliding_window_pattern": [k == "sliding_attention" for k in g.kinds],
            A + "attention.layer_norm_rms_epsilon": C.f32(g.eps),
            A + "attention.post_norm_epsilon": C.f32(g.post_eps),
            A + "attention.q_scale": C.f32(g.q_scale),
            A + "rope.freq_base": C.f32(g.theta),
            A + "output_multiplier": C.f32(g.out_mult),
            A + "final_logit_softcapping": C.f32(g.softcap),
            A + "image_token_id": int(g.config["image_token_id"]),
            A + "video_token_id": int(g.config.get("video_token_id", g.config["image_token_id"])),
            A + "native_gguf": True,
            "general.file_type": TYPE_ID["TQ1_G"],
            "general.quantization_version": 2,
        })
        kv.update(C.tokenizer_kv(sh, ARCH, SPLIT))
        return kv

    def add(self, name, type_name, ne, size, fn, how):
        """`fn` returns the tensor's bytes or a chunk generator (a Stream of `size` bytes)."""
        self.items.append((name, type_name, TYPE_ID[type_name], [int(x) for x in ne], int(size), fn, how))

    @staticmethod
    def type_bytes(type_name, ne):
        if type_name == "TQ1_G":
            return int(ne[1]) * (int(ne[0]) // 256) * TQ1_BLOCK
        if type_name in ("F32", "BF16"):
            n = int(np.prod(ne))
            return n * (4 if type_name == "F32" else 2)
        raise S.ConvertError(f"type {type_name}")

    def tensor_bytes(self, item):
        name, type_name, _, ne, size, fn, _ = item
        b = fn()
        if isinstance(b, (bytes, bytearray)):
            check(len(b) == size, f"{name}: {len(b)} bytes, expected {size}")
            return b
        return Stream(size, b)

    def norm(self, name, src):
        """A norm's BF16 weights widened to the fp32 factors the engine reads: 1 + w for a layer's centered norms, w for
        the final one (the release stores the centered weights; the engine applies 1 + w)."""
        centered = name != "output_norm.weight"
        x = self.sh.bf16(src, [H])
        f = (1.0 + x) if centered else x
        self.add(name, "F32", [H], H * 4, lambda: f.astype("<f4").tobytes(), "norm_factors")

    def _text(self):
        sh, g = self.sh, self.g
        self.matrix_head()
        self.norm("output_norm.weight", "model.language_model.norm.weight")
        for l in range(L):
            b = f"blk.{l}."
            for pack, rel, centered in NORMS:
                self.norm(b + pack + ".weight", f"{l}.{rel}.weight")
            for pack, rel, rows, K in TERNARY:
                self.ternary(b + pack, l, rel, rows, K)
            for pack, rel, rows, K in KV:
                self.kv_matrix(b + pack + ".weight", l, rel, rows, K)
            # the Q/K norm weights are uniform (the model's qk_scale_factor): the engine synthesizes them
            check(sh.need(f"{l}.self_attn.q_proj.weight.d", "F16", [H]), f"layer {l}: no per-input-channel scales")

    def matrix_head(self):
        """The token embedding (3-bit affine codes) and the output head (4-bit affine codes), each rotated and scaled
        into Q4_0 (the release stores every matrix in a rotated basis: W = rot(M) * diag(d))."""
        sh = self.sh
        e = "model.language_model.embed_tokens.weight"
        sh.need(e + ".q", "U8", [V, 2496])
        sh.need(e + ".s", "F16", [V, 104])
        sh.need(e + ".d", "F16", [H])
        self.affine("token_embd.weight", e, V, H, bits=3)
        h = "lm_head.weight"
        sh.need(h + ".q", "U8", [V, 3328])
        sh.need(h + ".s", "F16", [V, 104])
        sh.need(h + ".d", "F16", [H])
        self.affine("output.weight", h, V, H, bits=4)

    def affine(self, pack_name, rel, rows, K, bits):
        """A matrix the release stores as affine codes (bits a value, a scale per 128, a per-input-channel factor `.d`)
        rotated by the 512-point Hadamard transform and scaled by `.d`, rounded to Q4_0 (type 2: 32 values a block,
        one fp16 scale).  The rotation is a weight-side transform, so baking it here leaves the graph plain."""
        sh = self.sh
        check(K % 512 == 0 and rows % 32 == 0, f"{rel}: geometry {rows} x {K}")
        code = np.frombuffer(sh.raw(rel + ".q"), np.uint8).reshape(rows, -1)
        grp = K // sh.need(rel + ".s", "F16")[3][1]   # values a scale covers (64 in this release)
        sc = sh.f16(rel + ".s", [rows, K // grp])
        d = sh.f16(rel + ".d", [K])

        def chunks():
            step = 1024
            for r0 in range(0, rows, step):
                n = min(step, rows - r0)
                u = unpack3(code[r0:r0 + n]) if bits == 3 else unpack4(code[r0:r0 + n])
                w = (u.astype(np.float32) - ((1 << bits) - 1) / 2.0).reshape(n, K // grp, grp) * \
                    sc[r0:r0 + n][:, :, None]
                yield q4_0(rotate(w.reshape(n, K)) * d[None, :])

        self.add(pack_name, "Q4_0", [K, rows], rows * (K // 32) * 18, chunks, "affine_rotated_to_q4_0")

    def ternary(self, pack_name, l, rel, rows, K):
        """One of the six ternary projections of a layer, plus its per-input-channel scale `.d` and per-row factor `.r`."""
        sh = self.sh
        check(K % 256 == 0 and rows % 16 == 0, f"{rel}: geometry {rows} x {K}")
        q = sh.need(f"{l}.{rel}.weight.q", "U8")[3]
        gs = sh.need(f"{l}.{rel}.weight.g", "U8")
        rs = sh.need(f"{l}.{rel}.weight.r", "F16", [rows, 1])
        ss = sh.need(f"{l}.{rel}.weight.s", "U8", [rows, K // 128])
        ds = sh.need(f"{l}.{rel}.weight.d", "F16", [K])
        del q, gs, rs, ss, ds
        self.add(pack_name + ".weight", "TQ1_G", [K, rows], rows * (K // 256) * TQ1_BLOCK,
                 lambda: tq1_g_bytes(sh, l, rel, rows, K), "tq1_g_blocks")
        self.add(pack_name + ".in_scale", "F32", [K], K * 4,
                 lambda: sh.f16(f"{l}.{rel}.weight.d", [K]).astype("<f4").tobytes(), "in_scale")
        self.add(pack_name + ".out_scale", "F32", [rows], rows * 4,
                 lambda: sh.f16(f"{l}.{rel}.weight.r", [rows]).astype("<f4").tobytes(), "out_scale")

    def kv_matrix(self, pack_name, l, rel, rows, K):
        """A layer's k or v projection: 4-bit affine codes (group of 64) rotated and scaled by `.d`, rounded to Q8_0."""
        sh = self.sh
        check(K % 512 == 0 and rows % 32 == 0, f"{rel}: geometry {rows} x {K}")
        sh.need(f"{l}.{rel}.weight.q", "U8", [rows, K // 2])
        grp = K // sh.need(f"{l}.{rel}.weight.s", "F16")[3][1]
        sh.need(f"{l}.{rel}.weight.d", "F16", [K])

        def chunks():
            step = 1024
            code = np.frombuffer(sh.raw(f"{l}.{rel}.weight.q"), np.uint8).reshape(rows, K // 2)
            scv = sh.f16(f"{l}.{rel}.weight.s", [rows, K // grp])
            dv = sh.f16(f"{l}.{rel}.weight.d", [K])
            for r0 in range(0, rows, step):
                n = min(step, rows - r0)
                u = unpack4(code[r0:r0 + n])
                w = (u.astype(np.float32) - 7.5).reshape(n, K // grp, grp) * scv[r0:r0 + n][:, :, None]
                yield q8_0(rotate(w.reshape(n, K)) * dv[None, :])

        self.add(pack_name, "Q8_0", [K, rows], rows * (K // 32) * 34, chunks, "affine4_rotated_to_q8_0")


def rotate(w: np.ndarray) -> np.ndarray:
    """The release's 512-point rotation over each row: w @ H512 / sqrt(512), H512 the Sylvester-Hadamard matrix."""
    n, K = w.shape
    check(K % 512 == 0, f"rotation width {K} is not a multiple of 512")
    out = np.empty_like(w)
    h = hadamard512()
    for r0 in range(0, n, 512):
        blk = w[r0:r0 + 512].reshape(-1, 512)
        out[r0:r0 + 512] = (blk @ h).reshape(-1, K)
    return out


_H512 = None


def hadamard512() -> np.ndarray:
    global _H512
    if _H512 is None:
        h = np.ones((1, 1), np.float32)
        for _ in range(9):
            h = np.block([[h, h], [h, -h]])
        _H512 = (h / np.float32(np.sqrt(512.0))).astype(np.float32)
    return _H512


def unpack3(x: np.ndarray) -> np.ndarray:
    """The release's 3-bit codes: 8 values a 3-byte group, little-endian 24-bit words."""
    a = x.reshape(x.shape[0], -1, 3).astype(np.uint32)
    y = a[:, :, 0] | (a[:, :, 1] << 8) | (a[:, :, 2] << 16)
    return np.stack([(y >> (3 * i)) & 7 for i in range(8)], axis=-1).reshape(x.shape[0], -1)


def unpack4(x: np.ndarray) -> np.ndarray:
    """The release's 4-bit codes: two values a byte, low nibble first."""
    return np.stack((x & 15, x >> 4), axis=-1).reshape(x.shape[0], -1)


def tq1_g_bytes(sh: Shards, l: int, rel: str, rows: int, K: int) -> bytes:
    """The release's ternary matrix as TQ1_G blocks (58 bytes per 256 values).

    The release stores base-3 trits 5 to a byte, weight i at digit i % 5 of byte i // 5; TQ1_G holds the same trits in
    TQ1_0's digit order (qs[j] the digits of weights 32 n + j, qs[32 + j] of weights 160 + 16 n + j, qh[j] of weights
    240 + 4 n + j).  A digit d of a byte is ((byte * 3^d) * 3) >> 8 (0, 1, 2); the block's gains and log scales go in
    as the release packs them (one 2-bit gain per 16 weights, one 8-bit log scale per 128).
    """
    nb = K // 256
    qraw = np.frombuffer(sh.raw(f"{l}.{rel}.weight.q"), np.uint8)
    trits = np.stack([(qraw // m) % 3 for m in (1, 3, 9, 27, 81)], axis=1).reshape(-1)[: rows * K].reshape(rows, K)
    trits = trits.astype(np.uint8)
    # the gains are the release's own layout (4 two-bit indices a byte, chunk c at byte c / 4), which is TQ1_G's
    g = np.frombuffer(sh.raw(f"{l}.{rel}.weight.g"), np.uint8).reshape(rows, K // 64)
    s = np.frombuffer(sh.raw(f"{l}.{rel}.weight.s"), np.uint8).reshape(rows, K // 128)
    out = np.zeros((rows, nb, TQ1_BLOCK), np.uint8)
    blk = trits.reshape(rows, nb, 256)

    def digits(vals, n_digits):   # vals [rows, nb, nbytes, n_digits] -> packed bytes (5 digits to 243, 4 to 81)
        # llama.cpp's reference packer: v = the base-3 number, byte = (v * 256 + den - 1) / den, which decodes as
        # ((byte * 3^d) & 0xFF) * 3 >> 8
        # digit 0 (the first weight of the byte's group) is the most significant: v = v * 3 + t over the digits
        w = np.array([81, 27, 9, 3, 1][-n_digits:], np.uint64)
        v = (vals.astype(np.uint64) * w).sum(-1)
        den = 243 if n_digits == 5 else 81
        return (((v * 256 + (den - 1)) // den) & 0xFF).astype(np.uint8)

    out[:, :, 0:32] = digits(blk[:, :, :160].reshape(rows, nb, 5, 32).transpose(0, 1, 3, 2), 5)
    out[:, :, 32:48] = digits(blk[:, :, 160:240].reshape(rows, nb, 5, 16).transpose(0, 1, 3, 2), 5)
    # weights 240 + 4 n + j: byte j holds the four digits n of weights 240 + 4 n + j
    out[:, :, 48:52] = digits(blk[:, :, 240:256].reshape(rows, nb, 4, 4).transpose(0, 1, 3, 2), 4)
    out[:, :, 52:56] = g.reshape(rows, nb, 4)
    out[:, :, 56:58] = s.reshape(rows, nb, 2)
    return out.tobytes()


# ------------------------------------------------------------------ the DFlash 2 drafter (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
FP4_SUFFIX = {   # pack suffix under dflash.blk.L. -> release name under layers.L.
    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
}
DRAFT_BF16 = {   # pack suffix -> release suffix under layers.L.
    "attn_norm.weight": "input_layernorm.weight", "post_attention_norm.weight": "post_attention_layernorm.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight", "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_conv.base": "attention_conv.base_kernel", "attn_conv.weight": "attention_conv.kernel_projection.weight",
    "ffn_conv.base": "mlp_conv.base_kernel", "ffn_conv.weight": "mlp_conv.kernel_projection.weight",
}
DRAFT_GLOBAL_BF16 = {
    "dflash.hidden_norm.weight": "hidden_norm.weight", "dflash.norm.weight": "norm.weight",
    "dflash.selector.hidden.weight": "candidate_selector.hidden_projection.weight",
    "dflash.selector.pred": "candidate_selector.predecessor_codebook",
    "dflash.selector.succ": "candidate_selector.successor_codebook",
}
# the drafter's shape the engine runs (pack.cpp, DrafterGeometry): 5 layers, heads 32/8 of 128, width and MLP of the
# target, taps 1/13/25/37/49, block 16, selector rank 256 top-k 16, two-tap convolutions over 16-value groups
DRAFT_LAYERS, DRAFT_HEAD, DRAFT_NKV, DRAFT_RANK, DRAFT_TOPK, DRAFT_BLOCK, DRAFT_MASK = 5, 32, 8, 256, 16, 16, 201818
DRAFT_TARGETS = [1, 13, 25, 37, 49]


def ck_f32(ck, name) -> float:
    p, off, dt, sh, n = ck.t[name]
    if dt != "F32" or n != 4:
        raise S.ConvertError(f"{name} is {dt} {sh}, expected one F32")
    return float(np.fromfile(p, dtype="<f4", count=1, offset=off)[0])


def ck_raw_rows(ck, name, row0, rows, row_bytes):
    p, off, _, _, _ = ck.t[name]
    return np.fromfile(p, dtype=np.uint8, count=rows * row_bytes, offset=off + row0 * row_bytes).reshape(rows, row_bytes)


class DraftConfig:
    """The drafter release's config.json, checked against the target and the engine."""

    def __init__(self, d):
        ck = CF.Checkpoint(d, single=True)
        c = ck.config
        if c.get("architectures") != ["DFlash2DraftModel"]:
            raise S.ConvertError(f"{d}: not a DFlash2DraftModel")
        dc = c.get("dflash_config") or {}
        got = (int(c["hidden_size"]), int(c["intermediate_size"]), int(c["num_hidden_layers"]),
               int(c["num_attention_heads"]), int(c["num_key_value_heads"]), int(c["head_dim"]))
        if got != (H, FF, DRAFT_LAYERS, DRAFT_HEAD, DRAFT_NKV, HD):
            raise S.ConvertError(f"{d}: the drafter's geometry {got} is not Glimmer 1.5's DFlash assistant")
        if int(c["vocab_size"]) != V or int(c.get("num_target_layers", 0)) != L:
            raise S.ConvertError(f"{d}: the drafter's vocabulary or target layer count differs from the model's")
        if [int(t) for t in dc.get("target_layer_ids", [])] != DRAFT_TARGETS:
            raise S.ConvertError(f"{d}: target layers {dc.get('target_layer_ids')}, expected {DRAFT_TARGETS}")
        if (int(dc.get("block_size", 0)), int(dc.get("selector_rank", 0)), int(dc.get("selector_top_k", 0)),
                int(dc.get("conv_kernel_size", 0)), int(dc.get("conv_group_size", 0))) != \
                (DRAFT_BLOCK, DRAFT_RANK, DRAFT_TOPK, 2, 16):
            raise S.ConvertError(f"{d}: the drafter's block/selector/convolution settings are not the engine's")
        if int(dc.get("mask_token_id", -1)) != DRAFT_MASK:
            raise S.ConvertError(f"{d}: mask token {dc.get('mask_token_id')}, expected {DRAFT_MASK}")
        if c.get("is_causal") is not False or set(c.get("layer_types", [])) != {"sliding_attention"} or \
                not c.get("use_sliding_window", True) or int(c["sliding_window"]) != WINDOW:
            raise S.ConvertError(f"{d}: expected the non-causal sliding-window drafter of window {WINDOW}")
        rope = c.get("rope_parameters") or {}
        if rope.get("rope_type", "default") != "default":
            raise S.ConvertError(f"{d}: rope_type {rope.get('rope_type')}")
        q = c.get("quantization_config") or {}
        if q.get("quant_method") != "modelopt" or q.get("quant_algo") != "W4A16_NVFP4" or int(q.get("group_size", 0)) != 16:
            raise S.ConvertError(f"{d}: not Model Optimizer's W4A16_NVFP4 drafter export")
        self.ck = ck
        self.eps = float(c["rms_norm_eps"])
        self.theta = float(rope["rope_theta"])
        self.rank, self.top_k = DRAFT_RANK, DRAFT_TOPK


def nvfp4_blocks(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Model Optimizer's NVFP4 rows -> ggml NVFP4 blocks (type 40, 36 bytes per 64 values): the four UE4M3 sub-block
    scales, then qs[8s + j] holding value 16s + j in its low nibble and 16s + j + 8 in its high nibble.  `codes`
    [rows, K/2] (value 2i low nibble, 2i+1 high), `scales` [rows, K/16]."""
    rows, half = codes.shape
    K = half * 2
    if K % 64 or scales.shape != (rows, K // 16):
        raise S.ConvertError(f"NVFP4 rows: codes {codes.shape} and scales {scales.shape} do not match")
    nb = K // 64
    out = np.zeros((rows, nb, 36), np.uint8)
    out[:, :, :4] = scales.reshape(rows, nb, 4)
    # value v of a block is code byte v // 2, low nibble for even v; ggml's qs[8 s + j] holds (16s + j, 16s + j + 8)
    vals = np.stack((codes & 15, codes >> 4), -1).reshape(rows, nb, 4, 16)
    lo = vals[:, :, :, :8]
    hi = vals[:, :, :, 8:]
    out[:, :, 4:] = (lo | (hi << 4)).reshape(rows, nb, 32)
    return out.reshape(-1)


def add_draft(plan, cfg: DraftConfig) -> None:
    """The drafter's tensors appended to `plan` (Plan) from the assistant release."""
    ck = cfg.ck
    plan.draft = cfg
    E = H
    qd, kd = DRAFT_HEAD * HD, DRAFT_NKV * HD
    dyn = 4 * E // 16
    for name, src, shape in (("dflash.selector.hidden.weight", "candidate_selector.hidden_projection.weight", [DRAFT_RANK, E]),
                             ("dflash.selector.pred", "candidate_selector.predecessor_codebook", [V, DRAFT_RANK]),
                             ("dflash.selector.succ", "candidate_selector.successor_codebook", [V, DRAFT_RANK]),
                             ("dflash.hidden_norm.weight", "hidden_norm.weight", [E]),
                             ("dflash.norm.weight", "norm.weight", [E])):
        ck.need(src, "BF16", shape)
        plan.add(name, "BF16", list(reversed(shape)), int(np.prod(shape)) * 2,
                 lambda src=src: ck.raw(src).tobytes(), "as_stored_draft")
    # the feature projection: [E][E * n_targets] NVFP4 -> one [E][E] matrix per target layer (columns as stored)
    nfc = len(DRAFT_TARGETS)
    ck.need("fc.weight", "U8", [E, E * nfc // 2])
    ck.need("fc.weight_scale", "F8_E4M3", [E, E * nfc // 16])
    s2 = ck_f32(ck, "fc.weight_scale_2")
    for j in range(nfc):
        plan.add(f"dflash.fc.{j}.weight", "NVFP4", [E, E], E * (E // 64) * 36,
                 lambda j=j: draft_fc_chunk(ck, j, E, nfc), "nvfp4_columns")
        plan.add(f"dflash.fc.{j}.scale", "F32", [1], 4, lambda s2=s2: np.float32(s2).tobytes(), "weight_scale_2")
    for l in range(DRAFT_LAYERS):
        P, b = f"layers.{l}.", f"dflash.blk.{l}."
        for suf, src in DRAFT_BF16.items():
            shape = {"attn_q_norm.weight": [HD], "attn_k_norm.weight": [HD],
                     "attn_conv.base": [2, 2, E], "ffn_conv.base": [2, 2, E],
                     "attn_conv.weight": [dyn, E], "ffn_conv.weight": [dyn, E]}.get(suf, [E])
            ck.need(P + src, "BF16", shape)
            plan.add(b + suf, "BF16", list(reversed(shape)), int(np.prod(shape)) * 2,
                     lambda src=P + src: ck.raw(src).tobytes(), "as_stored_draft")
        for suf, src in FP4_SUFFIX.items():
            K, rows = {"attn_q": (E, qd), "attn_k": (E, kd), "attn_v": (E, kd), "attn_output": (qd, E),
                       "ffn_gate": (E, FF), "ffn_up": (E, FF), "ffn_down": (FF, E)}[suf]
            ck.need(P + src + ".weight", "U8", [rows, K // 2])
            ck.need(P + src + ".weight_scale", "F8_E4M3", [rows, K // 16])
            plan.add(b + suf + ".weight", "NVFP4", [K, rows], rows * (K // 64) * 36,
                     lambda src=P + src, rows=rows, K=K: draft_nvfp4_chunk(ck, src, rows, K), "nvfp4_as_stored")
            plan.add(b + suf + ".scale", "F32", [1], 4,
                     lambda src=P + src: np.float32(ck_f32(ck, src + ".weight_scale_2")).tobytes(), "weight_scale_2")


def draft_fc_chunk(ck, j, E, n):
    """Slice j ([E][E]) of the drafter's feature projection as ggml NVFP4 blocks."""
    K = E * n
    for r0 in range(0, E, 1024):
        rows = min(1024, E - r0)
        codes = np.fromfile(ck.t["fc.weight"][0], np.uint8, count=rows * (K // 2),
                            offset=ck.t["fc.weight"][1] + r0 * (K // 2)).reshape(rows, K // 2)
        codes = codes[:, j * E // 2:(j + 1) * E // 2]
        sc = np.fromfile(ck.t["fc.weight_scale"][0], np.uint8, count=rows * (K // 16),
                         offset=ck.t["fc.weight_scale"][1] + r0 * (K // 16)).reshape(rows, K // 16)
        sc = sc[:, j * E // 16:(j + 1) * E // 16]
        yield nvfp4_blocks(np.ascontiguousarray(codes), np.ascontiguousarray(sc)).tobytes()


def draft_nvfp4_chunk(ck, src, rows, K):
    """A drafter projection's NVFP4 as ggml blocks (type 40), row blocks read in chunks."""
    for r0 in range(0, rows, 1024):
        n = min(1024, rows - r0)
        codes = ck_raw_rows(ck, src + ".weight", r0, n, K // 2)
        sc = ck_raw_rows(ck, src + ".weight_scale", r0, n, K // 16)
        yield nvfp4_blocks(codes, sc).tobytes()


def draft_kv(cfg: DraftConfig) -> dict:
    P = A + "dflash."
    return {P + "block_count": DRAFT_LAYERS, P + "block_size": DRAFT_BLOCK, P + "mask_token_id": DRAFT_MASK,
            P + "target_layers": DRAFT_TARGETS, P + "conv_kernel": 2, P + "conv_group": 16,
            P + "selector_rank": DRAFT_RANK, P + "selector_top_k": DRAFT_TOPK, P + "sliding_window": WINDOW,
            P + "attention.head_count": DRAFT_HEAD, P + "attention.head_count_kv": DRAFT_NKV,
            P + "attention.key_length": HD, P + "feed_forward_length": FF,
            P + "rope.freq_base": C.f32(cfg.theta), P + "attention.layer_norm_rms_epsilon": C.f32(cfg.eps)}


def q4_0(x: np.ndarray) -> bytes:
    """ggml's reference Q4_0 rounding over rows of a float32 array: blocks of 32, fp16 d = amax / 8."""
    b = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    nb = b.shape[0]
    if nb == 0:
        return b""
    amax = np.abs(b).max(axis=1)
    d = (amax / 8.0).astype(np.float32)
    inv = np.where(d > 0, 1.0 / d, 0.0).astype(np.float32)
    v = np.clip(np.rint(b * inv[:, None]), -8, 7).astype(np.int8) + 8
    out = np.empty((nb, 18), np.uint8)
    out[:, :2].view(np.float16)[:, 0] = d
    # ggml's Q4_0: byte j holds element j (low nibble) and element j + 16 (high nibble)
    out[:, 2:] = v[:, :16].astype(np.uint8) | (v[:, 16:].astype(np.uint8) << 4)
    return out.tobytes()


def q8_0(x: np.ndarray) -> bytes:
    """ggml's reference Q8_0 rounding over rows of a float32 array: blocks of 32, fp16 d = amax / 127."""
    b = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    nb = b.shape[0]
    if nb == 0:
        return b""
    amax = np.abs(b).max(axis=1)
    d = (amax / 127.0).astype(np.float32)
    inv = np.where(d > 0, 1.0 / d, 0.0).astype(np.float32)
    v = np.clip(np.rint(b * inv[:, None]), -127, 127).astype(np.int8)
    out = np.empty((nb, 34), np.uint8)
    out[:, :2].view(np.float16)[:, 0] = d
    out[:, 2:].view(np.int8)[:] = v
    return out.tobytes()


def build(a, Job, fingerprint, die) -> None:
    import tokenizer
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        sh = Shards(a.checkpoint)
        g = Release(sh)
        plan = Plan(sh, g)
        name = a.name or "Loyal Puli 1.5 30B"
        plan.kv["general.name"] = name
        if getattr(a, "drafter", None):
            dcfg = DraftConfig(a.drafter)
            plan.draft = dcfg
            plan.kv.update(draft_kv(dcfg))
            add_draft(plan, dcfg)
        if getattr(a, "vision_from", None):
            import museglimmer_gguf as MGG
            import checkpoint_museglimmer_vision as MV
            clip = MGG.Source(a.vision_from, "clip")
            vitems, vkv = MV.gguf_tower(clip, getattr(a, "vision_quant", None) or "mxfp8")
            plan.kv.update({A + "vision." + k: v for k, v in vkv.items()})
            for name_, ty, ne, size, fn, how in vitems:
                plan.add(name_, ty, ne, size, fn, how)
            plan.vision = clip.path
        kv = plan.kv
    except S.ConvertError as e:
        die(str(e))
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            t = time.time()
            # a generator: add_parts consumes each part as it writes it, so a completed matrix is released before the
            # next one is encoded instead of all 312 TQ1_G blobs (5.27 GiB) living at once
            offs = w.add_parts("gguf", (plan.tensor_bytes(it) for it in plan.items), TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            tens = {}
            for (name_, type_name, tid, ne, size, _, how), off in zip(plan.items, offs):
                tens[name_] = {"type": type_name, "type_id": tid, "shape": [int(x) for x in ne], "bytes": size,
                               "offset": off, "how": how}
            meta = meta_json(a, sh, kv, tens, name, fingerprint)
            if plan.draft is not None:
                meta["drafter"] = {"dir": pathlib.Path(a.drafter).name,
                                   "config_sha256": hashlib.sha256((pathlib.Path(a.drafter) / "config.json").read_bytes()).hexdigest()}
            if getattr(plan, "vision", None) is not None:
                vp = pathlib.Path(plan.vision)
                meta["vision"] = {"gguf": vp.name, "size": vp.stat().st_size,
                                  "fingerprint_sha256_first_last_64mib_and_size": fingerprint(vp),
                                  "quant": getattr(a, "vision_quant", None) or "mxfp8"}
                meta["sources"].append({"path": vp.name, "size": vp.stat().st_size,
                                        "fingerprint_sha256_first_last_64mib_and_size": fingerprint(vp)})
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def meta_json(a, sh: Shards, kv: dict, tens: dict, name: str, fingerprint) -> dict:
    return {
        "format": "basalt",
        "version": 2,
        "name": name,
        "arch": ARCH,
        "converter": {"tool": "tools/convert/convert.py"},
        "sources": [{"path": p.name, "size": p.stat().st_size,
                     "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in sorted(sh.dir.glob("*.st"))],
        "gguf_kv": kv,
        "tensors": tens,
        "license": {"name": "Apache-2.0", "note": "weights derived from Meta's Muse Glimmer 1.5 30B (USAGE_POLICY.md)"},
        "loyalpuli": {
            "format": "glimmer-ternary-v1",
            "ternary": "TQ1_G (type 144): base-3 trits 5 to a byte in TQ1_0's digit order, a 2-bit gain index per 16 "
                       "weights (0.62 / 0.86 / 1.12 / 1.48) and an 8-bit log scale per 128, 2^((s - 128) / 24)",
            "rotation": "every TQ1_G matrix W is diag(out_scale) * M * H512 * diag(in_scale): the activation is scaled by "
                        "in_scale, rotated by the 512-point Sylvester-Hadamard transform and multiplied by the blocks, the "
                        "rows scaled by out_scale",
            "k_v": "Q8_0 rounded from the release's 4-bit affine codes (group of 64), its per-row factor folded in",
            "embedding": "Q4_0 rounded from the release's 3-bit affine codes (group of 128)",
            "norms": "F32 factors: 1 + w for the layers' centered norms, w for the final one",
        },
    }
