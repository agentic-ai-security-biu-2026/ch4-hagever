"""Authoritative SHA-256 pins for shipped v1.0-models core, tokenizer, and language packs.

Kept separate from the mutable `checkpoints/` directory so rewriting co-located
`meta.json` or `pack.json` files cannot bypass integrity verification.
"""
from __future__ import annotations

DEFAULT_CORE_DIR = "checkpoints/core"
DEFAULT_PACKS_DIR = "checkpoints/packs"

PINNED_CORE_SHA256 = "f4e339ab49ae88ad09c70ec0949d24315157d8307e3dc762d7b10c013d327007"
PINNED_TOKENIZER_SHA256 = "aebe0d3232d7759b8f45eece82e29300b6691e51230eea1132df40360ca2d70c"
PINNED_CORE_META_SHA256 = "b77107eed50a223e02b217c270f6a3c805e99fd03298f1a8cb1d75d260b64024"

PINNED_PACK_SHA256: dict[str, str] = {
    "ar": "c1edbca41799ecc28b907d5b3ebf512fa133160d78d8322eae87feaa50ad4aeb",
    "de": "682804fe6d7af4d03989f691de076edbcf2d19803e920d9a8c60e0f487c6f8fa",
    "es": "41019e07058a6d6d38ee1e784dee41967dda20b8bf3c481f5622ea20d2d28ec1",
    "fr": "459f539feacb9a5b8e53ee4392b58e4a56e0e54683f27ffaf6d4b82cbf8a5540",
    "ru": "5dd0d2e0f69b5fe486dd6d0ee13149c9aae5f90ca31b07967e385a0afcae47ec",
}

REQUIRED_ADAPTER_KEYS = ("lora_A", "lora_B", "heads_delta", "bio_delta")
