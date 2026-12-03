"""Curated model tiers for the setup wizard (BUILD_PLAN §2a).

Every curated model is an uncensored / heretic / abliterated variant — that
is a product requirement, not an accident. Tiers are MoE-first: experts live
in system RAM (`n_cpu_moe`), KV cache quantized, so a 12 GB card runs
30B-class MoE models. Estimates are for a 12 GB VRAM / 64 GB RAM class host
and are labelled as estimates in the UI. BYO models are always possible;
these are simply the paths with the least friction.
"""

from __future__ import annotations

EMBEDDING_MODEL = {
    "id": "embed-qwen3-06b",
    "label": "Qwen3 Embedding 0.6B (recommended)",
    "hf_repo": "Qwen/Qwen3-Embedding-0.6B-GGUF",
    "hf_file": "Qwen3-Embedding-0.6B-Q8_0.gguf",
    "alt": {
        "id": "embed-bge-m3",
        "label": "BGE-M3 (multilingual, larger)",
        "hf_repo": "gpustack/bge-m3-GGUF",
        "hf_file": "bge-m3-Q8_0.gguf",
    },
    "size_mb": 640,
    "vram_mb": 500,
    "always_resident": True,
}

TIERS: list[dict] = [
    {
        "id": "swift",
        "label": "Swift",
        "tagline": "Fastest replies, lighter prose",
        "model": {
            "label": "gpt-oss-20b heretic",
            "hf_repo": "huihui-ai/gpt-oss-20b-abliterated",
            "hf_file": "gpt-oss-20b-abliterated-Q4_K_M.gguf",
            "family": "gpt-oss",
            "size_mb": 12500,
        },
        "llamacpp": {
            "ctx_size": 16384,
            "n_gpu_layers": "auto",
            "n_cpu_moe": 0,
            "cache_type_k": "q8_0",
            "flash_attn": True,
            "reasoning_off": True,  # gpt-oss streams a thinking channel
        },
        "estimates": {"vram_mb": 11000, "tok_per_sec": [45, 80], "ram_gb": 24},
        "pros": ["Very fast", "Strong reasoning for its size", "Fits 12 GB fully on GPU"],
        "cons": ["Smaller creative range than 30B MoE", "Needs ~12 GB VRAM free"],
        "coexist_with_comfyui": False,
    },
    {
        "id": "balanced",
        "label": "Balanced (recommended)",
        "tagline": "Best quality-per-second on one 12 GB card",
        "model": {
            "label": "Qwen3-30B-A3B abliterated (MoE)",
            "hf_repo": "huihui-ai/Qwen3-30B-A3B-abliterated-I1-GGUF",
            "hf_file": "Qwen3-30B-A3B-abliterated-I1-Q4_K_M.gguf",
            "family": "qwen3-moe",
            "size_mb": 18700,
        },
        "llamacpp": {
            "ctx_size": 16384,
            "n_gpu_layers": 99,
            "n_cpu_moe": 48,  # all expert layers in system RAM — ~3 GB VRAM on measured hardware
            "cache_type_k": "q8_0",
            "flash_attn": True,
            "reasoning_off": True,  # Qwen3 thinking would eat the whole output budget
        },
        "estimates": {"vram_mb": 3300, "tok_per_sec": [28, 55], "ram_gb": 40},
        "pros": [
            "30B-class quality from 3B active experts",
            "Measured on RTX 5070: 3.3 GB VRAM via expert offload — ComfyUI coexists easily",
            "Strong multilingual storytelling",
        ],
        "cons": [
            "Wants ~40 GB system RAM free for experts",
            "Slower than Swift; ~9 GB VRAM variant (fewer experts offloaded) is faster but leaves no room for ComfyUI",
        ],
        "coexist_with_comfyui": True,
    },
    {
        "id": "quality",
        "label": "Quality",
        "tagline": "Heaviest prose, slower, most capable",
        "model": {
            "label": "GLM-4.5-Air uncensored",
            "hf_repo": "huihui-ai/GLM-4.5-Air-abliterated-GGUF",
            "hf_file": "GLM-4.5-Air-abliterated-Q4_K_M.gguf",
            "family": "glm-moe",
            "size_mb": 68000,
        },
        "llamacpp": {
            "ctx_size": 8192,
            "n_gpu_layers": 99,
            "n_cpu_moe": 64,
            "cache_type_k": "q8_0",
            "flash_attn": True,
        },
        "estimates": {"vram_mb": 9000, "tok_per_sec": [12, 25], "ram_gb": 96},
        "pros": ["Best narrative quality that fits this machine", "Long-context coherence"],
        "cons": ["~68 GB download", "Needs ~96 GB RAM", "Not for image co-residency"],
        "coexist_with_comfyui": False,
    },
    {
        "id": "light",
        "label": "Light",
        "tagline": "Runs anywhere, room for everything else",
        "model": {
            "label": "8B dense heretic",
            "hf_repo": "huihui-ai/Llama-3.1-8B-Instruct-abliterated-GGUF",
            "hf_file": "llama-3.1-8b-abliterated-q4_k_m.gguf",
            "family": "llama3",
            "size_mb": 4900,
        },
        "llamacpp": {
            "ctx_size": 8192,
            "n_gpu_layers": 99,
            "n_cpu_moe": 0,
            "cache_type_k": "q8_0",
            "flash_attn": True,
        },
        "estimates": {"vram_mb": 5500, "tok_per_sec": [50, 90], "ram_gb": 12},
        "pros": ["Small download", "Leaves room for ComfyUI + embedder", "Very fast"],
        "cons": ["Weakest prose", "Shorter coherence at long context"],
        "coexist_with_comfyui": True,
    },
]


def tier_by_id(tier_id: str) -> dict | None:
    return next((t for t in TIERS if t["id"] == tier_id), None)


def fits_host(tier: dict, host: dict) -> tuple[bool, str]:
    """host: {'vram_mb': int|None, 'ram_mb': int|None} from preflight."""
    est = tier["estimates"]
    ram = host.get("ram_mb")
    if ram and ram < est["ram_gb"] * 1024 * 0.9:
        return False, f"Needs ~{est['ram_gb']} GB system RAM"
    vram = host.get("vram_mb")
    if vram is not None and vram < est["vram_mb"] * 0.9:
        return False, f"Needs ~{est['vram_mb'] / 1000:.1f} GB VRAM"
    return True, ""
