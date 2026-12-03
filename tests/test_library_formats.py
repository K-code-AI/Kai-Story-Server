"""Reading a model file well enough to tell an admin the truth about it.

These tests build their own GGUF and safetensors headers rather than carrying
multi-gigabyte fixtures: every byte that matters for identification is in the
header, and a fixture file that nobody can read makes a wrong answer invisible.
The point of most of them is the honest negative — an unreadable file, an
unrecognised extension, a quant the header does not name.
"""

from __future__ import annotations

import struct

import pytest

from app.ai import tiers as tier_data
from app.library import formats
from helpers import write_gguf, write_safetensors


# ------------------------------------------------------------------------ GGUF


def test_a_gguf_header_answers_more_than_its_filename(tmp_path):
    path = write_gguf(
        tmp_path,
        "llama-3-8b-heretic-Q4_K_M.gguf",
        [
            ("general.architecture", 8, "llama"),
            ("general.name", 8, "Llama 3 8B Heretic"),
            ("general.file_type", 4, 16),
            ("tokenizer.ggml.model", 8, "gpt2"),
            ("general.quantization_version", 4, 2),
        ],
    )
    ins = formats.inspect_path(path)
    assert ins.format == "gguf" and ins.engines == ()  # engines come from describe()
    assert ins.family == "llama" and ins.display_name == "Llama 3 8B Heretic"
    assert ins.inspected is True
    out = formats.describe(path)
    assert out["engines"] == ["llamacpp"]
    # The name is louder than the enum: forks mislabel file_type more often.
    assert out["quant"] == "q4_k_m"


def test_a_model_without_a_tokenizer_says_what_it_cannot_do(tmp_path):
    path = write_gguf(
        tmp_path,
        "plain-base.gguf",
        [("general.architecture", 8, "llama"), ("general.file_type", 4, 12)],
    )
    out = formats.describe(path)
    assert out["format"] == "gguf"
    assert out["quant"] == "q8_0"  # only the header knows this one
    assert any("tokenizer" in n for n in out["notes"])


def test_an_embedding_model_is_not_offered_as_a_story_model(tmp_path):
    path = write_gguf(
        tmp_path,
        "bge-m3-Q8_0.gguf",
        [("general.architecture", 8, "bert"), ("tokenizer.ggml.model", 8, "gpt2")],
    )
    assert formats.describe(path)["format"] == "embedding"


def test_a_projector_is_labelled_as_a_part_of_something(tmp_path):
    path = write_gguf(
        tmp_path,
        "mmproj-model-F16.gguf",
        [("general.architecture", 8, "clip"), ("clip.vision.embedding_length", 4, 1024)],
    )
    out = formats.describe(path)
    assert out["format"] == "gguf-vision"
    assert any("alongside" in n for n in out["notes"])


def test_an_adapter_is_an_adapter_whether_it_says_so_or_not(tmp_path):
    named = write_gguf(
        tmp_path,
        "style.gguf",
        [("general.architecture", 8, "llama"), ("adapter.name", 8, "ink")],
    )
    assert formats.describe(named)["format"] == "gguf-lora"

    only_name = write_gguf(tmp_path, "ink-style-lora.gguf", [("general.architecture", 8, "llama")])
    out = formats.describe(only_name)
    assert out["format"] == "gguf-lora"
    assert any("the name is all we have" in n for n in out["notes"])


def test_a_file_that_is_not_really_gguf_is_reported_not_raised(tmp_path):
    wrong = tmp_path / "notes.gguf"
    wrong.write_bytes(b"this is a text file pretending hard")
    out = formats.describe(wrong)
    assert out["format"] == "unknown" and out["engines"] == []
    assert any("expected .gguf" in n for n in out["notes"])

    v1 = write_gguf(tmp_path, "ancient.gguf", [("general.architecture", 8, "llama")], version=1)
    assert any("v1" in n for n in formats.describe(v1)["notes"])

    empty = tmp_path / "empty.gguf"
    empty.write_bytes(b"GGUF")
    assert formats.describe(empty)["format"] == "unknown"


# ------------------------------------------------------------------ safetensors


def test_tensor_names_tell_a_lora_from_a_checkpoint(tmp_path):
    lora = write_safetensors(
        tmp_path,
        "detail.safetensors",
        ["lora_unet_down.blocks.0.lora_down.weight"],
        {"ss_network_module": "network.lora"},
    )
    out = formats.describe(lora)
    assert out["format"] == "lora" and out["engines"] == ["comfyui"]
    assert out["family"] == "network.lora"
    assert any("on its own" in n for n in out["notes"])

    checkpoint = write_safetensors(
        tmp_path,
        "dream.safetensors",
        ["first_stage_model.encoder.weight"],
        {"modelspec.title": "Dream 1.5", "modelspec.architecture": "sd15"},
    )
    described = formats.describe(checkpoint)
    assert described["format"] == "diffusion-checkpoint"
    assert described["display_name"] == "Dream 1.5" and described["family"] == "sd15"


def test_the_image_stages_are_named_as_stages(tmp_path):
    vae = write_safetensors(tmp_path, "vae-ft-mage.safetensors", ["vae.decoder.weight"])
    control = write_safetensors(tmp_path, "depth-controlnet.safetensors", ["control_model.body.weight"])
    text = write_safetensors(tmp_path, "clip-vit-large-text-encoder.safetensors", ["text_encoder.a"])

    assert formats.describe(vae)["format"] == "vae"
    assert formats.describe(control)["format"] == "controlnet"
    assert formats.describe(text)["format"] == "text-encoder"
    assert any("not a model on its own" in n for n in formats.describe(vae)["notes"])


def test_a_header_length_nobody_meant_is_refused(tmp_path):
    path = tmp_path / "broken.safetensors"
    path.write_bytes(struct.pack("<Q", 10**12) + b"junk")
    out = formats.describe(path)
    assert out["format"] == "unknown"
    assert any("not believable" in n for n in out["notes"])


# ------------------------------------------------------------- other containers


def test_a_pickle_is_listed_as_unread_not_guessed(tmp_path):
    path = tmp_path / "old-model.ckpt"
    path.write_bytes(b"\x80\x02cos")
    out = formats.describe(path)
    assert out["format"] == "torch-archive" and out["engines"] == []
    assert out["inspected"] is False
    assert any("pickle" in n for n in out["notes"])


def test_an_unknown_extension_stays_out_of_every_engine(tmp_path):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"whatever")
    out = formats.describe(path)
    assert out["format"] == "unknown" and out["engines"] == []
    assert any("unrecognised" in n for n in out["notes"])


# ---------------------------------------------------------------- de-censoring


def test_the_way_out_of_a_refusal_is_recorded_with_evidence():
    abliterated = formats.classify_content("llama-3.1-8b-instruct-abliterated-Q4_K_M.gguf")
    assert [m["method"] for m in abliterated["decensor"]] == ["abliterated"]
    assert abliterated["guarded_base"] is False

    plain = formats.classify_content("llama-3.1-8b-instruct-Q4_K_M.gguf")
    assert plain["decensor"] == [] and plain["guarded_base"] is True
    assert "tier picker" in plain["reason"]

    published = formats.classify_content("gpt-oss-20b-abliterated", "huihui-ai/gpt-oss-20b-abliterated")
    methods = [m["method"] for m in published["decensor"]]
    assert "abliterated" in methods and "publisher" in methods

    # A safety classifier is not a story model, and "guardian" is not "guard".
    assert formats.classify_content("llama-guard-3-8b")["safety_filter"] is True
    assert formats.classify_content("guardian-of-the-veil-gemma")["safety_filter"] is False


def test_a_verified_badge_means_this_exact_file():
    tier = tier_data.TIERS[0]
    model = tier["model"]
    assert formats.verified_tier(model["hf_repo"], model["hf_file"]) == tier["id"]
    # Same repo, different quant: the measurement was made on one file.
    assert formats.verified_tier(model["hf_repo"], "something-else-IQ2_XS.gguf") is None
    assert formats.verified_tier(tier_data.EMBEDDING_MODEL["hf_repo"]) == "embedding"
    assert formats.verified_tier("someone/else") is None
    assert formats.verified_tier(None) is None


def test_a_caveat_is_never_printed_twice(tmp_path):
    path = write_gguf(tmp_path, "mmproj-x.gguf", [("general.architecture", 8, "clip")])
    out = formats.describe(path)
    assert len([n for n in out["notes"] if "alongside" in n]) == 1
    # Every format we can name has an answer about who can load it, even if it is none.
    assert set(formats.ENGINES_BY_FORMAT) == set(formats.FORMATS)
    with pytest.raises(OSError):
        formats.read_gguf_metadata(tmp_path / "does-not-exist.gguf")
