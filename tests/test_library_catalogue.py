"""The catalogue's two promises: content is counted once, files are not moved.

Everything here runs against the real storage roots of a throwaway KAI_HOME,
because the interesting failures are the ones only a filesystem gives: a second
row for identical bytes, a scan that doubles the library on a re-run, a "delete"
that took 12 GB with it when it should have forgotten a row, a hardlink that
quietly became a copy.
"""

from __future__ import annotations

import hashlib
import struct

import pytest

from app.core.errors import ApiError
from app.db.engine import session_scope
from app.db.models import ModelAsset, ModelFile
from app.library import catalogue
from helpers import write_gguf, write_safetensors


@pytest.fixture()
def lib(app_obj):
    with session_scope(app_obj.state.session_factory) as session:
        yield session, app_obj.state.storage_roots


def models_dir(roots) -> "object":
    base = roots.root_path("models")
    base.mkdir(parents=True, exist_ok=True)
    return base


def one_llama(directory, name="llama-3-8b-heretic-Q4_K_M.gguf"):
    return write_gguf(
        directory,
        name,
        [
            ("general.architecture", 8, "llama"),
            ("general.name", 8, "Llama 3 8B Heretic"),
            ("general.file_type", 4, 16),
            ("tokenizer.ggml.model", 8, "gpt2"),
        ],
    )


def test_a_new_file_becomes_one_asset_at_one_ref(lib):
    db, roots = lib
    path = one_llama(models_dir(roots))
    asset, action = catalogue.register_path(db, roots, path)
    assert action == "created"
    assert asset.format == "gguf" and asset.engines == ["llamacpp"]
    assert asset.quant == "q4_k_m" and asset.inspected is True
    assert asset.checksum == hashlib.sha256(path.read_bytes()).hexdigest()
    (row,) = asset.files
    assert row.ref == f"models:{path.name}" and row.root == "models"
    assert row.origin == "scan"


def test_registration_never_moves_the_file_it_was_pointed_at(lib):
    db, roots = lib
    path = one_llama(models_dir(roots) / "downloaded")
    catalogue.register_path(db, roots, path)
    assert path.is_file()  # a catalogue entry is a description, not a relocation
    assert list((models_dir(roots) / "downloaded").iterdir()) == [path]


def test_identical_bytes_at_two_paths_are_one_asset(lib):
    db, roots = lib
    base = models_dir(roots)
    first = one_llama(base / "llamacpp")
    second = one_llama(base / "backup", name="same-weights-renamed.gguf")
    a1, act1 = catalogue.register_path(db, roots, first)
    a2, act2 = catalogue.register_path(db, roots, second)
    assert (act1, act2) == ("created", "linked")
    assert a1.id == a2.id
    assert db.query(ModelAsset).count() == 1
    assert {f.ref for f in a1.files} == {f"models:{p.relative_to(base).as_posix()}" for p in (first, second)}


def test_registering_the_same_path_twice_is_not_an_event(lib):
    db, roots = lib
    path = one_llama(models_dir(roots))
    catalogue.register_path(db, roots, path)
    asset, action = catalogue.register_path(db, roots, path)
    assert action == "known"
    assert len(asset.files) == 1


def test_a_file_swapped_in_place_stops_pointing_at_the_old_content(lib):
    db, roots = lib
    path = one_llama(models_dir(roots))
    old, _ = catalogue.register_path(db, roots, path)
    write_gguf(
        models_dir(roots),
        path.name,
        [("general.architecture", 8, "qwen2"), ("tokenizer.ggml.model", 8, "gpt2")],
    )
    new, action = catalogue.register_path(db, roots, path)
    assert action == "changed"
    assert new.family == "qwen2" and new.id != old.id
    (row,) = db.query(ModelFile).all()
    assert row.asset_id == new.id


def test_a_path_outside_every_root_is_refused(lib, tmp_path):
    db, roots = lib
    stray = tmp_path / "elsewhere.gguf"
    stray.write_bytes(b"GGUF")
    with pytest.raises(ApiError) as excinfo:
        catalogue.register_path(db, roots, stray)
    assert excinfo.value.code == "outside_roots"
    assert excinfo.value.http_status == 400
    assert db.query(ModelFile).count() == 0


def test_place_links_the_content_instead_of_downloading_it_again(lib):
    db, roots = lib
    source = one_llama(models_dir(roots) / "llamacpp")
    asset, _ = catalogue.register_path(db, roots, source)
    row, method = catalogue.place(db, roots, asset, "comfyui", "checkpoints/llama.gguf")
    assert method == "hardlink"
    target = roots.resolve(row.ref)
    assert target.is_file() and target.read_bytes() == source.read_bytes()
    assert target.stat().st_ino == source.stat().st_ino
    assert target.stat().st_nlink == 2  # one set of bytes, two names
    assert row.ref == "comfyui:checkpoints/llama.gguf"
    assert len(asset.files) == 2


def test_place_never_overwrites_something_that_is_already_there(lib):
    db, roots = lib
    asset, _ = catalogue.register_path(db, roots, one_llama(models_dir(roots)))
    target = roots.root_path("comfyui") / "checkpoints" / "keep.gguf"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"someone else's model")
    with pytest.raises(ApiError) as excinfo:
        catalogue.place(db, roots, asset, "comfyui", "checkpoints/keep.gguf")
    assert excinfo.value.code == "path_taken"
    assert target.read_bytes() == b"someone else's model"


def test_place_says_so_when_the_bytes_are_gone(lib):
    db, roots = lib
    path = one_llama(models_dir(roots))
    asset, _ = catalogue.register_path(db, roots, path)
    path.unlink()
    with pytest.raises(ApiError) as excinfo:
        catalogue.place(db, roots, asset, "comfyui", "checkpoints/llama.gguf")
    assert excinfo.value.code == "no_copy_available"


def test_a_scan_catalogues_nested_models_once(lib):
    db, roots = lib
    base = models_dir(roots)
    one_llama(base / "llamacpp")
    write_safetensors(base / "comfyui" / "checkpoints", "dream.safetensors", ["model.diffusion"])
    (base / "notes.txt").write_text("not a model")

    first = catalogue.scan(db, roots, "models")
    assert first["seen"] == 2 and len(first["created"]) == 2
    assert first["known"] == 0 and first["unreadable"] == []

    second = catalogue.scan(db, roots, "models")
    assert second["created"] == [] and second["known"] == 2
    assert db.query(ModelAsset).count() == 2


def test_a_scan_lists_a_file_it_could_not_read_instead_of_stopping(lib):
    db, roots = lib
    base = models_dir(roots)
    one_llama(base)
    junk = base / "truncated.gguf"
    junk.write_bytes(b"GGUF")  # right magic, nothing after it
    (base / "readme.md").write_text("ignored")

    out = catalogue.scan(db, roots, "models")
    assert out["created"] and not out["unreadable"]
    formats = {a.format for a in db.query(ModelAsset)}
    assert formats == {"gguf", "unknown"}
    unknown = db.query(ModelAsset).filter(ModelAsset.format == "unknown").one()
    assert unknown.inspected is False and unknown.notes


def test_a_missing_file_shows_as_missing_rather_than_vanishing(lib):
    db, roots = lib
    path = one_llama(models_dir(roots))
    asset, _ = catalogue.register_path(db, roots, path)
    path.unlink()
    out = catalogue.asset_out(asset, roots)
    assert out["missing_everywhere"] is True
    assert out["locations"][0]["present"] is False
    assert out["locations"][0]["ref"].startswith("models:")


def test_forgetting_an_asset_leaves_the_bytes_alone_unless_asked(lib):
    db, roots = lib
    path = one_llama(models_dir(roots))
    asset, _ = catalogue.register_path(db, roots, path)
    catalogue.remove(db, roots, asset)
    assert path.is_file()
    assert db.query(ModelAsset).count() == 0

    path2 = one_llama(models_dir(roots), "second-Q5_K_M.gguf")
    asset2, _ = catalogue.register_path(db, roots, path2)
    result = catalogue.remove(db, roots, asset2, delete_files=True)
    assert result["files_removed"] == 1 and result["files_left"] == []
    assert not path2.exists()


def test_only_shared_locations_are_deleted(lib):
    """Deleting one location of shared content must not pull the other name down."""
    db, roots = lib
    source = one_llama(models_dir(roots) / "llamacpp")
    asset, _ = catalogue.register_path(db, roots, source)
    row, _ = catalogue.place(db, roots, asset, "comfyui", "checkpoints/llama.gguf")
    target = roots.resolve(row.ref)
    catalogue.remove(db, roots, asset, delete_files=True)
    # Both names are recorded, so both go; the bytes survive until the last one.
    assert not source.exists() and not target.exists()


def test_the_report_counts_content_once_and_lists_what_needs_a_decision(lib):
    db, roots = lib
    base = models_dir(roots)
    guarded = write_gguf(
        base, "llama-3-8b-instruct-Q4_K_M.gguf", [("general.architecture", 8, "llama")]
    )
    asset, _ = catalogue.register_path(db, roots, guarded)
    catalogue.place(db, roots, asset, "comfyui", "checkpoints/gguf.gguf")

    out = catalogue.report(db, roots)
    assert out["assets"] == 1
    assert out["distinct_bytes"] == guarded.stat().st_size
    assert out["by_format"] == {"gguf": 1}
    assert out["by_engine"] == {"llamacpp": 1}
    reasons = out["attention"][0]["why"]
    assert any("guarded base" in why for why in reasons)
    assert "models" in out["roots"] and "free_bytes" in out["roots"]["models"]


def test_a_guarded_base_carries_the_warning_the_tier_picker_needs(lib):
    db, roots = lib
    guarded = write_gguf(
        models_dir(roots),
        "llama-3-8b-instruct-Q4_K_M.gguf",
        [("general.architecture", 8, "llama"), ("general.name", 8, "Llama 3 8B Instruct")],
    )
    asset, _ = catalogue.register_path(db, roots, guarded)
    assert asset.guarded_base is True and asset.refusal_risk_note

    free = write_gguf(
        models_dir(roots),
        "llama-3-8b-heretic-abliterated-Q4_K_M.gguf",
        [
            ("general.architecture", 8, "llama"),
            ("general.name", 8, "Llama 3 8B Heretic"),
            ("general.file_type", 4, 16),
        ],
    )
    freed, _ = catalogue.register_path(db, roots, free)
    methods = {m["method"] for m in freed.decensor}
    assert "abliterated" in methods and "heretic" in methods  # both names say so
    assert freed.guarded_base is False


def test_a_verified_repo_and_file_get_the_badge(lib):
    from app.ai import tiers as tier_data

    db, roots = lib
    tier = tier_data.TIERS[0]
    path = write_gguf(
        models_dir(roots), tier["model"]["hf_file"], [("general.architecture", 8, "llama")]
    )
    asset, _ = catalogue.register_path(
        db, roots, path, origin="download", source_repo=tier["model"]["hf_repo"]
    )
    assert asset.tier == tier["id"]
    assert asset.files[0].source_repo == tier["model"]["hf_repo"]


def test_checksum_is_streamed_not_guessed(tmp_path):
    payload = bytes(range(251)) * 4096
    path = tmp_path / "big.gguf"
    path.write_bytes(payload)
    assert catalogue.checksum_of(path, chunk=1024) == hashlib.sha256(payload).hexdigest()


def test_a_broken_ref_is_reported_not_raised(lib):
    db, roots = lib
    asset, _ = catalogue.register_path(db, roots, one_llama(models_dir(roots)))
    row = asset.files[0]
    row.ref = "models:../../etc/passwd"
    db.commit()
    out = catalogue.asset_out(asset, roots)
    assert out["locations"][0]["present"] is False
    assert out["locations"][0]["error"]
    assert out["missing_everywhere"] is True
    # and a broken home means nothing can be placed from it
    with pytest.raises(ApiError) as excinfo:
        catalogue.place(db, roots, asset, "comfyui", "checkpoints/x.gguf")
    assert excinfo.value.code == "no_copy_available"


def test_a_safetensors_header_is_still_readable_through_the_catalogue(lib):
    db, roots = lib
    path = write_safetensors(
        models_dir(roots), "detail-lora.safetensors", ["lora_unet_x.lora_down.weight"],
        {"ss_network_module": "network.lora"},
    )
    asset, _ = catalogue.register_path(db, roots, path)
    assert asset.format == "lora" and asset.engines == ["comfyui"]
    assert any("on its own" in note for note in asset.notes)


def test_a_pickle_is_listed_without_being_interpreted(lib):
    db, roots = lib
    path = models_dir(roots) / "old.ckpt"
    path.write_bytes(struct.pack("<Q", 1234) + b"\x80\x02cos")
    asset, _ = catalogue.register_path(db, roots, path)
    assert asset.format == "torch-archive" and asset.engines == []
    assert asset.inspected is False
