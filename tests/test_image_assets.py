"""Picture assets: the engine's folders, told next to the library's records.

The engine double here builds its combo boxes out of what is actually in the
ComfyUI folders, the way ComfyUI does. That makes the interesting cases — a file
in the wrong root, a subfolder, a file nobody catalogued, an engine that is
switched off — ordinary fixtures rather than hand-written assertions about a
dict nobody will ever send.
"""

from __future__ import annotations

import pytest

from app.images import assets
from app.library import catalogue
from app.runtime.comfyui import ComfyError
from tests import helpers

CKPT_KEYS = ["model.diffusion_model.input_blocks.0.weight"]
LORA_KEYS = ["lora_down.weight", "lora_up.weight"]
VAE_KEYS = ["vae.decoder.conv_in.weight"]
CN_KEYS = ["control_model.body.0.weight"]


class FolderEngine:
    """A ComfyUI that reports its folders, or refuses to say anything."""

    NODES = {
        "checkpoint": ("CheckpointLoaderSimple", "ckpt_name"),
        "lora": ("LoraLoader", "lora_name"),
        "vae": ("VAELoader", "vae_name"),
        "controlnet": ("ControlNetLoader", "control_net_name"),
    }

    def __init__(self, roots, *, kinds=("checkpoint", "lora", "vae"), offline=None, blind_to_new=False):
        self.roots = roots
        self.kinds = list(kinds)
        self.offline = offline
        self.blind_to_new = blind_to_new
        self._snapshot: dict[str, list[str]] | None = None
        self.refreshes = 0
        self._snapshot = (
            {k: self.listing(assets.KINDS[k]["folder"]) for k in self.kinds}
            if blind_to_new
            else None
        )

    def listing(self, folder: str) -> list[str]:
        base = self.roots.root_path("comfyui") / folder
        if not base.exists():
            return []
        return sorted(
            str(p.relative_to(base)) for p in base.rglob("*") if p.is_file()
        )

    def client(self):
        return self  # the endpoints ask an engine for a client; this is one

    def shutdown(self):
        pass

    def object_info(self, *, refresh: bool = False):
        self.refreshes += 1 if refresh else 0
        if self.offline:
            raise ComfyError("engine_unreachable", self.offline)
            # blind_to_new: the snapshot was taken at construction,
            # as a ComfyUI that read its folders at startup would have
        source = self._snapshot if self.blind_to_new else None
        info = {}
        for kind in self.kinds:
            node, field = self.NODES[kind]
            names = source[kind] if source else self.listing(assets.KINDS[kind]["folder"])
            info[node] = {"input": {"required": {field: [names]}}}
        return info


@pytest.fixture()
def env(bootstrapped_client):
    """A bootstrapped server with roots, a session, and files to argue about."""
    app = bootstrapped_client.app
    roots = app.state.storage_roots
    db = app.state.session_factory()
    yield bootstrapped_client, db, roots
    db.close()


def put(db, roots, root: str, rel: str, *, keys=None, name=None) -> catalogue.ModelAsset:
    """Write a real header into a root and catalogue it, as a scan would."""
    path = roots.root_path(root) / rel
    if path.suffix == ".ckpt":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\x80\x02cos")
    else:
        helpers.write_safetensors(path.parent, path.name, keys or CKPT_KEYS)
    asset, _ = catalogue.register_path(db, roots, path)
    db.commit()
    return asset


def kind_row(overview, kind):
    return next(k for k in overview["kinds"] if k["kind"] == kind)


# -- the two lists -----------------------------------------------------------


def test_the_engine_answers_for_each_kind_in_its_own_words(env):
    _, db, roots = env
    put(db, roots, "comfyui", "models/checkpoints/v1-5-pruned.safetensors", keys=CKPT_KEYS)
    put(db, roots, "comfyui", "models/loras/styles/anime.safetensors", keys=LORA_KEYS)
    engine = FolderEngine(roots)

    overview = assets.overview(db, roots, engine)
    assert overview["connected"] is True
    ckpt = kind_row(overview, "checkpoint")
    assert ckpt["visible"] == ["v1-5-pruned.safetensors"]
    assert ckpt["read_from"] == "CheckpointLoaderSimple"
    lora = kind_row(overview, "lora")
    assert lora["visible"] == ["styles/anime.safetensors"]
    assert lora["visible_count"] == 1


def test_a_kind_with_no_loader_we_know_says_so_instead_of_claiming_an_empty_folder(env):
    _, db, roots = env
    engine = FolderEngine(roots, kinds=("checkpoint",))
    engine.object_info = lambda **kw: {"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["a.safetensors"]]}}}}  # type: ignore[method-assign]

    overview = assets.overview(db, roots, engine)
    cn = kind_row(overview, "controlnet")
    assert cn["visible"] == []
    assert cn["read_from"] is None  # nothing answered for this kind
    assert cn["note"]


def test_a_checkpoint_in_the_library_but_not_in_the_engine_folder_is_said_so(env):
    _, db, roots = env
    asset = put(db, roots, "models", "checkpoints/v1-5.safetensors", keys=CKPT_KEYS)
    engine = FolderEngine(roots)

    row = kind_row(assets.overview(db, roots, engine), "checkpoint")
    held = row["held"][0]
    assert held["id"] == asset.id
    assert held["in_engine_folder"] is False
    assert held["visible"] is False
    assert held["linkable"] is True  # the one action that fixes it


def test_an_adapter_in_the_wrong_folder_comes_with_the_warning_that_it_is_an_adapter(env):
    _, db, roots = env
    put(db, roots, "models", "loras/anime.safetensors", keys=LORA_KEYS)
    row = kind_row(assets.overview(db, roots, FolderEngine(roots)), "lora")
    assert "adapter" in row["note"]
    assert row["held"][0]["linkable"] is True


def test_a_subfolder_is_matched_by_name_and_not_called_invisible(env):
    """ComfyUI lists `styles/anime.safetensors`; a folder of its own is normal."""
    _, db, roots = env
    put(db, roots, "comfyui", "models/loras/anime.safetensors", keys=LORA_KEYS)
    engine = FolderEngine(roots)
    real = engine.object_info

    def listing(**kw):
        info = real(**kw)
        info["LoraLoader"]["input"]["required"]["lora_name"] = [["styles/anime.safetensors"]]
        return info

    engine.object_info = listing  # type: ignore[method-assign]
    row = kind_row(assets.overview(db, roots, engine), "lora")
    assert row["visible"] == ["styles/anime.safetensors"]
    assert row["held"][0]["visible"] is True
    assert row["uncatalogued"] == []


def test_a_file_the_engine_draws_with_that_nobody_recorded_is_named(env):
    _, db, roots = env
    stray = roots.root_path("comfyui") / "models/checkpoints/borrowed.safetensors"
    stray.parent.mkdir(parents=True, exist_ok=True)
    stray.write_bytes(b"not catalogued")

    row = kind_row(assets.overview(db, roots, FolderEngine(roots)), "checkpoint")
    assert row["visible"] == ["borrowed.safetensors"]
    assert row["uncatalogued"] == ["borrowed.safetensors"]
    assert row["held"] == []


def test_a_switched_off_engine_still_gets_the_library_side(env):
    """The reason the next render will fail is worth reading while it is off."""
    _, db, roots = env
    put(db, roots, "models", "loras/anime.safetensors", keys=LORA_KEYS)
    engine = FolderEngine(roots, offline="nothing is listening on 127.0.0.1:8188")

    overview = assets.overview(db, roots, engine)
    assert overview["connected"] is False
    assert "nothing is listening" in overview["error"]
    row = kind_row(overview, "lora")
    assert row["visible"] == []
    assert row["held"][0]["linkable"] is True  # still true, still fixable


def test_a_pickle_is_listed_as_a_pickle_and_never_offered_as_a_checkpoint(env):
    _, db, roots = env
    put(db, roots, "comfyui", "models/checkpoints/old-school.ckpt")
    overview = assets.overview(db, roots, FolderEngine(roots))
    assert [item["display_name"] for item in overview["unpickable"]] == ["old-school"]
    assert kind_row(overview, "checkpoint")["held"] == []


# -- the actions -------------------------------------------------------------


def test_linking_hardlinks_the_bytes_into_the_folder_the_engine_reads(env):
    _, db, roots = env
    asset = put(db, roots, "models", "checkpoints/v1-5.safetensors", keys=CKPT_KEYS)
    engine = FolderEngine(roots)

    result = assets.link(db, roots, engine, asset.id, "checkpoint")
    assert result["method"] == "hardlink"
    assert result["linked"] == "comfyui:models/checkpoints/v1-5.safetensors"
    dest = roots.root_path("comfyui") / "models/checkpoints/v1-5.safetensors"
    assert dest.is_file()
    assert dest.stat().st_ino == (roots.root_path("models") / "checkpoints/v1-5.safetensors").stat().st_ino
    assert result["visible"] is True  # the engine was asked again, not assumed
    row = kind_row(assets.overview(db, roots, engine), "checkpoint")
    assert row["held"][0]["in_engine_folder"] is True
    assert row["held"][0]["visible"] is True


def test_linking_asks_the_engine_and_repeats_what_it_heard(env):
    """A folder ComfyUI read at startup needs its restart; the page says that."""
    _, db, roots = env
    asset = put(db, roots, "models", "checkpoints/v1-5.safetensors", keys=CKPT_KEYS)
    engine = FolderEngine(roots, blind_to_new=True)

    result = assets.link(db, roots, engine, asset.id, "checkpoint")
    assert result["visible"] is False
    assert "restart" in result["note"]
    assert engine.refreshes >= 1


def test_linking_refuses_to_overwrite_what_is_already_there(env):
    _, db, roots = env
    asset = put(db, roots, "models", "checkpoints/v1-5.safetensors", keys=CKPT_KEYS)
    (roots.root_path("comfyui") / "models/checkpoints").mkdir(parents=True, exist_ok=True)
    (roots.root_path("comfyui") / "models/checkpoints/v1-5.safetensors").write_bytes(b"mine")

    with pytest.raises(Exception) as exc:
        assets.link(db, roots, FolderEngine(roots), asset.id, "checkpoint")
    assert getattr(exc.value, "code", None) == "path_taken"
    assert (roots.root_path("comfyui") / "models/checkpoints/v1-5.safetensors").read_bytes() == b"mine"


def test_an_unknown_kind_is_refused_by_name():
    with pytest.raises(Exception) as exc:
        assets.folder_for("upscaler")
    assert exc.value.code == "unknown_asset_kind"
    assert "checkpoint" in exc.value.message


# -- the API -----------------------------------------------------------------


def test_the_page_asks_for_both_lists_once(bootstrapped_client):
    client = bootstrapped_client
    roots = client.app.state.storage_roots
    client.app.state.comfy = FolderEngine(roots)
    res = client.get("/api/v1/images/assets")
    assert res.status_code == 200, res.text
    body = res.json()
    assert [k["kind"] for k in body["kinds"]] == ["checkpoint", "lora", "vae", "controlnet"]
    assert body["engine_root"] == "comfyui"
    assert all(k["folder"].startswith("models/") for k in body["kinds"])


def test_the_page_opens_with_the_engine_offline(bootstrapped_client):
    client = bootstrapped_client
    client.app.state.comfy = FolderEngine(
        client.app.state.storage_roots, offline="nothing is listening"
    )
    res = client.get("/api/v1/images/assets")
    assert res.status_code == 200, res.text
    assert res.json()["connected"] is False
    assert res.json()["error"]


def test_a_fetched_lora_lands_in_the_loras_folder(bootstrapped_client):
    client = bootstrapped_client
    client.app.state.comfy = FolderEngine(client.app.state.storage_roots)
    seen = {}

    class StubFetch:
        def start(self, **kw):
            seen.update(kw)

            class J:
                def as_dict(self):
                    return {"id": "job-1", "status": "running"}

            return J()

    client.app.state.fetch_jobs = StubFetch()
    res = client.post(
        "/api/v1/images/assets/fetch",
        json={"kind": "lora", "repo": "person/anime-style", "file": "style.safetensors"},
    )
    assert res.status_code == 202, res.text
    assert seen["root"] == "comfyui"
    assert seen["path"] == "models/loras"
    assert res.json()["path"] == "models/loras"


def test_the_api_refuses_a_kind_it_cannot_place(bootstrapped_client):
    client = bootstrapped_client
    res = client.post(
        "/api/v1/images/assets/fetch",
        json={"kind": "upscaler", "repo": "person/thing", "file": "x.safetensors"},
    )
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "unknown_asset_kind"


def test_a_player_does_not_decide_what_the_engine_loads(player_client):
    res = player_client.get("/api/v1/images/assets")
    assert res.status_code == 403
    res = player_client.post(
        "/api/v1/images/assets/fetch",
        json={"kind": "lora", "repo": "person/anime-style", "file": "style.safetensors"},
    )
    assert res.status_code == 403
