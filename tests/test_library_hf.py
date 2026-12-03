"""Hugging Face browse, download and verify — with no internet involved.

Three promises are worth testing here rather than trusting. The page must be
honest when Hugging Face says no (a gated repo is not a server bug), a download
must not start when it cannot finish (space, or an untracked file in the way),
and bytes already on this machine must never be fetched a second time — the
last one is checked by counting requests to the file server, not by reading the
job's own claim.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from helpers import gguf_bytes

REPO = "TestOrg/StoryModel-GGUF"
FILE = "storymodel-q4_k_m.gguf"
JOB = f"{REPO}@main:{FILE}"

DONE = ("complete", "linked", "already", "failed", "cancelled")


def payload(extra: int = 0, name: str = "Story Model") -> bytes:
    head = gguf_bytes(
        [
            ("general.architecture", 8, "llama"),
            ("general.name", 8, name),
            ("general.file_type", 4, 16),
        ]
    )
    return head + b"\xAB" * extra


CARD: dict = {
    "id": REPO,
    "gated": False,
    "downloads": 4100,
    "likes": 90,
    "pipeline_tag": "text-generation",
    "tags": ["gguf", "llama", "license:llama3", "base_model:TestOrg/StoryModel"],
    "cardData": {"license": ["llama3"], "base_model": "TestOrg/StoryModel"},
}

README = """---
license: llama3
base_model: TestOrg/StoryModel
---
# Story Model

![banner](img/banner.png)

Story Model is a story-tuned checkpoint merged for long roleplay, and it keeps
character voices across a full 8k context window.

| quant | size |
|---|---|
| q4_k_m | 4 GB |
"""


class FakeHf:
    """The parts of huggingface.co these tests need, on a counter."""

    def __init__(self, body: bytes, *, sha: str | None = None, chunk: int = 4096, delay: float = 0.0):
        self.body = body
        self.sha = sha if sha is not None else hashlib.sha256(body).hexdigest()
        self.chunk = chunk
        self.delay = delay
        self.gated = False
        self.unreachable = False
        self.missing_repo = False
        self.download_hits = 0
        self.headers_seen: list[dict[str, str]] = []
        self.queries: list[str] = []
        # When set, this is the only token the fake accepts: every request
        # without it is answered the way a gated repo answers a stranger.
        self.token: str | None = None
        self.no_readme = False
        self.resolve_forbidden = False
        self.card: dict = dict(CARD)
        self.readme = README
        # Which authorisation each kind of request actually carried, by label.
        self.auth: dict[str, str | None] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _label(path: str) -> str:
        if path == "/api/models":
            return "search"
        if "/tree/" in path:
            return "tree"
        if "/resolve/" in path:
            return "download"
        if "/raw/" in path:
            return "readme"
        if path.startswith("/api/models/"):
            return "card"
        return path

    def _welcome(self, request: httpx.Request) -> httpx.Response | None:
        """401/403 for a gated fake that was not shown the token it expects."""
        label = self._label(request.url.path)
        auth = request.headers.get("authorization")
        with self._lock:
            self.auth[label] = auth
        if not self.token or auth == f"Bearer {self.token}":
            return None
        return httpx.Response(
            403 if label in ("download", "readme") else 401,
            json={"error": "gated: token required"},
        )

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        with self._lock:
            self.queries.append(str(request.url))
        if self.unreachable:
            raise httpx.ConnectError("no route to host", request=request)
        refused = self._welcome(request)
        if refused is not None:
            return refused
        if path == "/api/models":
            if self.gated:
                return httpx.Response(401, json={"error": "accept the terms first"})
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "SmallOrg/Quiet-GGUF",
                        "downloads": 12,
                        "likes": 1,
                        "tags": ["gguf"],
                        "lastModified": "2026-01-02T00:00:00Z",
                    },
                    {
                        "id": REPO,
                        "downloads": 4100,
                        "likes": 90,
                        "pipeline_tag": "text-generation",
                        "tags": ["gguf", "llama"],
                        "lastModified": "2026-05-01T00:00:00Z",
                    },
                    {"id": "not-a-repo", "downloads": 99999},
                ],
            )
        if path.startswith("/api/models/") and path.endswith("/tree/main"):
            if self.missing_repo:
                return httpx.Response(404, json={"error": "404"})
            return httpx.Response(
                200,
                json=[
                    {"type": "file", "path": "README.md", "size": 12},
                    {
                        "type": "file",
                        "path": FILE,
                        "size": len(self.body),
                        "lfs": {"oid": self.sha, "size": len(self.body)},
                    },
                    {"type": "directory", "path": "figures"},
                ],
            )
        if path.startswith(f"/{REPO}/raw/"):
            if self.no_readme:
                return httpx.Response(404, text="Not Found")
            return httpx.Response(200, text=self.readme)
        if path == f"/api/models/{REPO}":
            return httpx.Response(200, json=self.card)
        if "/resolve/" in path:
            self.download_hits += 1
            if self.resolve_forbidden:
                return httpx.Response(403, json={"error": "403 Forbidden"})
            self.headers_seen.append(dict(request.headers))
            start = 0
            range_header = request.headers.get("range")
            if range_header and range_header.startswith("bytes="):
                start = int(range_header[6:].split("-")[0])
            body = self.body[start:]
            if not self.delay:
                return httpx.Response(
                    206 if start else 200,
                    headers={"content-length": str(len(body))},
                    content=body,
                )

            def stream():
                for offset in range(0, len(body), self.chunk):
                    time.sleep(self.delay)
                    yield body[offset : offset + self.chunk]

            return httpx.Response(
                206 if start else 200,
                headers={"content-length": str(len(body))},
                content=stream(),
            )
        return httpx.Response(404, json={"error": f"unhandled {path}"})


@pytest.fixture()
def admin(bootstrapped_client):
    return bootstrapped_client


def h(c):
    token = getattr(c, "token", None) or c.admin_token
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def hf(admin):
    def install(fake: FakeHf) -> FakeHf:
        admin.app.state.hf_client = httpx.Client(
            transport=httpx.MockTransport(fake.handler), follow_redirects=True, timeout=10.0
        )
        return fake

    yield install


def get(c, url):
    res = c.get(url, headers=h(c))
    assert res.status_code == 200, res.text
    return res.json()


def wait_job(c, job_id=JOB, *, want=DONE, timeout=6.0):
    deadline = time.time() + timeout
    seen = {}
    while time.time() < deadline:
        seen = {j["id"]: j for j in get(c, "/api/v1/library/jobs")["jobs"]}
        job = seen.get(job_id)
        if job and job["status"] in want:
            return job
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} never reached {want}: {seen}")


def fetch(c, *, root="models", path=None, repo=REPO, file=FILE):
    body = {"repo": repo, "file": file, "root": root}
    if path:
        body["path"] = path
    return c.post("/api/v1/library/fetch", headers=h(c), json=body)


# -- reading upstream -------------------------------------------------------


def test_search_answers_in_the_order_an_admin_reads_it(admin, hf):
    fake = hf(FakeHf(payload()))
    results = get(admin, "/api/v1/library/hf/search?q=story")["results"]
    assert [r["repo"] for r in results] == [REPO, "SmallOrg/Quiet-GGUF"]  # by downloads
    top = results[0]
    assert top["author"] == "TestOrg" and top["downloads"] == 4100 and top["task"] == "text-generation"
    assert top["url"] == f"https://huggingface.co/{REPO}"
    assert "not-a-repo" not in "".join(r["repo"] for r in results)  # a repo id has one slash
    assert "filter=gguf" in fake.queries[0]
    get(admin, "/api/v1/library/hf/search?q=story&gguf_only=false")
    assert "filter=" not in fake.queries[1]


def test_a_gated_repo_is_reported_as_gated_not_as_a_broken_server(admin, hf):
    hf(FakeHf(payload())).gated = True
    res = admin.get("/api/v1/library/hf/search?q=story", headers=h(admin))
    assert res.status_code == 403
    assert res.json()["error"]["code"] == "hf_gated"


def test_hugging_face_being_unreachable_is_an_answer(admin, hf):
    hf(FakeHf(payload())).unreachable = True
    res = admin.get("/api/v1/library/hf/search?q=story", headers=h(admin))
    assert res.status_code == 502
    assert "Cannot reach" in res.json()["error"]["message"]


def test_the_file_list_separates_weights_from_the_readme(admin, hf):
    hf(FakeHf(payload()))
    listing = get(admin, f"/api/v1/library/hf/files?repo={REPO}")
    by_name = {f["file"]: f for f in listing["files"]}
    assert by_name[FILE]["bytes"] == len(payload())
    assert by_name[FILE]["sha256"] == hashlib.sha256(payload()).hexdigest()
    assert by_name[FILE]["model_file"] is True
    assert by_name["README.md"]["model_file"] is False
    assert "figures" not in by_name  # directories are not things to download
    assert listing["files"][0]["file"] == FILE  # biggest first


def test_a_repo_that_is_not_there_says_so(admin, hf):
    hf(FakeHf(payload())).missing_repo = True
    res = admin.get("/api/v1/library/hf/files?repo=Missing/Nope", headers=h(admin))
    assert res.status_code == 404
    assert res.json()["error"]["code"] == "hf_not_found"


# -- bringing bytes home ----------------------------------------------------


def test_a_download_lands_in_the_root_and_in_the_catalogue(admin, hf):
    hf(FakeHf(payload()))
    res = fetch(admin)
    assert res.status_code == 202, res.text
    job = wait_job(admin)
    assert job["status"] == "complete" and job["method"] == "download", job
    dest = admin.app.state.storage_roots.resolve(f"models:{FILE}")
    assert dest.read_bytes() == payload()
    asset = get(admin, f"/api/v1/library/assets/{job['asset_id']}")["asset"]
    assert asset["format"] == "gguf" and asset["quant"] == "q4_k_m"  # name beats header
    assert asset["locations"][0]["origin"] == "download"
    assert asset["locations"][0]["source_repo"] == REPO


def test_bytes_we_already_have_are_linked_rather_than_fetched_again(admin, hf):
    fake = hf(FakeHf(payload()))
    assert fetch(admin).status_code == 202
    assert wait_job(admin, want=("complete",))["status"] == "complete"
    assert fake.download_hits == 1

    assert fetch(admin).status_code == 202
    second = wait_job(admin, want=("complete", "linked", "already"))
    # Same job id finishes instantly the second time; the counter is what proves
    # no second transfer happened behind the claim.
    assert fake.download_hits == 1
    assert second["status"] == "already" and second["method"] == "catalogued"


def test_the_same_content_at_another_path_needs_no_download_at_all(admin, hf):
    fake = hf(FakeHf(payload()))
    assert fetch(admin).status_code == 202
    wait_job(admin, want=("complete",))
    assert fake.download_hits == 1
    res = fetch(admin, root="comfyui", path="story-linked.gguf")
    assert res.status_code == 202, res.text
    job = res.json()["job"]
    assert job["status"] == "linked" and job["method"] == "hardlink", job
    assert fake.download_hits == 1
    linked = admin.app.state.storage_roots.resolve("comfyui:story-linked.gguf")
    assert linked.stat().st_nlink == 2
    asset = get(admin, f"/api/v1/library/assets/{job['asset_id']}")["asset"]
    assert {loc["ref"] for loc in asset["locations"]} == {f"models:{FILE}", "comfyui:story-linked.gguf"}
    # The new location says where it came from, so a report can still tell a
    # download apart from a file the admin moved in by hand.
    by_ref = {loc["ref"]: loc for loc in asset["locations"]}
    assert by_ref["comfyui:story-linked.gguf"]["origin"] == "download"
    assert by_ref["comfyui:story-linked.gguf"]["source_repo"] == REPO


def test_bytes_that_are_not_what_hugging_face_claimed_are_not_kept(admin, hf):
    hf(FakeHf(payload(), sha="0" * 64))
    assert fetch(admin).status_code == 202
    job = wait_job(admin)
    assert job["status"] == "failed"
    assert "checksum_mismatch" in job["error"] or "hashed to" in job["error"]
    assert not admin.app.state.storage_roots.resolve(f"models:{FILE}").exists()
    assert get(admin, "/api/v1/library/assets")["assets"] == []


def test_no_room_means_no_job_and_a_number(admin, hf, monkeypatch):
    hf(FakeHf(payload()))
    from app.library import fetch as fetch_module

    monkeypatch.setattr(fetch_module, "disk_free_bytes", lambda path: 10)
    res = fetch(admin)
    assert res.status_code == 409
    body = res.json()["error"]
    assert body["code"] == "insufficient_disk"
    assert "GB" in body["message"]
    assert get(admin, "/api/v1/library/jobs")["jobs"] == []


def test_a_file_we_never_catalogued_is_not_overwritten(admin, hf):
    hf(FakeHf(payload()))
    dest = admin.app.state.storage_roots.resolve(f"models:{FILE}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"someone else's file")
    res = fetch(admin)
    assert res.status_code == 409
    assert res.json()["error"]["code"] == "path_taken"
    assert dest.read_bytes() == b"someone else's file"


def test_a_path_outside_the_root_never_reaches_the_network(admin, hf):
    fake = hf(FakeHf(payload()))
    res = fetch(admin, path="../../escape.gguf")
    assert res.status_code == 400
    assert get(admin, "/api/v1/library/jobs")["jobs"] == []
    assert fake.download_hits == 0


def test_a_cancelled_download_keeps_the_part_and_the_retry_resumes_it(admin, hf):
    body = payload(extra=120_000)
    fake = hf(FakeHf(body, chunk=20_000, delay=0.02))
    assert fetch(admin).status_code == 202
    time.sleep(0.05)
    res = admin.delete(f"/api/v1/library/jobs/{JOB}", headers=h(admin))
    assert res.status_code == 200, res.text
    job = wait_job(admin, want=("cancelled", "failed"))
    assert job["status"] == "cancelled", job
    part = admin.app.state.storage_roots.resolve(f"models:{FILE}").with_suffix(".gguf.part")
    assert part.exists()  # the work in progress is nobody to throw away
    assert "resumes it" in job["error"]
    assert fake.download_hits == 1


def test_an_interrupted_part_is_resumed_not_restarted(admin, hf):
    body = payload(extra=60_000)
    fake = hf(FakeHf(body))
    dest = admin.app.state.storage_roots.resolve(f"models:{FILE}")
    part = dest.with_suffix(dest.suffix + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_bytes(body[:20_000])

    assert fetch(admin).status_code == 202
    assert wait_job(admin, want=("complete",))["status"] == "complete"
    assert dest.read_bytes() == body
    assert fake.headers_seen[0].get("range") == "bytes=20000-"
    assert not part.exists()


def test_two_requests_for_one_file_start_one_download(admin, hf):
    body = payload(extra=120_000)
    fake = hf(FakeHf(body, chunk=20_000, delay=0.02))
    first = fetch(admin).json()["job"]["id"]
    second = fetch(admin).json()["job"]["id"]
    assert first == second
    wait_job(admin, want=("complete",))
    assert fake.download_hits == 1


def test_a_player_cannot_browse_or_fetch(admin, hf):
    hf(FakeHf(payload()))
    admin.post(
        "/api/v1/users",
        headers=h(admin),
        json={"username": "hfplayer", "password": "passw0rld2", "role": "player"},
    )
    with TestClient(admin.app) as player:
        login = player.post(
            "/api/v1/auth/login",
            json={"username": "hfplayer", "password": "passw0rld2", "issue_token": True},
        )
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        assert player.get("/api/v1/library/hf/search?q=story", headers=headers).status_code == 403
        assert player.post("/api/v1/library/fetch", headers=headers, json={"repo": REPO, "file": FILE}).status_code == 403
        assert player.get("/api/v1/library/jobs", headers=headers).status_code == 403


# -- the token: kept encrypted, sent when set, never handed back -------------

TOKEN = "hf_" + "t" * 30


def set_token(c, value: str = TOKEN):
    return c.put("/api/v1/library/hf/token", headers=h(c), json={"token": value})


def token_state(c) -> dict:
    return get(c, "/api/v1/library/hf/token")


def test_token_status_says_whether_one_is_saved_and_never_shows_it(admin, hf):
    """The page has to know "saved" from "add one", and that is all it may know."""
    c = admin
    hf(FakeHf(payload()))
    assert token_state(c) == {"configured": False}
    res = set_token(c)
    assert res.status_code == 200, res.text
    assert token_state(c) == {"configured": True}
    assert TOKEN not in res.text


def test_the_stored_token_is_encrypted_on_disk(admin, hf):
    c = admin
    hf(FakeHf(payload()))
    set_token(c)
    raw = (c.app.state.settings.home / "secrets.json").read_text()
    assert TOKEN not in raw
    # The store is the only thing allowed to turn it back into a token.
    assert c.app.state.secret_store.get("huggingface.token") == TOKEN


def test_a_token_with_a_space_in_it_is_not_a_token(admin, hf):
    c = admin
    hf(FakeHf(payload()))
    res = set_token(c, "  hf_abc def  ")
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "invalid_token"
    assert token_state(c) == {"configured": False}


def test_deleting_the_token_stops_sending_it(admin, hf):
    fake = hf(FakeHf(payload()))
    c = admin
    set_token(c)
    get(c, "/api/v1/library/hf/search?q=story")
    assert fake.auth["search"] == f"Bearer {TOKEN}"
    assert c.delete("/api/v1/library/hf/token", headers=h(c)).status_code == 200
    assert token_state(c) == {"configured": False}
    get(c, "/api/v1/library/hf/search?q=story")
    assert fake.auth["search"] is None


def test_a_gated_repo_opens_for_a_token_and_says_what_is_missing_without_one(admin, hf):
    fake = hf(FakeHf(payload()))
    fake.token = TOKEN
    c = admin
    res = c.get("/api/v1/library/hf/search?q=story", headers=h(c))
    assert res.status_code == 403
    assert res.json()["error"]["code"] == "hf_gated"
    assert "token" in res.json()["error"]["message"]
    set_token(c)
    assert get(c, "/api/v1/library/hf/search?q=story")["results"]


def test_a_gated_file_blames_the_account_not_the_server(admin, hf):
    """403 on the bytes is a terms problem, not a 502 to retry all afternoon."""
    fake = hf(FakeHf(payload()))
    c = admin
    set_token(c)
    fake.resolve_forbidden = True
    assert fetch(c).status_code == 202
    job = wait_job(c)
    assert job["status"] == "failed"
    assert "accept the terms" in job["error"]
    # Coded, so the page offers a token instead of a retry.
    assert job["error_code"] == "hf_gated"


def test_a_download_job_never_carries_the_token(admin, hf):
    """The job dict is what the browser polls; a token in it is a leaked token."""
    fake = hf(FakeHf(payload()))
    c = admin
    set_token(c)
    assert fetch(c).status_code == 202
    job = wait_job(c)
    assert job["status"] == "complete", job
    assert fake.auth["tree"] == f"Bearer {TOKEN}"
    assert fake.auth["download"] == f"Bearer {TOKEN}"
    assert TOKEN not in json.dumps(get(c, "/api/v1/library/jobs"))


# -- the model card: what the repo says about itself, before the bytes -------


def test_reading_a_gated_repo_s_card_needs_the_token_too(admin, hf):
    """A gate is a gate on the page as well as on the weights."""
    fake = hf(FakeHf(payload()))
    fake.token = TOKEN
    c = admin
    res = c.get(f"/api/v1/library/hf/card?repo={REPO}", headers=h(c))
    assert res.status_code == 403
    assert res.json()["error"]["code"] == "hf_gated"
    res = c.get(f"/api/v1/library/hf/files?repo={REPO}", headers=h(c))
    assert res.status_code == 403
    set_token(c)
    assert get(c, f"/api/v1/library/hf/card?repo={REPO}")["licences"] == ["llama3"]
    assert get(c, f"/api/v1/library/hf/files?repo={REPO}")["files"]
    assert fake.auth["card"] == f"Bearer {TOKEN}"
    assert fake.auth["readme"] == f"Bearer {TOKEN}"


def test_the_card_carries_the_licence_the_uploader_claimed(admin, hf):
    fake = hf(FakeHf(payload()))
    c = admin
    card = get(c, f"/api/v1/library/hf/card?repo={REPO}")
    assert card["licences"] == ["llama3"]
    assert card["licence_note"] is None
    assert card["url"] == f"https://huggingface.co/{REPO}"
    # An open repo needs no token to read its own page.
    assert fake.auth["card"] is None
    assert fake.auth["readme"] is None


def test_the_summary_is_prose_not_badges(admin, hf):
    hf(FakeHf(payload()))
    card = get(admin, f"/api/v1/library/hf/card?repo={REPO}")
    assert card["summary"].startswith("Story Model is a story-tuned checkpoint")
    assert "banner" not in card["summary"]
    assert "|" not in card["summary"]


def test_a_card_that_names_no_licence_says_so_rather_than_guessing(admin, hf):
    fake = hf(FakeHf(payload()))
    fake.card = {**CARD, "cardData": {}, "tags": ["gguf", "llama"]}
    card = get(admin, f"/api/v1/library/hf/card?repo={REPO}")
    assert card["licences"] == []
    assert "read the page" in card["licence_note"]


def test_a_licence_written_only_as_a_tag_is_still_found(admin, hf):
    """Plenty of repos put the licence in the tags and leave the card body out."""
    fake = hf(FakeHf(payload()))
    fake.card = {**CARD, "cardData": {}, "tags": ["gguf", "license:mit"]}
    assert get(admin, f"/api/v1/library/hf/card?repo={REPO}")["licences"] == ["mit"]


def test_a_gated_repo_is_marked_gated_before_anyone_downloads(admin, hf):
    fake = hf(FakeHf(payload()))
    fake.card = {**CARD, "gated": "auto"}
    assert get(admin, f"/api/v1/library/hf/card?repo={REPO}")["gated"] is True


def test_a_repo_without_a_readme_still_has_a_card(admin, hf):
    fake = hf(FakeHf(payload()))
    fake.no_readme = True
    card = get(admin, f"/api/v1/library/hf/card?repo={REPO}")
    assert card["summary"] is None
    assert card["readme_chars"] == 0
    assert card["card_found"] is True


def test_the_card_of_a_repo_that_is_not_there_is_a_404(admin, hf):
    hf(FakeHf(payload()))
    res = admin.get("/api/v1/library/hf/card?repo=No/Org", headers=h(admin))
    assert res.status_code == 404
    assert res.json()["error"]["code"] == "hf_not_found"
