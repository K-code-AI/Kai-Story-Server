"""Static SPA serving: /admin + client bundle never escape their directory."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_admin_not_built_returns_503(home):
    from app.core.config import Settings
    from app.main import create_app

    app_obj = create_app(Settings(home=home, run_migrations=True))
    with TestClient(app_obj) as c:
        # In the repo checkout admin/dist may exist after a build; accept either
        # the SPA (200 html) or the not-built notice (503), never anything else.
        res = c.get("/admin")
        assert res.status_code in (200, 503)


def test_admin_traversal_blocked(bootstrapped_client):
    res = bootstrapped_client.get("/admin/../../etc/passwd", headers={"Accept": "text/html"})
    # The guard answers with the SPA shell, never the requested file.
    assert res.status_code in (200, 404)
    assert "root:" not in res.text  # /etc/passwd content marker
