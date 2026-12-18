"""A fresh install must say what it needs, not just that it is up.

The complaint this answers: "I started it and have no clue what the admin
credentials are." There are none — the first admin is invented in the browser.
Two things make that visible: the boot log says so, and `/setup/admin` signs
the browser in as the account it just made, which is what the admin SPA's
first-run screen hands off to.
"""

from __future__ import annotations

import logging

from fastapi.testclient import TestClient


def _boot(app, caplog) -> str:
    """Start the app with the log listener already in place, return its log."""
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="kai"):
        with TestClient(app):
            pass
    return "\n".join(r.getMessage() for r in caplog.records)


def test_boot_log_says_there_is_no_admin_to_sign_in_as(app_obj, caplog):
    log = _boot(app_obj, caplog)
    assert "no admin account" in log
    # The one thing a stranger acts on: where to go, with the port they set.
    assert "127.0.0.1:8300/admin" in log
    assert "default password" in log


def test_boot_log_stops_telling_once_an_admin_exists(bootstrapped_client, caplog):
    # The same Server, restarted: it has an owner now, so the boot log keeps
    # quiet rather than nagging at every start for the rest of its life.
    log = _boot(bootstrapped_client.app, caplog)
    assert "no admin account" not in log


def test_bootstrap_signs_the_browser_in_as_the_account_it_made(client):
    """The first-run screen's whole promise, in one round trip."""
    res = client.post(
        "/api/v1/setup/admin", json={"username": "owner", "password": "longenough1"}
    )
    assert res.status_code == 201, res.text
    me = client.get("/api/v1/auth/me")
    assert me.status_code == 200, me.text
    assert me.json()["username"] == "owner"


def test_a_short_password_is_refused_before_anyone_is_made(client):
    res = client.post(
        "/api/v1/setup/admin", json={"username": "owner", "password": "short"}
    )
    assert res.status_code == 422
    # ... and the refusal did not spend the one-time bootstrap.
    res = client.post(
        "/api/v1/setup/admin", json={"username": "owner", "password": "longenough1"}
    )
    assert res.status_code == 201, res.text


def test_notice_wording_is_about_the_account_not_the_server(app_obj):
    """The message is written for someone hunting for a password."""
    from app.setupmod.state import first_run_notice

    with app_obj.state.session_factory() as db:
        notice = first_run_notice(db, "http://127.0.0.1:8300")
    assert notice is not None
    assert "http://127.0.0.1:8300/admin" in notice
    assert "no default password" in notice
