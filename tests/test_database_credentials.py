import asyncio
import json

import pytest
from sqlalchemy.engine import make_url

from app.core import database_credentials as credentials


ARN = "arn:aws:secretsmanager:ap-south-1:123456789012:secret:example"
URL = "postgresql+asyncpg://testuser:outdated@localhost/testdb?ssl=require"


def test_managed_password_changes_for_each_new_connection(monkeypatch):
    monkeypatch.setattr(credentials.settings, "database_url", URL)
    monkeypatch.setattr(credentials.settings, "database_secret_arn", ARN)
    passwords = iter(("first", "rotated", "backup"))

    class SecretClient:
        def get_secret_value(self, **kwargs):
            assert kwargs == {"SecretId": ARN, "VersionStage": "AWSCURRENT"}
            return {"SecretString": json.dumps({"username": "testuser", "password": next(passwords)})}

    def secrets_client(region):
        assert region == "ap-south-1"
        return SecretClient()

    monkeypatch.setattr(credentials, "_secrets_client", secrets_client)
    monkeypatch.setattr(credentials, "create_async_engine", lambda url, **options: (url, options))
    url, options = credentials.create_database_engine(URL)
    assert url.password == "" and url.query == {"ssl": "require"}
    assert asyncio.run(options["connect_args"]["password"]()) == "first"
    assert asyncio.run(options["connect_args"]["password"]()) == "rotated"
    assert credentials.database_url_for_maintenance().password == "backup"


def test_managed_credentials_do_not_fall_back_to_stale_password(monkeypatch):
    monkeypatch.setattr(credentials.settings, "database_url", URL)
    monkeypatch.setattr(credentials.settings, "database_secret_arn", ARN)

    def unavailable(_region):
        raise OSError("secret value must not appear")

    monkeypatch.setattr(credentials, "_secrets_client", unavailable)
    with pytest.raises(RuntimeError, match=r"^Could not retrieve the current database credential \(OSError\)$"):
        credentials.database_url_for_maintenance()

    monkeypatch.setattr(credentials.settings, "database_secret_arn", "")
    assert credentials.database_url_for_maintenance() == make_url(URL)
