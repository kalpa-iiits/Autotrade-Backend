"""Resolve the RDS password for new connections and database maintenance commands."""

import asyncio
import json
from functools import lru_cache

from sqlalchemy.engine import URL, make_url
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.core.config import Settings, settings


@lru_cache
def _secrets_client(region: str):
    from boto3.session import Session
    from botocore.config import Config

    return Session().client(
        "secretsmanager", region_name=region,
        config=Config(connect_timeout=3, read_timeout=3, retries={"total_max_attempts": 2}),
    )


def _rds_password(url: URL, arn: str) -> str:
    parts = arn.split(":", 6)
    if len(parts) != 7 or parts[0] != "arn" or parts[2] != "secretsmanager" or parts[5] != "secret":
        raise ValueError("AUTOTRADE_DATABASE_SECRET_ARN must be an AWS Secrets Manager secret ARN")
    if url.drivername != "postgresql+asyncpg" or not url.username:
        raise ValueError("A managed database secret requires a PostgreSQL asyncpg URL with a username")

    try:
        response = _secrets_client(parts[3]).get_secret_value(SecretId=arn, VersionStage="AWSCURRENT")
        secret = json.loads(response["SecretString"])
    except Exception as exc:
        raise RuntimeError(f"Could not retrieve the current database credential ({type(exc).__name__})") from None
    if not isinstance(secret, dict) or secret.get("username") != url.username:
        raise RuntimeError("Managed database secret username does not match the configured database URL")
    password = secret.get("password")
    if not isinstance(password, str) or not password:
        raise RuntimeError("Managed database secret does not contain a password")
    return password


def database_url_for_maintenance(config: Settings = settings) -> URL:
    url = make_url(config.database_url)
    if config.database_secret_arn:
        return url.set(password=_rds_password(url, config.database_secret_arn))
    return url


def create_database_engine(url: str | None = None, **options) -> AsyncEngine:
    configured = make_url(settings.database_url)
    target = configured if url is None else make_url(url)
    secret_arn = settings.database_secret_arn
    if secret_arn and target == configured:
        async def password() -> str:
            return await asyncio.to_thread(_rds_password, target, secret_arn)

        # asyncpg resolves this callback for each new physical connection. Existing
        # pooled connections keep working while Secrets Manager rotates the password.
        options["connect_args"] = {**options.get("connect_args", {}), "password": password}
        target = target.set(password="")
    return create_async_engine(target, **options)
