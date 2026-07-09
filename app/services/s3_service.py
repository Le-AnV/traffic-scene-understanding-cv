from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, NoCredentialsError

from app.config import (
    AWS_ACCESS_KEY_ID,
    AWS_REGION,
    AWS_S3_BUCKET,
    AWS_SECRET_ACCESS_KEY,
    S3_INPUT_PREFIX,
    S3_MODEL_PREFIX,
    S3_OUTPUT_PREFIX,
    S3_ENABLED,
)


class S3Service:
    def __init__(self) -> None:
        self.bucket = AWS_S3_BUCKET
        self.region = AWS_REGION
        self.enabled = S3_ENABLED
        self.client: Any | None = None
        if self.enabled:
            self.client = boto3.client(
                "s3",
                region_name=self.region,
                aws_access_key_id=AWS_ACCESS_KEY_ID,
                aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
                config=Config(signature_version="s3v4"),
            )

    def is_available(self) -> bool:
        return self.enabled and self.client is not None

    def test_connection(self) -> dict[str, Any]:
        if not self.is_available():
            return {"ok": False, "error": "S3 credentials are not configured"}
        try:
            self.client.head_bucket(Bucket=self.bucket)
            return {"ok": True, "bucket": self.bucket, "region": self.region}
        except (ClientError, NoCredentialsError) as exc:
            return {"ok": False, "error": str(exc)}

    def download_file(self, key: str, destination: str) -> str:
        if not self.is_available():
            raise RuntimeError("S3 is not configured")
        destination_path = Path(destination)
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(self.bucket, key, str(destination_path))
        return str(destination_path)

    def upload_file(self, source: str, key: str) -> str:
        if not self.is_available():
            raise RuntimeError("S3 is not configured")
        self.client.upload_file(source, self.bucket, key)
        return key

    def generate_presigned_url(self, key: str, expires_in: int = 3600) -> str:
        if not self.is_available():
            raise RuntimeError("S3 is not configured")
        return self.client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=expires_in,
        )

    def resolve_model_key(self, model_name: str) -> str:
        return f"{S3_MODEL_PREFIX.rstrip('/')}/{model_name}"

    def resolve_input_key(self, filename: str) -> str:
        return f"{S3_INPUT_PREFIX.rstrip('/')}/{filename}"

    def resolve_output_key(self, filename: str) -> str:
        return f"{S3_OUTPUT_PREFIX.rstrip('/')}/{filename}"


s3_service = S3Service()
