"""Web server configuration."""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


class WebConfig(BaseModel):
    """Configuration for the web server."""

    host: str = Field(default="0.0.0.0", description="Bind address")
    port: int = Field(default=8000, description="Bind port")
    upload_dir: Path = Field(
        default_factory=lambda: Path(__file__).parent.parent / "uploads",
        description="Temporary upload directory",
    )
    max_upload_size: int = Field(
        default=20 * 1024 * 1024,  # 20 MB
        description="Maximum upload file size in bytes",
    )
    allowed_extensions: list[str] = Field(
        default=[".jpg", ".jpeg", ".png", ".bmp", ".webp", ".pdf"],
        description="Allowed file extensions",
    )


config = WebConfig()

# Ensure upload directory exists
config.upload_dir.mkdir(parents=True, exist_ok=True)
