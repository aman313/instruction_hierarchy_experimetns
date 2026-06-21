from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_ENV_PATH = Path("/home/ubuntu/.env")


def load_project_env(env_path: Path | None = None) -> None:
    path = env_path or DEFAULT_ENV_PATH
    if path.exists():
        load_dotenv(path)


def get_hf_token() -> str | None:
    load_project_env()
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
