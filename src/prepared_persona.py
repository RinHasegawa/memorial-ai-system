"""Load a synthetic style instruction pinned to its file's SHA-256."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re


PROFILE_DIR = Path(__file__).resolve().parents[1] / "sample"
MAX_INSTRUCTION_CHARS = 1600


@dataclass(frozen=True)
class PreparedPersona:
    version: str
    instructions: str
    sha256: str


def load_prepared_persona(expected_sha256: str, directory: Path = PROFILE_DIR) -> PreparedPersona:
    digest = expected_sha256.strip().lower()
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("事前作成プロファイルの SHA-256 を設定してください。")

    try:
        content = (directory / f"{digest}.json").read_bytes()
    except OSError:
        raise ValueError("指定された版のペルソナファイルを読み込めません。") from None
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError("ペルソナファイルが固定した版と一致しません。")

    try:
        profile = json.loads(content.decode("utf-8-sig"))
    except ValueError:
        raise ValueError("ペルソナファイルは UTF-8 の JSON で保存してください。") from None
    if not isinstance(profile, dict):
        raise ValueError("ペルソナファイルに version と instructions が必要です。")

    version = profile.get("version")
    instructions = profile.get("instructions")
    if not isinstance(version, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", version):
        raise ValueError("ペルソナの版名は英数字で始まる64文字以内で指定してください。")
    if not isinstance(instructions, str) or not instructions.strip() or len(instructions) > MAX_INSTRUCTION_CHARS:
        raise ValueError(f"ペルソナ指示は空欄を避け、{MAX_INSTRUCTION_CHARS}文字以内にしてください。")
    return PreparedPersona(version, instructions, digest)
