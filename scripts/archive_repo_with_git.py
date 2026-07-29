#!/usr/bin/env python3
"""Archive a clean Git source tree together with its complete .git directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import zipfile


def git(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(repo), *args])


def text_git(repo: Path, *args: str) -> str:
    return git(repo, *args).decode("utf-8").strip()


def sha3_256(path: Path) -> str:
    digest = hashlib.sha3_256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def tracked_modes(repo: Path) -> dict[str, int]:
    records = git(repo, "ls-files", "--stage", "-z").split(b"\0")
    result: dict[str, int] = {}
    for record in records:
        if not record:
            continue
        metadata, raw_path = record.split(b"\t", 1)
        mode, _object_id, stage = metadata.split(b" ")
        if stage != b"0":
            raise RuntimeError(f"unmerged index entry: {raw_path!r}")
        result[os.fsdecode(raw_path)] = int(mode, 8)
    return result


def git_files(git_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in git_dir.rglob("*")
        if path.is_file() and path.name != "index.lock"
    )


def add_file(
    archive: zipfile.ZipFile,
    source: Path,
    archive_name: str,
    mode: int | None = None,
) -> None:
    info = zipfile.ZipInfo.from_file(source, archive_name)
    if mode is not None:
        info.external_attr = (mode & 0xFFFF) << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    with source.open("rb") as handle:
        archive.writestr(info, handle.read())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timestamp", required=True)
    parser.add_argument("--version", type=int, default=1)
    args = parser.parse_args()

    repo = args.repo.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if git(repo, "status", "--porcelain"):
        raise RuntimeError("worktree is not clean")

    branch = text_git(repo, "branch", "--show-current")
    head = text_git(repo, "rev-parse", "HEAD")
    upstream = text_git(repo, "rev-parse", "@{upstream}")
    if head != upstream:
        raise RuntimeError(f"HEAD {head} differs from upstream {upstream}")

    raw_git_dir = Path(text_git(repo, "rev-parse", "--git-dir"))
    git_dir = raw_git_dir if raw_git_dir.is_absolute() else repo / raw_git_dir
    git_dir = git_dir.resolve()

    prefix = f"{repo.name}/"
    source_modes = tracked_modes(repo)
    source_entries = [
        (repo / relative, prefix + Path(relative).as_posix(), mode)
        for relative, mode in sorted(source_modes.items())
    ]
    metadata_entries = [
        (path, prefix + path.relative_to(repo).as_posix(), None)
        for path in git_files(git_dir)
    ]
    expected_names = {
        archive_name
        for _source, archive_name, _mode in source_entries + metadata_entries
    }

    draft = output_dir / (
        f"turbo_lazy_sparse_source_and_git---draft-v{args.version}_"
        f"{args.timestamp}NYC.zip"
    )
    if draft.exists():
        raise FileExistsError(draft)

    with zipfile.ZipFile(
        draft,
        "x",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
        allowZip64=True,
    ) as archive:
        for source, archive_name, mode in source_entries + metadata_entries:
            add_file(archive, source, archive_name, mode)

    with zipfile.ZipFile(draft) as archive:
        names = set(archive.namelist())
        bad_crc = archive.testzip()
    if names != expected_names:
        missing = sorted(expected_names - names)
        extra = sorted(names - expected_names)
        raise RuntimeError(
            f"archive membership mismatch: missing={missing[:10]!r}, "
            f"extra={extra[:10]!r}"
        )
    if bad_crc is not None:
        raise RuntimeError(f"CRC failure in {bad_crc}")

    digest = sha3_256(draft)
    final = output_dir / (
        f"turbo_lazy_sparse_source_and_git_v{args.version}_"
        f"{args.timestamp}NYC_{digest[:12]}.zip"
    )
    if final.exists():
        raise FileExistsError(final)
    draft.replace(final)

    print(
        json.dumps(
            {
                "archive": str(final),
                "sha3_256": digest,
                "branch": branch,
                "head": head,
                "upstream": upstream,
                "source_files": len(source_entries),
                "git_files": len(metadata_entries),
                "archive_bytes": final.stat().st_size,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
