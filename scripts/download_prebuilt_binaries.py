#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------
"""Download, verify, and extract the prebuilt native binaries required by msModelSlim."""

import argparse
import hashlib
import logging
import os
import shutil
import stat

# subprocess is required to invoke supported archive extractor CLIs.
import subprocess  # nosec B404
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse
from urllib.request import url2pathname, urlopen

LOGGER = logging.getLogger("prebuilt-binaries")

DEFAULT_ARTIFACT_URL = (
    "https://mindstudio-pkg.obs.cn-north-4.myhuaweicloud.com/release/msmodelslim/prebuilt-binaries.tar.gz"
)
DEFAULT_SHA256_URL = DEFAULT_ARTIFACT_URL + ".sha256"
CANONICAL_BINARY_PREFIX = "v0/msmodelslim/"
EXPECTED_BINARY_COUNT = 432
CACHE_MARKER_NAME = ".prebuilt-binaries-archive.sha256"
CHUNK_SIZE = 1024 * 1024
EXTRACT_TIMEOUT_SECONDS = 600
TAR_EXTRACTOR_PRIORITY = ("tar", "gtar", "bsdtar", "7z", "7zz", "7za", "unar")
ZIP_EXTRACTOR_PRIORITY = ("unzip", "bsdtar", "7z", "7zz", "7za", "unar")


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url",
        default=os.environ.get("MSMODELSLIM_BINARY_ARTIFACT_URL", DEFAULT_ARTIFACT_URL),
        help="Artifact archive URL or local path. Defaults to MSMODELSLIM_BINARY_ARTIFACT_URL.",
    )
    parser.add_argument(
        "--sha256-url",
        default=os.environ.get("MSMODELSLIM_BINARY_ARTIFACT_SHA256_URL", DEFAULT_SHA256_URL),
        help="Archive SHA256 URL or local path. Defaults to MSMODELSLIM_BINARY_ARTIFACT_SHA256_URL.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root where the binary paths are restored.",
    )
    parser.add_argument("--force", action="store_true", help="Download and extract even when the cache is valid.")
    return parser.parse_args()


def _normalize_member_path(raw_path):
    raw_path = raw_path.replace("\\", "/")
    while raw_path.startswith("./"):
        raw_path = raw_path[2:]
    member_path = PurePosixPath(raw_path)
    if member_path.is_absolute() or not member_path.parts or ".." in member_path.parts:
        raise ValueError("Unsafe path in binary artifact: {!r}".format(raw_path))
    return "/".join(member_path.parts)


def _validate_binary_path(path):
    if not path.startswith(CANONICAL_BINARY_PREFIX) or not path.endswith(".so"):
        raise ValueError("Artifact entry is outside the canonical v0/msmodelslim tree: {}".format(path))


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as binary_file:
        for chunk in iter(lambda: binary_file.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_archive_checksum(checksum_path, archive_name):
    entries = []
    with checksum_path.open("r", encoding="utf-8") as checksum_file:
        for line_number, raw_line in enumerate(checksum_file, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            digest = parts[0].lower()
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                raise ValueError("Invalid SHA256 entry at line {}: {!r}".format(line_number, raw_line.rstrip()))
            filename = parts[-1].lstrip("*") if len(parts) > 1 else ""
            entries.append((digest, filename))
    if not entries:
        raise ValueError("SHA256 file is empty: {}".format(checksum_path))
    matching = [digest for digest, filename in entries if filename == archive_name]
    if len(matching) == 1:
        return matching[0]
    if len(entries) == 1:
        return entries[0][0]
    raise ValueError("SHA256 file does not contain a unique checksum for {}".format(archive_name))


def _destination_root(repo_root):
    master_root = repo_root / "v0" / "msmodelslim"
    if master_root.is_dir():
        return master_root
    release_root = repo_root / "msmodelslim"
    if release_root.is_dir():
        return release_root
    raise ValueError("Cannot determine msmodelslim source layout under {}".format(repo_root))


def _relative_to_destination(relative_path):
    _validate_binary_path(relative_path)
    return relative_path[len(CANONICAL_BINARY_PREFIX) :]


def _target_path(repo_root, relative_path):
    return _destination_root(repo_root).joinpath(*PurePosixPath(_relative_to_destination(relative_path)).parts)


def _cache_marker_path(repo_root):
    return repo_root / CACHE_MARKER_NAME


def _is_cache_valid(repo_root, expected_digest):
    marker_path = _cache_marker_path(repo_root)
    if not marker_path.is_file() or marker_path.read_text(encoding="utf-8").strip().lower() != expected_digest:
        return False
    destination_root = _destination_root(repo_root)
    binary_count = sum(1 for path in destination_root.rglob("*.so") if path.is_file() and not path.is_symlink())
    return binary_count == EXPECTED_BINARY_COUNT


def _write_cache_marker(repo_root, archive_digest):
    with _cache_marker_path(repo_root).open("w", encoding="utf-8", newline="\n") as marker_file:
        marker_file.write(archive_digest + "\n")


def _fetch_resource(url, destination, resource_name, environment_name):
    local_path = Path(url).expanduser()
    if local_path.is_file():
        shutil.copyfile(local_path, destination)
        return

    parsed = urlparse(url)
    if parsed.hostname == "example.invalid":
        raise ValueError(
            "The {} URL is still a placeholder. Set {} before building.".format(resource_name, environment_name)
        )
    if parsed.scheme == "file":
        source = Path(url2pathname(parsed.path))
        if not source.is_file():
            raise FileNotFoundError("{} does not exist: {}".format(resource_name, source))
        shutil.copyfile(source, destination)
        return
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Unsupported {} URL scheme: {!r}".format(resource_name, parsed.scheme))

    LOGGER.info("Downloading %s from %s", resource_name, url)
    with urlopen(url, timeout=120) as response, destination.open("wb") as output:  # nosec B310
        shutil.copyfileobj(response, output, length=CHUNK_SIZE)


def _fetch_artifact(url, destination):
    _fetch_resource(url, destination, "binary artifact", "MSMODELSLIM_BINARY_ARTIFACT_URL")


def _fetch_archive_checksum(url, destination):
    _fetch_resource(url, destination, "archive SHA256", "MSMODELSLIM_BINARY_ARTIFACT_SHA256_URL")


def _validate_member_set(members):
    if len(members) != EXPECTED_BINARY_COUNT:
        raise ValueError("Binary artifact contains {} files, expected {}".format(len(members), EXPECTED_BINARY_COUNT))


def _inspect_tar_members(archive):
    members = set()
    for member in archive.getmembers():
        if member.isdir():
            if member.name not in (".", "./"):
                _normalize_member_path(member.name)
            continue
        path = _normalize_member_path(member.name)
        if not member.isfile():
            raise ValueError("Binary artifact contains a non-regular file: {}".format(path))
        _validate_binary_path(path)
        if path in members:
            raise ValueError("Binary artifact contains a duplicate file: {}".format(path))
        members.add(path)
    _validate_member_set(members)
    return members


def _inspect_tar_archive(archive_path):
    try:
        with tarfile.open(archive_path, mode="r:*") as archive:
            return _inspect_tar_members(archive)
    except (tarfile.ReadError, OSError):
        return None


def _inspect_zip_members(archive):
    members = set()
    for member in archive.infolist():
        if member.is_dir():
            if member.filename not in (".", "./"):
                _normalize_member_path(member.filename)
            continue
        path = _normalize_member_path(member.filename)
        mode = member.external_attr >> 16
        if stat.S_ISLNK(mode):
            raise ValueError("Binary artifact contains a symbolic link: {}".format(path))
        _validate_binary_path(path)
        if path in members:
            raise ValueError("Binary artifact contains a duplicate file: {}".format(path))
        members.add(path)
    _validate_member_set(members)
    return members


def _inspect_zip_archive(archive_path):
    try:
        with zipfile.ZipFile(archive_path) as archive:
            return _inspect_zip_members(archive)
    except (zipfile.BadZipFile, OSError):
        return None


def _inspect_archive(archive_path):
    members = _inspect_tar_archive(archive_path)
    if members is not None:
        return "tar", members
    members = _inspect_zip_archive(archive_path)
    if members is not None:
        return "zip", members
    raise ValueError("Unsupported artifact format; expected a tar archive or zip file")


def _extract_with_python(archive_path, archive_format, extract_root, expected_paths):
    if archive_format == "tar":
        with tarfile.open(archive_path, mode="r:*") as archive:
            for relative_path in sorted(expected_paths):
                member = archive.getmember(relative_path)
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError("Unable to read binary artifact member: {}".format(relative_path))
                target = extract_root.joinpath(*PurePosixPath(relative_path).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with source, target.open("wb") as output:
                    shutil.copyfileobj(source, output, length=CHUNK_SIZE)
                os.chmod(target, member.mode & 0o777)
        return

    with zipfile.ZipFile(archive_path) as archive:
        for relative_path in sorted(expected_paths):
            target = extract_root.joinpath(*PurePosixPath(relative_path).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(relative_path) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=CHUNK_SIZE)


def _detect_available_extractors(archive_format):
    priority = TAR_EXTRACTOR_PRIORITY if archive_format == "tar" else ZIP_EXTRACTOR_PRIORITY
    available = [(name, shutil.which(name)) for name in priority]
    available = [(name, executable) for name, executable in available if executable]
    LOGGER.info(
        "Detected %s extractors in priority order: %s",
        archive_format,
        ", ".join(name for name, _ in available) if available else "none",
    )
    return available


def _build_extractor_command(name, executable, archive_path, extract_root):
    archive = str(archive_path)
    destination = str(extract_root)
    if name in ("tar", "gtar", "bsdtar"):
        arguments = ["-xf", archive, "-C", destination]
    elif name == "unzip":
        arguments = ["-q", archive, "-d", destination]
    elif name in ("7z", "7zz", "7za"):
        arguments = ["x", "-y", "-o{}".format(destination), archive]
    elif name == "unar":
        arguments = ["-q", "-o", destination, archive]
    else:
        raise ValueError("Unsupported extractor: {}".format(name))
    return [executable, *arguments]


def _validate_extracted_tree(extract_root, expected_paths):
    extracted_files = set()
    for path in extract_root.rglob("*"):
        if path.is_symlink():
            raise ValueError("Extracted binary artifact contains a symbolic link: {}".format(path))
        if path.is_file():
            extracted_files.add(path.relative_to(extract_root).as_posix())
    if extracted_files != expected_paths:
        missing = sorted(expected_paths - extracted_files)
        extra = sorted(extracted_files - expected_paths)
        raise ValueError(
            "Extracted file set mismatch (missing={}, extra={})".format(
                missing[0] if missing else "none",
                extra[0] if extra else "none",
            )
        )


def _extract_archive(archive_path, temp_root):
    temp_root.mkdir(parents=True, exist_ok=True)
    archive_format, expected_paths = _inspect_archive(archive_path)
    for index, (name, executable) in enumerate(_detect_available_extractors(archive_format)):
        extract_root = temp_root / "extract-{}-{}".format(index, name)
        extract_root.mkdir()
        LOGGER.info("Extracting binary artifact with %s", name)
        command = _build_extractor_command(name, executable, archive_path, extract_root)
        try:
            result = subprocess.run(  # nosec B603
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=EXTRACT_TIMEOUT_SECONDS,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            LOGGER.warning("Extractor %s failed to start: %s", name, error)
            continue
        if result.returncode != 0:
            LOGGER.warning("Extractor %s failed with code %d: %s", name, result.returncode, result.stderr.strip())
            continue
        try:
            _validate_extracted_tree(extract_root, expected_paths)
        except ValueError as error:
            LOGGER.warning("Extractor %s produced an invalid tree: %s", name, error)
            continue
        return extract_root, name, expected_paths

    extract_root = temp_root / "extract-python"
    extract_root.mkdir()
    LOGGER.info("Extracting binary artifact with Python standard library")
    _extract_with_python(archive_path, archive_format, extract_root, expected_paths)
    _validate_extracted_tree(extract_root, expected_paths)
    return extract_root, "python", expected_paths


def _install_verified_files(extract_root, repo_root, expected_paths):
    for relative_path in sorted(expected_paths):
        source = extract_root.joinpath(*PurePosixPath(relative_path).parts)
        target = _target_path(repo_root, relative_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary_target = target.with_name(target.name + ".tmp")
        shutil.copy2(source, temporary_target)
        os.replace(temporary_target, target)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parse_args()
    repo_root = args.repo_root.resolve()

    with tempfile.TemporaryDirectory(prefix=".prebuilt-binaries-", dir=str(repo_root)) as temp_dir:
        temp_root = Path(temp_dir)
        checksum_path = temp_root / "prebuilt-binaries.tar.gz.sha256"
        _fetch_archive_checksum(args.sha256_url, checksum_path)
        expected_digest = _load_archive_checksum(checksum_path, "prebuilt-binaries.tar.gz")

        if not args.force and _is_cache_valid(repo_root, expected_digest):
            LOGGER.info("Verified cached prebuilt binaries; download and extraction skipped.")
            return 0

        archive_path = temp_root / "prebuilt-binaries.tar.gz"
        _fetch_artifact(args.url, archive_path)
        actual_digest = _sha256_file(archive_path)
        if actual_digest != expected_digest:
            raise ValueError(
                "Binary artifact SHA256 mismatch: expected {}, got {}".format(expected_digest, actual_digest)
            )

        extract_root, extractor, expected_paths = _extract_archive(archive_path, temp_root)
        _install_verified_files(extract_root, repo_root, expected_paths)
        _write_cache_marker(repo_root, expected_digest)
        LOGGER.info("Installed %d verified prebuilt binaries using %s.", EXPECTED_BINARY_COUNT, extractor)

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # pylint: disable=broad-except
        LOGGER.error("Failed to prepare prebuilt binaries: %s", error)
        sys.exit(1)
