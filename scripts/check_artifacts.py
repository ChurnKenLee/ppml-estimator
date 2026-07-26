#!/usr/bin/env python3
"""Fail closed when release archives contain unexpected or unsafe files."""

from __future__ import annotations

import argparse
import stat
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

FORBIDDEN_PARTS = {
    ".git",
    ".github",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "benchmarks",
    "dist",
    "examples",
    "notebooks",
    "smoke-output",
    "target",
    "tests",
}
FORBIDDEN_SUFFIXES = {".pyc", ".pyd", ".pyo", ".so", ".whl"}


def is_abi3_extension(path: PurePosixPath) -> bool:
    return path.name == "_core.pyd" or (
        path.name.startswith("_core.abi3") and path.suffix in {".pyd", ".so"}
    )


def safe_name(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if (
        not name
        or "\\" in name
        or path.is_absolute()
        or ".." in path.parts
        or path.as_posix() != name
    ):
        raise ValueError(f"unsafe archive member path: {name!r}")
    return path


def check_common(name: str, *, sdist: bool) -> None:
    path = safe_name(name)
    relative = PurePosixPath(*path.parts[1:]) if sdist and len(path.parts) > 1 else path
    if FORBIDDEN_PARTS.intersection(relative.parts):
        raise ValueError(f"forbidden generated/history path in artifact: {name}")
    if relative.suffix in FORBIDDEN_SUFFIXES and (sdist or not is_abi3_extension(relative)):
        raise ValueError(f"forbidden file type in artifact: {name}")


def check_sdist(path: Path) -> None:
    required = {
        "Cargo.toml",
        "Cargo.lock",
        "LICENSE",
        "README.md",
        "pyproject.toml",
        "uv.lock",
        "crates/ppml-core/Cargo.toml",
        "crates/ppml-core/LICENSE",
        "crates/ppml-core/src/lib.rs",
        "bindings/python/Cargo.toml",
        "bindings/python/src/lib.rs",
        "python/ppml_estimator/__init__.py",
        "python/ppml_estimator/py.typed",
    }
    seen: set[str] = set()
    with tarfile.open(path, mode="r:*") as archive:
        roots: set[str] = set()
        for member in archive.getmembers():
            member_path = safe_name(member.name)
            if not member_path.parts:
                continue
            roots.add(member_path.parts[0])
            if member.issym() or member.islnk():
                raise ValueError(f"sdist contains link member: {member.name}")
            if member.isfile():
                check_common(member.name, sdist=True)
                if len(member_path.parts) > 1:
                    seen.add(PurePosixPath(*member_path.parts[1:]).as_posix())
        if len(roots) != 1:
            raise ValueError(f"sdist must have one top-level directory, found {sorted(roots)}")
    missing = required.difference(seen)
    if missing:
        raise ValueError(f"sdist is missing required files: {sorted(missing)}")


def check_wheel(path: Path) -> None:
    if "cp310-abi3" not in path.name:
        raise ValueError(f"wheel is not tagged cp310-abi3: {path.name}")
    extensions = 0
    licenses = 0
    required = {
        "ppml_estimator/__init__.py",
        "ppml_estimator/_core.pyi",
        "ppml_estimator/py.typed",
    }
    seen: set[str] = set()
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError(f"wheel contains duplicate members: {path.name}")
        for info in archive.infolist():
            member = safe_name(info.filename)
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"wheel contains symlink: {info.filename}")
            check_common(info.filename, sdist=False)
            seen.add(member.as_posix())
            if (
                len(member.parts) == 2
                and member.parts[0] == "ppml_estimator"
                and is_abi3_extension(member)
            ):
                extensions += 1
            if member.as_posix().endswith(".dist-info/licenses/LICENSE"):
                licenses += 1
            if not (
                member.parts[0] == "ppml_estimator"
                or member.parts[0].startswith("ppml_estimator-0.1.0.dist-info")
            ):
                raise ValueError(f"unexpected top-level wheel path: {info.filename}")
    missing = required.difference(seen)
    if missing:
        raise ValueError(f"wheel is missing typed-package files: {sorted(missing)}")
    if extensions != 1:
        raise ValueError(f"wheel must contain exactly one abi3 extension, found {extensions}")
    if licenses != 1:
        raise ValueError(f"wheel must contain exactly one LICENSE file, found {licenses}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifacts", nargs="+", type=Path)
    arguments = parser.parse_args()
    for artifact in arguments.artifacts:
        if artifact.name.endswith(".tar.gz"):
            check_sdist(artifact)
        elif artifact.suffix == ".whl":
            check_wheel(artifact)
        else:
            raise ValueError(f"unsupported artifact type: {artifact}")
        print(f"checked {artifact}")


if __name__ == "__main__":
    main()
