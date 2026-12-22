import getpass
import gzip
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile


ROOT = Path(__file__).resolve().parent
with (ROOT / "pyproject.toml").open("rb") as project_file:
    VERSION = tomllib.load(project_file)["project"]["version"]
EPOCH = "315532800"


def build(work):
    source = work / "source"
    source.mkdir()
    files = [ROOT / name for name in (
        "pyproject.toml", "MANIFEST.in", "README.md", "LICENSE", "build_release.py"
    )]
    patterns = (("tts_core", "*.py"), ("tts_core", "*.json"),
                ("tests", "*.py"), ("constraints", "*.txt"))
    for folder, pattern in patterns:
        files.extend((ROOT / folder).rglob(pattern))
    for path in files:
        if "__pycache__" in path.parts or path.is_symlink():
            continue
        target = source / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    output = work / "output"
    output.mkdir()
    env = dict(os.environ, SOURCE_DATE_EPOCH=EPOCH, PYTHONDONTWRITEBYTECODE="1",
               PYTHONNOUSERSITE="1", PIP_NO_INDEX="1")
    for method in ("build_sdist", "build_wheel"):
        command = f"from setuptools.build_meta import {method}; {method}({str(output)!r})"
        subprocess.run([sys.executable, "-c", command], cwd=source, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)
    archive = next(output.glob("*.tar.gz"))
    with tarfile.open(archive, "r:gz") as original:
        entries = [(member.name, original.extractfile(member).read())
                   for member in original.getmembers() if member.isfile()]
    with archive.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=int(EPOCH)) as compressed:
            write_tar(compressed, entries)
    return output


def write_tar(compressed, entries):
    with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as cleaned:
        for name, data in sorted(entries):
            member = tarfile.TarInfo(name)
            member.size = len(data)
            member.mode = 0o644
            member.mtime = int(EPOCH)
            cleaned.addfile(member, io.BytesIO(data))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contains_personal_data(contents):
    username = getpass.getuser()
    markers = [str(Path.home()).encode()]
    if len(username) >= 5 and username.lower() not in {"root", "user", "runner", "admin", "ubuntu"}:
        markers.append(username.encode())
    home_path = re.compile(rb"(?:/(?:Users|home)/[^/\s]+/|[A-Za-z]:\\Users\\[^\\\s]+\\)")
    return any(
        home_path.search(data) or home_path.search(name.encode())
        or any(marker in data or marker in name.encode() for marker in markers)
        for name, data in contents.items()
    )


def validate(output):
    archive = next(output.glob("*.tar.gz"))
    wheel = next(output.glob("*.whl"))
    prefix = f"voxtream3_tts_core-{VERSION}"
    if archive.name != f"{prefix}.tar.gz" or not wheel.name.startswith(f"{prefix}-"):
        raise ValueError("Unexpected distribution identity")
    with tarfile.open(archive) as package:
        contents = {member.name: package.extractfile(member).read()
                    for member in package.getmembers() if member.isfile()}
    required = (
        "constraints/macos-arm64-py313.txt", "constraints/windows-x64-py313.txt",
        "tts_core/languages.json", "tts_core/synthesis/assets.json",
        "LICENSE", "tests/test_protocol.py",
    )
    if not all(any(name.endswith("/" + suffix) for name in contents) for suffix in required):
        raise ValueError("Incomplete source distribution")
    with zipfile.ZipFile(wheel) as package:
        wheel_contents = {name: package.read(name) for name in package.namelist()
                          if not name.endswith("/")}
    metadata = [data for name, data in wheel_contents.items()
                if name.endswith(".dist-info/METADATA")]
    if len(metadata) != 1 or f"\nVersion: {VERSION}\n".encode() not in metadata[0]:
        raise ValueError("Unexpected wheel version")
    json_files = ("tts_core/languages.json", "tts_core/synthesis/assets.json")
    if not all(name in wheel_contents for name in json_files):
        raise ValueError("Incomplete wheel")
    if not any(name.endswith("/licenses/LICENSE") for name in wheel_contents):
        raise ValueError("Missing wheel license")
    if contains_personal_data(contents) or contains_personal_data(wheel_contents):
        raise ValueError("Personal metadata detected")
    return archive, wheel


def main():
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        first = work / "first"
        second = work / "second"
        first.mkdir()
        second.mkdir()
        artifacts = validate(build(first))
        repeated = validate(build(second))
        if [digest(path) for path in artifacts] != [digest(path) for path in repeated]:
            raise ValueError("Build is not reproducible")
        destination = ROOT / "dist"
        destination.mkdir(exist_ok=True)
        sums = "".join(f"{digest(path)}  {path.name}\n" for path in sorted(artifacts))
        for path in artifacts:
            shutil.copyfile(path, destination / path.name)
        (destination / f"SHA256SUMS-{VERSION}").write_text(sums, encoding="utf-8")
        print("Release validated and built reproducibly.")


if __name__ == "__main__":
    main()
