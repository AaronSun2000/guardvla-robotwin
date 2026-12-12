"""Standard-library-only helpers for an owned, fresh installation."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / "sources.json").read_text())
OWNER = "guardvla-robotwin-fresh-environment-v1"
GPU_ARCHES = {"A100": "8.0", "H200": "9.0"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def recipe_digest():
    files = [HERE.parent / "setup_environment.sh"] + sorted(
        p for p in HERE.iterdir() if p.is_file() and p.suffix in (".py", ".txt", ".json")
    )
    return digest(b"".join(p.name.encode() + b"\0" + p.read_bytes() for p in files))


def under(path, parent):
    return path == parent or parent in path.parents


def validate_paths(args):
    for raw in (args.prefix, args.work_dir):
        if not Path(raw).is_absolute() or any(c in raw for c in "\r\n\x00"):
            raise ValueError("Use absolute paths without newlines")
        if Path(raw).is_symlink():
            raise ValueError("The requested environment/work directory cannot be a symlink")
    prefix, work = Path(args.prefix).resolve(), Path(args.work_dir).resolve()
    package = Path(args.package_root).resolve()
    for path in (prefix, work):
        if path in (Path("/"), Path.home()) or under(package, path) or under(path, package):
            raise ValueError("Installation paths must be outside the delivered code and cannot contain it")
    if under(prefix, work) or under(work, prefix):
        raise ValueError("Environment and work directories must be separate, non-nested paths")
    owner = {"owner": OWNER, "prefix": str(prefix), "work_dir": str(work), "recipe_sha256": recipe_digest(),
             "gpu_model": args.gpu_model}
    if args.resume:
        marker = work / "setup-owner.json"
        if not marker.is_file() or json.loads(marker.read_text()) != owner:
            raise ValueError("--resume requires this installer's matching ownership marker and unchanged recipe")
    elif prefix.exists() or work.exists():
        raise FileExistsError("Fresh installation refuses existing environment/work paths; choose NEW paths")
    return prefix, work, owner


def assert_prefix(prefix):
    prefix = Path(prefix).resolve()
    if Path(sys.prefix).resolve() != prefix or not (prefix / "conda-meta/history").is_file():
        raise RuntimeError("Refusing to install/patch outside the newly created conda environment")
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError("This recipe requires Python 3.10")
    return prefix


def transforms(kind, text):
    if kind == "sapien":
        return re.subn(r'("r")(\))( as)', r'\1, encoding="utf-8") as', text)
    if kind == "mplib":
        return re.subn(r'(if np\.linalg\.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)', r'\1\3', text)
    raise ValueError(kind)


def patch_installed(args):
    prefix = assert_prefix(args.prefix)
    work = Path(args.work_dir).resolve()
    marker = json.loads((work / "setup-owner.json").read_text())
    if marker.get("owner") != OWNER or marker.get("prefix") != str(prefix):
        raise RuntimeError("Missing environment ownership marker")
    patches = json.loads((HERE / "official_patches.json").read_text())
    report = []
    backup_dir = work / "patch-backups"
    backup_dir.mkdir(exist_ok=True)
    for dist, specification in patches.items():
        version, relative = specification["version"], specification["file"]
        if metadata.version(dist) != version:
            raise RuntimeError(f"Refuse to patch unexpected {dist} version")
        path = Path(metadata.distribution(dist).locate_file(relative)).resolve()
        if not under(path, prefix):
            raise RuntimeError(f"Patch target outside the new environment: {path}")
        original = path.read_bytes()
        if digest(original) not in (specification["before_sha256"], specification["after_sha256"]):
            raise RuntimeError(f"Unexpected {dist} source hash; refusing to patch modified files")
        updated, count = transforms(dist, original.decode("utf-8"))
        backup = backup_dir / f"{dist}-{version}.py.original"
        if not count:
            if not backup.is_file():
                raise RuntimeError(f"Official {dist} patch no longer matches; inspect before proceeding")
            expected, old_count = transforms(dist, backup.read_text(encoding="utf-8"))
            if not old_count or expected.encode("utf-8") != original:
                raise RuntimeError(f"Previously patched {dist} file changed unexpectedly")
            before = backup.read_bytes()
        else:
            before = original
            if backup.exists() and backup.read_bytes() != original:
                raise RuntimeError(f"Existing patch backup disagrees: {backup}")
            if not backup.exists():
                with backup.open("xb") as f:
                    f.write(original)
            path.write_text(updated, encoding="utf-8")
        if digest(path.read_bytes()) != specification["after_sha256"]:
            raise RuntimeError(f"{dist} patch output hash disagrees with the inspected Linux wheel")
        report.append({"distribution": dist, "version": version, "file": str(path),
                       "before_sha256": digest(before), "after_sha256": digest(path.read_bytes())})
    (work / "simulator-patches.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Applied the two fixed RoboTwin installer patches inside the new environment")


def checkout(work):
    path = Path(work).resolve() / "RoboTwin"
    pin = SOURCES["robotwin"]
    def git(*args, check=True):
        return subprocess.run(["git", "-C", str(path), *args], check=check, text=True, capture_output=True)
    if not path.exists():
        path.mkdir()
        git("init")
        git("remote", "add", "origin", pin["url"])
    if path.is_symlink() or not (path / ".git").is_dir():
        raise RuntimeError("Refusing a simulator path not created by this installer")
    if git("remote", "get-url", "origin").stdout.strip() != pin["url"]:
        raise RuntimeError("Unexpected simulator remote")
    head = git("rev-parse", "--verify", "HEAD", check=False)
    if head.returncode == 0:
        if head.stdout.strip() != pin["commit"]:
            raise RuntimeError("Refuse to overwrite an existing simulator revision")
        if git("diff", "HEAD", "--name-only").stdout.strip():
            raise RuntimeError("Simulator tracked files have changed; inspect before resuming")
    else:
        git("fetch", "--depth", "1", "origin", pin["commit"])
        git("checkout", "--detach", "FETCH_HEAD")
    if git("rev-parse", "HEAD").stdout.strip() != pin["commit"]:
        raise RuntimeError("Simulator commit verification failed")
    print(f"Pinned simulator source: {path}")


def activation(args):
    prefix = assert_prefix(args.prefix)
    work, package = Path(args.work_dir).resolve(), Path(args.package_root).resolve()
    base = subprocess.check_output([args.conda_exe, "info", "--base"], text=True).strip()
    hook = Path(base) / "etc/profile.d/conda.sh"
    if not hook.is_file():
        raise RuntimeError(f"Missing conda activation script: {hook}")
    q = shlex.quote
    lines = ["#!/usr/bin/env bash", "# Source this file in bash; generated for this server.",
             'if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then echo "Use: source this-file" >&2; exit 2; fi',
             f"source {q(str(hook))}", f"conda activate {q(str(prefix))} || return",
             "unset PYTHONHOME LD_PRELOAD LD_LIBRARY_PATH", "export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1",
             f"export PYTHONPATH={q(str(package))}", f"export ROBOTWIN_ROOT={q(str(work / 'RoboTwin'))}",
             f"export CUDA_HOME={q(str(prefix))}", f"export CC={q(str(prefix / 'bin/x86_64-conda-linux-gnu-cc'))}",
             f"export CXX={q(str(prefix / 'bin/x86_64-conda-linux-gnu-c++'))}", 'export CUDAHOSTCXX="$CXX"',
             f"export TORCH_EXTENSIONS_DIR={q(str(work / 'cache/torch_extensions'))}",
             "export USE_TF=0 USE_FLAX=0 TOKENIZERS_PARALLELISM=false",
             "export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 TF_CPP_MIN_LOG_LEVEL=2",
             f"export TORCH_CUDA_ARCH_LIST={GPU_ARCHES[args.gpu_model]}", ""]
    (work / "activate.sh").write_text("\n".join(lines))
    (work / "source-pins.json").write_text(json.dumps(SOURCES, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("paths", "init"):
        p = sub.add_parser(name)
        p.add_argument("--prefix", required=True)
        p.add_argument("--work-dir", required=True)
        p.add_argument("--package-root", required=True)
        p.add_argument("--resume", type=int, choices=(0, 1), default=0)
        p.add_argument("--gpu-model", choices=GPU_ARCHES, default="A100")
    p = sub.add_parser("assert-prefix")
    p.add_argument("--prefix", required=True)
    p = sub.add_parser("patch")
    p.add_argument("--prefix", required=True)
    p.add_argument("--work-dir", required=True)
    p = sub.add_parser("checkout")
    p.add_argument("--work-dir", required=True)
    p = sub.add_parser("activation")
    for flag in ("prefix", "work-dir", "package-root", "conda-exe"):
        p.add_argument("--" + flag, required=True)
    p.add_argument("--gpu-model", choices=GPU_ARCHES, default="A100")
    p = sub.add_parser("urls")
    p.add_argument("names", nargs="+", choices=list(SOURCES))
    args = parser.parse_args()
    if args.command in ("paths", "init"):
        prefix, work, owner = validate_paths(args)
        if args.command == "paths":
            print(f"ENV_PREFIX={shlex.quote(str(prefix))}\nWORK_DIR={shlex.quote(str(work))}")
            print(f"TORCH_CUDA_ARCH_LIST={GPU_ARCHES[args.gpu_model]}")
        elif not args.resume:
            work.mkdir(parents=True, exist_ok=False)
            prefix.parent.mkdir(parents=True, exist_ok=True)
            with (work / "setup-owner.json").open("x") as f:
                json.dump(owner, f, indent=2)
    elif args.command == "assert-prefix":
        assert_prefix(args.prefix)
    elif args.command == "urls":
        for name in args.names:
            pin = SOURCES[name]
            print(f"{name} @ git+{pin['url']}@{pin['commit']}")
    elif args.command == "patch":
        patch_installed(args)
    elif args.command == "checkout":
        checkout(args.work_dir)
    elif args.command == "activation":
        activation(args)


if __name__ == "__main__":
    main()
