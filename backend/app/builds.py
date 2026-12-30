"""镜像构建放在后台。普通构建在本机已有镜像时跳过；重新构建会再打一次。"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path

_LAYER_LINE = re.compile(r"^(#\d+)\s+(sha256:[0-9a-f]+)\b")

from fastapi import HTTPException

from app.config import data_root, repo_root
from app import docker_cli, git_cli
from app.images import build_args, recipes
from app.runtimes import known_images, user_base_image, user_context
from app.storage import now_iso

_LOCK = threading.Lock()


def _dir() -> Path:
    path = data_root() / "builds"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _path(job_id: str) -> Path:
    return _dir() / f"{job_id}.json"


def _write(job: dict) -> dict:
    job["updatedAt"] = now_iso()
    _path(job["id"]).write_text(json.dumps(job, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return job


def _read(job_id: str) -> dict | None:
    path = _path(job_id)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def list_jobs(image: str = "") -> list[dict]:
    jobs = []
    for path in _dir().glob("bld_*.json"):
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if image and job.get("image") != image:
            continue
        jobs.append(job)
    jobs.sort(key=lambda item: item.get("createdAt", ""), reverse=True)
    return jobs


def image_present(image: str) -> bool:
    code, _output = docker_cli.run(["image", "inspect", image])
    return code == 0


def _append(job_id: str, line: str, status: str | None = None) -> None:
    with _LOCK:
        job = _read(job_id)
        if job is None:
            return
        logs = job["logs"]
        match = _LAYER_LINE.match(line)
        prev = _LAYER_LINE.match(logs[-1]) if logs else None
        if match and prev and match.groups() == prev.groups():
            logs[-1] = line
        else:
            logs.append(line)
        if len(job["logs"]) > 4000:
            job["logs"] = job["logs"][-3000:]
        if status:
            job["status"] = status
        _write(job)


def _has_code(path: Path) -> bool:
    return path.is_dir() and any(path.iterdir())


def _clone_destination_ok(path: Path) -> bool:
    root = repo_root().resolve()
    try:
        relative = path.resolve().relative_to(root)
    except ValueError:
        return True
    return bool(relative.parts) and relative.parts[0] == "tmp"


def _prepare_sources(job_id: str, recipe) -> int:
    for name, path in recipe.required.items():
        if _has_code(path):
            _append(job_id, f"{name} 的模型代码已在 {path}")
            continue
        url = recipe.clones.get(name, "")
        if not url:
            _append(job_id, f"找不到{name}的模型代码：{path}")
            _append(job_id, "构建停止")
            return 1
        if path.exists() and not path.is_dir():
            _append(job_id, f"找不到{name}的模型代码：{path}")
            _append(job_id, "构建停止")
            return 1
        if not _clone_destination_ok(path):
            _append(job_id, f"不能把 {name} clone 进交付台源码目录：{path}")
            _append(job_id, "构建停止")
            return 1
        _append(job_id, f"正在 clone {url} 到 {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            code, output = git_cli.run(["clone", "--depth", "1", url, str(path)])
        except RuntimeError as exc:
            _append(job_id, str(exc))
            _append(job_id, "构建停止")
            return 1
        if output:
            for line in output.splitlines():
                _append(job_id, line)
        if code != 0 or not _has_code(path):
            _append(job_id, "clone 失败")
            _append(job_id, "构建停止")
            return 1
    return 0


def _docker_build(job_id: str, args: list[str]) -> int:
    def on_line(line: str) -> None:
        _append(job_id, line)

    stream = getattr(docker_cli, "stream", None)
    if callable(stream):
        try:
            return int(stream(args, on_line))
        except TypeError:
            pass
    code, output = docker_cli.run(args)
    if output:
        for line in output.splitlines():
            _append(job_id, line)
    return code


_MIRRORS = {
    "docker.io": "docker.m.daocloud.io",
    "index.docker.io": "docker.m.daocloud.io",
    "registry-1.docker.io": "docker.m.daocloud.io",
    "nvcr.io": "nvcr.m.daocloud.io",
    "ghcr.io": "ghcr.m.daocloud.io",
    "quay.io": "quay.m.daocloud.io",
    "gcr.io": "gcr.m.daocloud.io",
}
_FROM = re.compile(r"(?i)^\s*FROM\s+(\S+)")
_ARG = re.compile(r"(?i)^\s*ARG\s+([A-Za-z_][A-Za-z0-9_]*)=(.*)$")


def _image_parts(image: str) -> tuple[str, str]:
    if "@" in image:
        name, digest = image.split("@", 1)
        return name, "@" + digest
    name, sep, tag = image.rpartition(":")
    if not sep or "/" in tag:
        return image, ""
    return name, ":" + tag


def mirror_ref(image: str) -> str:
    """本机没有的公共镜像从镜像站拉。私有仓库和已经是镜像站的名字保持原样。"""
    if image.startswith("local/"):
        return image
    name, suffix = _image_parts(image)
    host, slash, remainder = name.partition("/")
    if host.endswith(".m.daocloud.io"):
        return image
    if host in _MIRRORS:
        mirrored = f"{_MIRRORS[host]}/{remainder}" if remainder else _MIRRORS[host]
    elif "." in host or ":" in host or host == "localhost":
        return image
    else:
        mirrored = "docker.m.daocloud.io/" + (name if slash else f"library/{name}")
    return mirrored + suffix


def dockerfile_bases(text: str, overrides: dict[str, str]) -> list[str]:
    values = dict(overrides)
    found: list[str] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        arg = _ARG.match(line)
        if arg and arg.group(1) not in values:
            values[arg.group(1)] = arg.group(2).strip().strip("\"'")
            continue
        match = _FROM.match(line)
        if not match:
            continue
        token = match.group(1)
        if token.startswith("${") and token.endswith("}"):
            token = values.get(token[2:-1], "")
        elif token.startswith("$") and token[1:].isidentifier():
            token = values.get(token[1:], "")
        if token and token.lower() != "scratch" and token not in found:
            found.append(token)
    return found


def _ensure_image(job_id: str, image: str) -> int:
    if image.startswith("local/"):
        if image_present(image):
            _append(job_id, f"底包已在本机：{image}")
        return 0
    if image_present(image):
        _append(job_id, f"底包已在本机：{image}")
        return 0
    mirror = mirror_ref(image)
    if mirror == image:
        _append(job_id, f"本机没有 {image}，正在拉取")
        code = _docker_build(job_id, ["pull", image])
    else:
        _append(job_id, f"本机没有 {image}，从 {mirror} 拉取")
        code = _docker_build(job_id, ["pull", mirror])
        if code == 0:
            tag_code, output = docker_cli.run(["tag", mirror, image])
            if tag_code != 0:
                _append(job_id, output or "标记底包失败")
                return tag_code
    if code != 0:
        return code
    if not image_present(image):
        _append(job_id, f"底包 {image} 没有拉下来")
        return 1
    return 0


def _ensure_bases(job_id: str, text: str, overrides: dict[str, str]) -> int:
    for image in dockerfile_bases(text, overrides):
        if _ensure_image(job_id, image) != 0:
            return 1
    return 0


# 9.1 devel: toolkit/bin/bisheng；8.3 镜像常在 compiler/ccec_compiler/bin。
_TOOLKIT_PROBE = (
    "if test -x /usr/local/Ascend/ascend-toolkit/latest/bin/bisheng "
    "|| test -x /usr/local/Ascend/ascend-toolkit/latest/compiler/ccec_compiler/bin/bisheng; then "
    "echo /usr/local/Ascend/ascend-toolkit/latest; "
    "elif test -x /usr/local/Ascend/cann/bin/bisheng; then "
    "echo /usr/local/Ascend/cann; else exit 1; fi"
)


def _toolkit_root(image: str) -> str:
    code, output = docker_cli.run(
        ["run", "--rm", "--entrypoint", "sh", image, "-c", _TOOLKIT_PROBE]
    )
    if code != 0:
        return ""
    line = output.strip().splitlines()
    return line[-1].strip() if line else ""


def _find_cann_image() -> tuple[str, str]:
    code, output = docker_cli.run(["images", "--format", "{{.Repository}}:{{.Tag}}"])
    if code != 0:
        return "", ""
    for image in output.splitlines():
        image = image.strip()
        if not image or image.endswith(":<none>") or image.startswith("local/"):
            continue
        toolkit = _toolkit_root(image)
        if toolkit:
            return image, toolkit
    return "", ""


def _select_npu_base(job_id: str, recipe):
    if recipe.dockerfile.name != "Dockerfile.npu":
        return recipe
    chosen = os.environ.get("AISERVER_FLASHRT_NPU_BASE", "").strip()
    if chosen in {"", "ubuntu:22.04"}:
        chosen = str(recipe.arguments.get("BASE_IMAGE") or "")
    if chosen in {"", "ubuntu:22.04"}:
        chosen = ""
    if chosen:
        if _ensure_image(job_id, chosen) != 0:
            return None
        toolkit = _toolkit_root(chosen)
        if not toolkit:
            _append(job_id, f"{chosen} 里没有 CANN 的 bisheng。昇腾内核需要带 CANN 的底包。")
            return None
    else:
        chosen, toolkit = _find_cann_image()
        if not chosen:
            _append(
                job_id,
                "昇腾内核要在带 CANN 的底包里编译，本机没有这种镜像。把带 bisheng 的镜像准备到本机，或设置 AISERVER_FLASHRT_NPU_BASE。",
            )
            return None
    _append(job_id, f"使用带 CANN 的底包：{chosen}")
    arguments = dict(recipe.arguments)
    arguments["BASE_IMAGE"] = chosen
    arguments["ASCEND_TOOLKIT_HOME"] = toolkit
    return replace(recipe, arguments=arguments)


def _run_build(job_id: str, recipe) -> int:
    if _prepare_sources(job_id, recipe) != 0:
        return 1
    recipe = _select_npu_base(job_id, recipe)
    if recipe is None:
        return 1
    if _ensure_bases(job_id, recipe.dockerfile.read_text(encoding="utf-8"), dict(recipe.arguments)) != 0:
        return 1
    for key, value in recipe.arguments.items():
        _append(job_id, f"构建参数 {key}={value}")
    return _docker_build(job_id, build_args(recipe))


def execute(job_id: str) -> None:
    job = _read(job_id)
    if job is None:
        return
    image = job["image"]
    try:
        if image_present(image) and not job.get("force"):
            _append(job_id, "镜像已在本机，跳过构建", "ready")
            return
        if job.get("force") and image_present(image):
            _append(job_id, "镜像已在本机，按重新构建再打一次。已有容器仍用旧镜像，重新部署后才会换上。")
        user_dir = user_context(image)
        if user_dir is not None:
            parent = user_base_image(user_dir)
            if not image_present(parent):
                base = recipes().get(parent)
                if base is not None:
                    _append(job_id, f"本机还没有基础镜像 {parent}，先构建它")
                    code = _run_build(job_id, base)
                    if code != 0:
                        _append(job_id, "基础镜像构建失败", "failed")
                        return
                elif parent.startswith("local/"):
                    _append(
                        job_id,
                        f"本机还没有基础镜像 {parent}。它不在交付台的构建列表里，请先把镜像准备到本机。",
                        "failed",
                    )
                    return
                elif _ensure_image(job_id, parent) != 0:
                    _append(job_id, "构建失败", "failed")
                    return
            dockerfile = (user_dir / "Dockerfile").read_text(encoding="utf-8")
            if _ensure_bases(job_id, dockerfile, {}) != 0:
                _append(job_id, "构建失败", "failed")
                return
            code = _docker_build(
                job_id,
                ["build", "--progress", "plain", "-f", str(user_dir / "Dockerfile"), "-t", image, str(user_dir)],
            )
        else:
            recipe = recipes().get(image)
            if recipe is None:
                _append(job_id, "没有这份镜像的构建方法", "failed")
                return
            code = _run_build(job_id, recipe)
        _append(job_id, "构建完成" if code == 0 else "构建失败", "ready" if code == 0 else "failed")
    except Exception as exc:
        _append(job_id, str(exc), "failed")


def start_image_pull(image: str, on_ready) -> dict:
    """本机没有这张镜像时从仓库拉取。成功后调用 on_ready。"""
    with _LOCK:
        for job in list_jobs(image):
            if job.get("action") == "pull" and job["status"] in {"queued", "running"}:
                return job
        job = {
            "id": "bld_" + uuid.uuid4().hex[:12],
            "image": image,
            "action": "pull",
            "status": "running",
            "force": False,
            "logs": [f"本机没有 {image}，正在从仓库拉取"],
            "createdAt": now_iso(),
            "updatedAt": now_iso(),
        }
        _write(job)
    if os.environ.get("AISERVER_BUILD_SYNC") == "1":
        _execute_pull(job["id"], on_ready)
        return _read(job["id"]) or job
    threading.Thread(target=_execute_pull, args=(job["id"], on_ready), daemon=True).start()
    return job


def _execute_pull(job_id: str, on_ready) -> None:
    job = _read(job_id)
    if job is None:
        return
    image = job["image"]
    try:
        if _ensure_image(job_id, image) != 0:
            _append(job_id, "拉取失败", "failed")
            return
        if not image_present(image):
            _append(job_id, "拉取结束，但本机仍然没有这张镜像", "failed")
            return
        on_ready()
    except Exception as exc:
        detail = getattr(exc, "detail", None)
        _append(job_id, str(detail or exc), "failed")
        return
    _append(job_id, "拉取完成，已登记", "ready")


def start_build(image: str, force: bool = False) -> dict:
    image = image.strip()
    if not image:
        raise HTTPException(status_code=400, detail="请指定要构建的镜像")
    if image not in recipes() and image not in set(known_images()):
        raise HTTPException(status_code=400, detail="未知镜像")
    with _LOCK:
        for job in list_jobs(image):
            if job["status"] in {"queued", "running"}:
                return job
        job = {
            "id": "bld_" + uuid.uuid4().hex[:12],
            "image": image,
            "status": "running",
            "force": bool(force),
            "logs": [f"准备重新构建 {image}" if force else f"准备构建 {image}"],
            "createdAt": now_iso(),
            "updatedAt": now_iso(),
        }
        _write(job)
    if os.environ.get("AISERVER_BUILD_SYNC") == "1":
        execute(job["id"])
        return _read(job["id"]) or job
    threading.Thread(target=execute, args=(job["id"],), daemon=True).start()
    return job


def _build_process_running(image: str) -> bool:
    needle = image.encode("utf-8")
    for cmdline in Path("/proc").glob("*/cmdline"):
        try:
            raw = cmdline.read_bytes()
        except OSError:
            continue
        if b"docker" in raw and b"build" in raw and needle in raw:
            return True
    return False


def _reap_running(job_id: str) -> None:
    job = _read(job_id)
    if job is None or job.get("status") != "running":
        return
    image = job["image"]
    if not any("服务重启后继续等待" in line for line in job.get("logs", [])):
        _append(job_id, "服务重启后继续等待这次构建。这次 Docker 输出仍要等结束才写入；之后新的构建会逐行显示。")
    while _build_process_running(image):
        time.sleep(2)
        latest = _read(job_id)
        if latest is None or latest.get("status") != "running":
            return
    if image_present(image):
        _append(job_id, "构建完成", "ready")
    else:
        _append(job_id, "构建失败", "failed")


def resume_orphans() -> None:
    for job in list_jobs():
        if job.get("status") != "running":
            continue
        threading.Thread(target=_reap_running, args=(job["id"],), daemon=True).start()
