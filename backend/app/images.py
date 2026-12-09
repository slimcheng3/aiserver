"""内置镜像怎么构建。SAM 3 / GenPose2 / FlashRT 的推理代码在仓库 engines/*/upstream。"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from app.config import data_root, repo_root


@dataclass(frozen=True)
class ImageRecipe:
    image: str
    dockerfile: Path
    context: Path
    contexts: dict[str, Path]
    required: dict[str, Path]
    clones: dict[str, str]
    arguments: dict[str, str] = field(default_factory=dict)


def detect_flashrt_target() -> tuple[str, str]:
    """本机构建目标。默认构建架构 = 这台机器要跑的架构。可用环境变量覆盖。"""
    forced = os.environ.get("AISERVER_FLASHRT_GPU_ARCH", "").strip()
    nvidia = _nvidia_arch()
    npu = _has_npu()
    if npu and not nvidia:
        return "npu", forced or os.environ.get("ASCEND_SOC_VERSION", "Ascend910B4")
    if forced:
        return "cuda", forced
    if nvidia:
        return "cuda", nvidia
    return "cuda", "89"


def _nvidia_arch() -> str:
    if shutil.which("nvidia-smi") is None:
        return ""
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if completed.returncode != 0:
        return ""
    line = (completed.stdout or "").splitlines()
    if not line:
        return ""
    cap = line[0].strip()
    if "." in cap:
        major, _, minor = cap.partition(".")
        if major.isdigit() and minor[:1].isdigit():
            return f"{major}{minor[0]}"
    digits = "".join(ch for ch in cap if ch.isdigit())
    return digits


def _has_npu() -> bool:
    if shutil.which("npu-smi") is None:
        return False
    try:
        completed = subprocess.run(
            ["npu-smi", "info"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0


# 按芯片系列选 CANN 底包。910 的 tag 还没在仓库外验证，用前先确认它能拉到。
NPU_CANN_IMAGES = {
    "310p": "ascendai/cann:9.1.0-310p-ubuntu22.04-py3.12-devel",
    "910": "ascendai/cann:9.1.0-910b-ubuntu22.04-py3.12-devel",
}
_NPU_ROW = re.compile(r"^\|\s*\d+\s+(3\d{2}P\d*|910[A-Za-z]*\d*)\s*\|", re.MULTILINE)


def parse_ascend_chip(text: str) -> str:
    """从 npu-smi info 的表格里认芯片系列：310p 或 910。认不出返回空。"""
    match = _NPU_ROW.search(text)
    if not match:
        return ""
    name = match.group(1).upper()
    if name.startswith("310P"):
        return "310p"
    if name.startswith("910"):
        return "910"
    return ""


@lru_cache(maxsize=1)
def ascend_chip() -> str:
    if shutil.which("npu-smi") is None:
        return ""
    try:
        completed = subprocess.run(
            ["npu-smi", "info"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return parse_ascend_chip(completed.stdout or "")


def npu_base_image() -> str:
    chosen = os.environ.get("AISERVER_FLASHRT_NPU_BASE", "").strip()
    if chosen:
        return chosen
    # 认不出芯片时保留原来的 310P 底包，行为不变。
    return NPU_CANN_IMAGES.get(ascend_chip(), NPU_CANN_IMAGES["310p"])


def recipes() -> dict[str, ImageRecipe]:
    root = repo_root()
    common = root / "engines" / "common"
    backend, arch = detect_flashrt_target()
    flashrt_file = "Dockerfile.npu" if backend == "npu" else "Dockerfile"
    flashrt_args = {"GPU_ARCH": arch}
    if backend == "npu":
        flashrt_args["SOC_VERSION"] = arch
        flashrt_args["BASE_IMAGE"] = npu_base_image()

    def recipe(
        image: str,
        folder: str,
        contexts: dict[str, Path],
        required: dict[str, Path],
        clones: dict[str, str] | None = None,
        dockerfile: str = "Dockerfile",
        arguments: dict[str, str] | None = None,
    ) -> ImageRecipe:
        return ImageRecipe(
            image=image,
            dockerfile=root / "engines" / folder / dockerfile,
            context=root / "engines" / folder,
            contexts=contexts,
            required=required,
            clones=clones or {},
            arguments=arguments or {},
        )

    items = [
        recipe("local/base-cuda128-torch:latest", "base", {"common": common}, {}),
        recipe("local/sam3-engine:latest", "sam3", {"common": common}, {}),
        recipe(
            "local/sam3-ascend-engine:latest",
            "sam3",
            {"common": common},
            {},
            dockerfile="Dockerfile.npu",
            arguments={"BASE_IMAGE": npu_base_image()},
        ),
        recipe(
            "local/genpose2-engine:latest",
            "genpose2",
            {"common": common},
            {"dinov2": root / "engines" / "genpose2" / "torch-hub" / "facebookresearch_dinov2_main"},
        ),
        recipe("local/vllm-engine:latest", "vllm", {}, {}),
        recipe(
            "local/flashrt-engine:latest",
            "flashrt",
            {"common": common},
            {},
            dockerfile=flashrt_file,
            arguments=flashrt_args,
        ),
    ]
    return {item.image: item for item in items}


_NAMED_COPY = re.compile(
    r"^COPY\s+--from=(?P<name>[A-Za-z0-9_.-]+)\s+(?P<src>\S+)\s+(?P<dest>\S+)\s*$"
)


def supports_named_context() -> bool:
    """Docker 23 之前的 docker build 没有 --build-context。"""
    try:
        completed = subprocess.run(
            ["docker", "build", "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    text = (completed.stdout or "") + (completed.stderr or "")
    return "--build-context" in text


def build_args(recipe: ImageRecipe) -> list[str]:
    if recipe.contexts and not supports_named_context():
        return _legacy_build_args(recipe)
    args = ["build", "--progress", "plain", "-f", str(recipe.dockerfile), "-t", recipe.image]
    for name, path in recipe.contexts.items():
        args.extend(["--build-context", f"{name}={path}"])
    for key, value in recipe.arguments.items():
        args.extend(["--build-arg", f"{key}={value}"])
    args.append(str(recipe.context))
    return args


def _legacy_build_args(recipe: ImageRecipe) -> list[str]:
    stage = _stage_legacy_context(recipe)
    args = ["build", "--progress", "plain", "-f", str(stage / recipe.dockerfile.name), "-t", recipe.image]
    for key, value in recipe.arguments.items():
        args.extend(["--build-arg", f"{key}={value}"])
    args.append(str(stage))
    return args


def _stage_legacy_context(recipe: ImageRecipe) -> Path:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", recipe.image)
    stage = data_root() / "run" / "build-context" / slug
    if stage.exists():
        shutil.rmtree(stage)
    stage.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(recipe.context, stage, symlinks=True, copy_function=_link_or_copy)
    folders: dict[str, str] = {}
    for name, path in recipe.contexts.items():
        folder = name if not (stage / name).exists() else f".ctx-{name}"
        shutil.copytree(path, stage / folder, symlinks=True, copy_function=_link_or_copy)
        folders[name] = folder
    dockerfile = stage / recipe.dockerfile.name
    dockerfile.write_text(
        _rewrite_named_copies(dockerfile.read_text(encoding="utf-8"), folders),
        encoding="utf-8",
    )
    _allow_staged_dirs(stage, list(folders.values()))
    return stage


def _link_or_copy(src: str, dst: str) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _rewrite_named_copies(text: str, folders: dict[str, str]) -> str:
    rewritten: list[str] = []
    for raw in text.splitlines():
        match = _NAMED_COPY.match(raw.strip())
        if match and match.group("name") in folders:
            src = match.group("src").lstrip("/")
            rewritten.append(f"COPY {folders[match.group('name')]}/{src} {match.group('dest')}")
        else:
            rewritten.append(raw)
    return "\n".join(rewritten) + "\n"


def _allow_staged_dirs(stage: Path, folders: list[str]) -> None:
    ignore = stage / ".dockerignore"
    if not ignore.is_file():
        return
    lines = ignore.read_text(encoding="utf-8").splitlines()
    if "*" not in {line.strip() for line in lines}:
        return
    existing = {line.strip() for line in lines}
    extra: list[str] = []
    for folder in folders:
        for rule in (f"!{folder}", f"!{folder}/**"):
            if rule not in existing:
                extra.append(rule)
    if extra:
        ignore.write_text("\n".join([*lines, *extra]) + "\n", encoding="utf-8")
