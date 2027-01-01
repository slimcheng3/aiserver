"""内置镜像怎么构建。SAM 3 / GenPose2 / FlashRT / π0.5 310P 的推理代码在仓库 engines/*/upstream。"""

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


def detect_flashrt_soc() -> str:
    """本机 FlashRT NPU 编译目标：Ascend310P1 或 Ascend910B4。"""
    forced = os.environ.get("ASCEND_SOC_VERSION", "").strip()
    if forced:
        return forced
    chip = ascend_chip()
    if chip == "310p":
        return "Ascend310P1"
    if chip == "910":
        return "Ascend910B4"
    return "Ascend910B4"


def detect_flashrt_target() -> tuple[str, str]:
    """本机构建目标。默认构建架构 = 这台机器要跑的架构。可用环境变量覆盖。"""
    forced = os.environ.get("AISERVER_FLASHRT_GPU_ARCH", "").strip()
    nvidia = _nvidia_arch()
    npu = _has_npu()
    if npu and not nvidia:
        return "npu", forced or detect_flashrt_soc()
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
    # 驱动半坏时 npu-smi 可能超时/失败，但仍有设备节点或板卡标识。
    if Path("/dev/davinci0").exists() or Path("/dev/svm0").exists():
        return True
    if Path("/usr/local/Ascend/driver").is_dir() and _device_tree_chip() == "310p":
        return True
    if shutil.which("npu-smi") is None:
        return False
    try:
        completed = subprocess.run(
            ["npu-smi", "info"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0


# 按芯片 + 宿主机运行时主线选 CANN 底包。宿主机仍是 8.3 时不要用容器 CANN 9.1（OPP E30006）。
# CANN 8.5 起独立 nnrt 收编进 Toolkit。8.3 走 quay（国内拉 docker.io 常超时）；9.1 仍用 ascendai。
NPU_CANN_IMAGES = {
    "310p": {
        "8.3": "quay.io/ascend/cann:8.3.rc2-310p-ubuntu22.04-py3.11",
        "9.1": "ascendai/cann:9.1.0-310p-ubuntu22.04-py3.12-devel",
    },
    "910": {
        "8.3": "quay.io/ascend/cann:8.3.rc2-910-ubuntu22.04-py3.11",
        "9.1": "ascendai/cann:9.1.0-910b-ubuntu22.04-py3.12-devel",
    },
}
# (torch, torch-npu) — 与 CANN 官方配套表对齐。
NPU_TORCH_STACK = {
    "8.3": ("2.8.0", "2.8.0"),
    "9.1": ("2.12.0", "2.12.0.post2"),
}
_NPU_ROW = re.compile(r"^\|\s*\d+\s+(3\d{2}P\d*|910[A-Za-z]*\d*)\s*\|", re.MULTILINE)
_NNRT_VERSION = re.compile(r"^Version\s*=\s*([0-9]+(?:\.[0-9]+)*)", re.MULTILINE)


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


_NVIDIA_MODELS = ("5090", "5080", "4090", "4080", "4070", "3090", "3080")


def parse_nvidia_model(name: str) -> str:
    """从 nvidia-smi 的 GPU 名称里认型号，例如 4090、5090、Orin。认不出返回空。"""
    text = (name or "").upper().replace(" ", "")
    for token in _NVIDIA_MODELS:
        if token in text:
            return token
    if "ORIN" in text:
        return "Orin"
    if "THOR" in text:
        return "Thor"
    return ""


def ascend_model() -> str:
    """本机昇腾型号：310P 或 910B。认不出返回空。"""
    chip = ascend_chip()
    if chip == "310p":
        return "310P"
    if chip == "910":
        return "910B"
    return ""


def nvidia_gpu_name() -> str:
    if shutil.which("nvidia-smi") is None:
        return ""
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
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
    return line[0].strip() if line else ""


def nvidia_model() -> str:
    return parse_nvidia_model(nvidia_gpu_name())


def machine_model() -> str:
    """本机加速卡型号。昇腾优先于英伟达；都没有时返回空。"""
    if _has_npu() and not _nvidia_arch():
        return ascend_model()
    nvidia = nvidia_model()
    if nvidia:
        return nvidia
    if _has_npu():
        return ascend_model()
    return ""


def _device_tree_chip() -> str:
    model = Path("/proc/device-tree/model")
    if not model.is_file():
        return ""
    try:
        text = model.read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return ""
    if "ai station" in text or "310p" in text or "ascend310" in text:
        return "310p"
    return ""


@lru_cache(maxsize=1)
def ascend_chip() -> str:
    if shutil.which("npu-smi") is not None:
        try:
            completed = subprocess.run(
                ["npu-smi", "info"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                check=False,
            )
            chip = parse_ascend_chip(completed.stdout or "")
            if chip:
                return chip
        except (OSError, subprocess.TimeoutExpired):
            pass
    return _device_tree_chip()


@lru_cache(maxsize=1)
def host_nnrt_series() -> str:
    """宿主机运行时主线：8.3 / 9.1（默认）。可用 AISERVER_FLASHRT_NNRT_SERIES 覆盖。

    CANN 8.5 起独立 nnrt 收编进 Toolkit，因此 nnrt 缺失时改读 Toolkit runtime。
    """
    forced = os.environ.get("AISERVER_FLASHRT_NNRT_SERIES", "").strip()
    if forced in NPU_TORCH_STACK:
        return forced
    for path in (
        Path("/usr/local/Ascend/nnrt/latest/runtime/version.info"),
        Path("/usr/local/Ascend/nnrt/8.3.RC1/runtime/version.info"),
        Path("/usr/local/Ascend/cann/share/info/runtime/version.info"),
        Path("/usr/local/Ascend/ascend-toolkit/latest/share/info/runtime/version.info"),
    ):
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        match = _NNRT_VERSION.search(text)
        if not match:
            continue
        version = match.group(1)
        if version.startswith("8.3"):
            return "8.3"
        if version.startswith("8.5") or version.startswith("8.6") or version.startswith("9."):
            return "9.1"
    return "9.1"


def npu_torch_stack() -> tuple[str, str]:
    return NPU_TORCH_STACK[host_nnrt_series()]


def npu_base_image() -> str:
    chosen = os.environ.get("AISERVER_FLASHRT_NPU_BASE", "").strip()
    if chosen:
        return chosen
    chip = ascend_chip() or "310p"
    series = host_nnrt_series()
    by_chip = NPU_CANN_IMAGES.get(chip) or NPU_CANN_IMAGES["310p"]
    return by_chip.get(series) or by_chip["9.1"]


def recipes() -> dict[str, ImageRecipe]:
    root = repo_root()
    common = root / "engines" / "common"
    backend, arch = detect_flashrt_target()
    flashrt_file = "Dockerfile.npu" if backend == "npu" else "Dockerfile"
    flashrt_args = {"GPU_ARCH": arch}
    if backend == "npu":
        torch_ver, torch_npu_ver = npu_torch_stack()
        flashrt_args["SOC_VERSION"] = arch
        flashrt_args["BASE_IMAGE"] = npu_base_image()
        flashrt_args["TORCH_VERSION"] = torch_ver
        flashrt_args["TORCH_NPU_VERSION"] = torch_npu_ver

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
        recipe(
            "local/pi05-ascend-310p-engine:latest",
            "pi05-310p",
            {},
            {
                "upstream": root / "engines" / "pi05-310p" / "upstream" / "torch_models",
                "tokenizer": root / "engines" / "pi05-310p" / "tokenizer",
                "lerobot": root / "engines" / "pi05-310p" / "lerobot" / "src",
            },
            dockerfile="Dockerfile.npu",
            arguments={
                "BASE_IMAGE": npu_base_image(),
                "TORCH_VERSION": "2.8.0",
                "TORCH_NPU_VERSION": "2.8.0",
                "TORCHVISION_VERSION": "0.23.0",
            },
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
