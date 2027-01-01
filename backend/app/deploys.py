"""一个模型包一个容器。容器端口映射到宿主机端口，可指定或自动分配。"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

from fastapi import HTTPException

from app.config import data_root, repo_root
from app import docker_cli
from app.packaging import get_package
from app.runtimes import machine_hardware
from app.storage import now_iso
from app.usage import attach as attach_usage

# 昇腾容器常用设备节点。不存在的会跳过，避免 docker run 直接失败。
# 910 系列常见 /dev/devmm_svm；部分 310P 主机只暴露 /dev/svm0。
_ASCEND_DEVICES = (
    "/dev/davinci0",
    "/dev/davinci_manager",
    "/dev/devmm_svm",
    "/dev/svm0",
    "/dev/hisi_hdc",
    "/dev/ascend_manager",
    # AICPU OPP verification opens this node. Without it the container reports
    # E30006 even when the toolkit packages themselves are present.
    "/dev/upgrade",
)
_ASCEND_DRIVER = Path("/usr/local/Ascend/driver")
_ASCEND_ADDONS = Path("/usr/local/Ascend/add-ons")
_ASCEND_NNRT = Path("/usr/local/Ascend/nnrt")
_ASCEND_HOST_FILES = (
    Path("/etc/hdcBasic.cfg"),
    Path("/etc/ascend_install.info"),
)
_ASCEND_HAL_CANDIDATES = (
    _ASCEND_DRIVER / "lib64" / "driver" / "libascend_hal.so",
    _ASCEND_DRIVER / "lib64" / "libascend_hal.so",
)


def _dir() -> Path:
    path = data_root() / "deploys"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _path(package_id: str) -> Path:
    return _dir() / f"{package_id}.json"


def _write(record: dict) -> dict:
    record["updatedAt"] = now_iso()
    _path(record["packageId"]).write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return record


def _read(package_id: str) -> dict | None:
    path = _path(package_id)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _container_running(name: str) -> bool:
    code, output = docker_cli.run(["inspect", "-f", "{{.State.Running}}", name])
    return code == 0 and output.strip().lower() == "true"


def _mark_exited(record: dict) -> dict:
    name = str(record.get("container") or "")
    _, logs = docker_cli.run(["logs", "--tail", "80", name]) if name else (1, "")
    record["status"] = "failed"
    record["endpoint"] = None
    if logs:
        for line in logs.splitlines():
            record["logs"].append(line)
    record["logs"].append("容器已退出")
    return _write(record)


def _sync(record: dict) -> dict:
    if record.get("status") != "running" or record.get("target") != "local":
        return record
    name = str(record.get("container") or "")
    if not name:
        return record
    try:
        alive = _container_running(name)
    except RuntimeError as exc:
        record["status"] = "failed"
        record["endpoint"] = None
        record["logs"].append(str(exc))
        return _write(record)
    if alive:
        return record
    return _mark_exited(record)


def list_deploys() -> list[dict]:
    records = []
    for path in _dir().glob("pkg_*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        records.append(_sync(record))
    records.sort(key=lambda item: item.get("updatedAt", ""), reverse=True)
    attach_usage(records)
    return records


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("0.0.0.0", 0))
        return int(sock.getsockname()[1])


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("0.0.0.0", port))
        except OSError:
            return False
    return True


def _pick_host_port(requested: int | None) -> tuple[int, str]:
    if requested is None:
        port = _free_port()
        return port, f"宿主机端口 {port}（自动分配）"
    if not _port_free(requested):
        raise HTTPException(status_code=400, detail=f"宿主机端口 {requested} 已被占用")
    return requested, f"宿主机端口 {requested}（指定）"


def _container(package_id: str) -> str:
    return f"aiserver-{package_id}"


def _endpoint(protocol: str, port: int) -> str:
    scheme = "ws" if protocol == "websocket" else "http"
    return f"{scheme}://127.0.0.1:{port}"


def _weight_path(weight: dict) -> str:
    path = str(weight.get("path") or weight.get("localPath") or "")
    if path:
        return path
    return str(weight.get("uri") or "")


def _is_remote(weight: dict) -> bool:
    return weight.get("source") == "s3" or _weight_path(weight).startswith("s3://")


def _host_path(weight: dict) -> Path:
    raw = _weight_path(weight)
    if not raw or raw.startswith("s3://"):
        raise HTTPException(status_code=400, detail=f"{weight.get('role') or '权重'} 没有本机路径")
    path = Path(raw)
    if not path.exists():
        raise HTTPException(status_code=400, detail=f"本机路径不存在：{path}")
    return path


def pipeline_beside(path: Path) -> Path | None:
    folder = path if path.is_dir() else path.parent
    found = folder / "pipeline.py"
    return found if found.is_file() else None


def _accelerator_count(engine: dict) -> int:
    resources = engine.get("resources") or {}
    if "accelerators" in resources:
        return int(resources.get("accelerators") or 0)
    return int(resources.get("gpu") or 1)


def _container_weights(engine: dict) -> str:
    path = str(engine.get("weightsPath") or "/weights/checkpoint").strip()
    if not path.startswith("/") or path == "/" or ".." in path.split("/"):
        raise HTTPException(status_code=400, detail="engine.weightsPath 不合法")
    return path


def _mounts(weights: list[dict], weights_path: str) -> tuple[list[tuple], str, str | None]:
    primary = next((item for item in weights if item.get("role") != "cad"), weights[0])
    host = _host_path(primary)
    pipeline = pipeline_beside(host)
    mounts: list[tuple[str, str]] = [(_docker_path(host), weights_path)]
    container_weights = weights_path
    used = {primary.get("role")}
    for weight in weights:
        if weight.get("role") in used:
            continue
        extra = _host_path(weight)
        target = "/weights/roles/" + str(weight.get("role"))
        mounts.append((_docker_path(extra if extra.is_dir() else extra.parent), target))
        used.add(weight.get("role"))
    return mounts, container_weights, str(pipeline) if pipeline else None


def _docker_path(path: Path) -> str:
    return path.resolve().as_posix()


def _flashrt_npu_loader_mounts() -> list[tuple[str, str]]:
    """Overlay the NPU kernel loaders so libruntime symbols stay visible.

    The shipped vector library leaves rtFunctionRegister undefined. torch_npu
    loads libruntime with RTLD_LOCAL, so the unpatched image fails at CDLL.
    """
    root = repo_root() / "engines" / "flashrt" / "upstream" / "flash_rt" / "npu" / "core"
    names = ("native_kernels.py", "gu_int8.py", "decode_attention.py", "decoder_int8.py", "linear.py")
    mounts: list[tuple[str, str]] = []
    for name in names:
        path = root / name
        if path.is_file():
            mounts.append((_docker_path(path), f"/opt/flashrt/flash_rt/npu/core/{name}"))
    return mounts


def _flashrt_npu_model_mounts() -> list[tuple[str, str]]:
    """Overlay Pi0.5 model code that 310P CANN cannot run as shipped."""
    root = repo_root() / "engines" / "flashrt" / "upstream" / "flash_rt" / "npu" / "models" / "pi05"
    names = ("fast.py", "quantization.py", "attention.py", "captured.py")
    mounts: list[tuple[str, str]] = []
    for name in names:
        path = root / name
        if path.is_file():
            mounts.append((_docker_path(path), f"/opt/flashrt/flash_rt/npu/models/pi05/{name}"))
    return mounts


def _flashrt_tokenizer_mount() -> list[tuple[str, str]]:
    """The NPU image was built without the PaliGemma tokenizer file."""
    path = repo_root() / "engines" / "flashrt" / "paligemma_tokenizer.model"
    if not path.is_file():
        return []
    return [(_docker_path(path), "/root/.cache/flash_rt/paligemma_tokenizer.model")]


def _weight_dtype(path: Path) -> str | None:
    name = path.name.lower()
    for quant in ("fp16", "bf16", "int8"):
        if name.endswith(f"-{quant}.pt") or name.endswith(f"-{quant}.pth"):
            return quant
    return None


def _ascend_hal() -> Path | None:
    for path in _ASCEND_HAL_CANDIDATES:
        if path.is_file():
            return path
    return None


def _ascend_recovery_dir() -> Path | None:
    folder = data_root() / "ascend-recovery"
    if (folder / "libascend_hal.so").is_file():
        return folder
    return None


def _ascend_recovery_mounts() -> list[str]:
    """Expose recovered userspace libs without rewriting a read-only driver mount."""
    recovery = _ascend_recovery_dir()
    if recovery is None:
        return []
    args = ["-v", f"{recovery.resolve().as_posix()}:/opt/ascend-recovery:ro"]
    entry = repo_root() / "engines" / "flashrt" / "entrypoint-npu.sh"
    if entry.is_file():
        args.extend(["-v", f"{entry.resolve().as_posix()}:/opt/engine/entrypoint-npu.sh:ro"])
    return args


def _ascend_host_notes() -> list[str]:
    """部署前快速检查昇腾宿主机是否可用，只写日志不硬拦（设备节点仍可能存在）。"""
    notes: list[str] = []
    if not Path("/dev/davinci0").exists():
        notes.append("警告：本机没有 /dev/davinci0，昇腾容器很可能起不来")
        return notes
    if _ascend_hal() is None:
        if _ascend_recovery_dir() is not None:
            notes.append("警告：宿主机驱动目录缺少 libascend_hal.so，将改用 data/ascend-recovery 里捞回的用户态库")
        else:
            notes.append("警告：宿主机缺少 libascend_hal.so，torch_npu 会导入失败。请用板卡原厂驱动包恢复，见 engines/flashrt/NPU_310P.md")
    upgrade_lib = _ASCEND_DRIVER / "lib64" / "driver" / "libascend_drvupgrade.so"
    if not upgrade_lib.is_file():
        if _ascend_recovery_dir() is not None and (_ascend_recovery_dir() / "libascend_drvupgrade.so").is_file():
            notes.append("警告：宿主机缺少 libascend_drvupgrade.so，将改用 data/ascend-recovery 里捞回的用户态库")
        else:
            notes.append("警告：宿主机缺少 libascend_drvupgrade.so，AICPU OPP 校验会失败（E30006）")
    if shutil.which("npu-smi") is None:
        notes.append("警告：本机没有 npu-smi")
        return notes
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
        notes.append(
            "警告：npu-smi 无响应。若本机是 OPI AI Station（内核 5.10.0+），"
            "请用板卡原厂 Ascend-hdk-310p 驱动包恢复，见 engines/flashrt/NPU_310P.md"
        )
        return notes
    text = (completed.stdout or "") + (completed.stderr or "")
    if completed.returncode != 0 or "dcmi module initialize failed" in text or "Failed to obtain" in text:
        notes.append(
            "警告：npu-smi 失败（常见 dcmi -8010）。不要用 apt 的通用 ascend310p-driver；"
            "请按 engines/flashrt/scripts/recover_opi_ai_station_driver.sh 用原厂 .run 恢复"
        )
    return notes


def _accelerator_args(count: int) -> list[str]:
    """按本机加速卡挂载设备。昇腾没有 NVIDIA Container Toolkit，不能用 --gpus。"""
    if count <= 0:
        return []
    if machine_hardware() != "ascend":
        return ["--gpus", "all"]
    args: list[str] = [
        "-e",
        "ASCEND_VISIBLE_DEVICES=0",
        "-e",
        "FLASHRT_HARDWARE=npu",
    ]
    # 310P has no native transposed decode-attention (no Fixpipe); use vendor IFA.
    from app.images import ascend_chip

    if ascend_chip() == "310p":
        args.extend(["-e", "FLASHRT_NPU_TRANSPOSED_ATTENTION=0"])

    for device in _ASCEND_DEVICES:
        if Path(device).exists():
            args.extend(["--device", device])
    if _ascend_hal() is not None and _ASCEND_DRIVER.is_dir():
        args.extend(["-v", f"{_ASCEND_DRIVER.resolve().as_posix()}:/usr/local/Ascend/driver:ro"])
        args.extend(_ascend_recovery_mounts())
    elif _ascend_recovery_dir() is not None:
        recovery = _ascend_recovery_dir()
        assert recovery is not None
        args.extend(["-v", f"{recovery.resolve().as_posix()}:/usr/local/Ascend/driver/lib64/driver:ro"])
        args.extend(["-v", f"{recovery.resolve().as_posix()}:/usr/local/Ascend/driver/lib64/common:ro"])
    elif _ASCEND_DRIVER.is_dir():
        args.extend(["-v", f"{_ASCEND_DRIVER.resolve().as_posix()}:/usr/local/Ascend/driver:ro"])
        args.extend(_ascend_recovery_mounts())
    if _ASCEND_ADDONS.is_dir():
        args.extend(["-v", f"{_ASCEND_ADDONS.resolve().as_posix()}:/usr/local/Ascend/add-ons:ro"])
    # 挂载宿主机 nnrt 作后备；AICPU 路径由 entrypoint 优先选容器 toolkit
    # （与镜像 CANN 主线一致）。仅当显式需要 host OPP 时再设 ASCEND_AICPU_PATH。
    if _ASCEND_NNRT.is_dir():
        args.extend(["-v", f"{_ASCEND_NNRT.resolve().as_posix()}:/usr/local/Ascend/nnrt:ro"])
    # HDC reads /etc/hdcBasic.cfg. Without it the container falls back to PCIe
    # and retries "set service level failed" while the NPU never comes up.
    for path in _ASCEND_HOST_FILES:
        if path.is_file():
            args.extend(["-v", f"{path.as_posix()}:{path.as_posix()}:ro"])
    forced_aicpu = os.environ.get("AISERVER_ASCEND_AICPU_PATH", "").strip()
    if forced_aicpu:
        args.extend(["-e", f"ASCEND_AICPU_PATH={forced_aicpu}"])
    if not any(arg == "--device" for arg in args):
        raise HTTPException(
            status_code=400,
            detail="检测到昇腾，但本机没有 /dev/davinci* 设备节点，无法挂进容器",
        )
    return args


def _run_args(
    record: dict,
    mounts: list[tuple],
    container_weights: str,
    start_cmd: list[str] | None = None,
) -> list[str]:
    args = [
        "run",
        "-d",
        "--name",
        record["container"],
        "-p",
        f"{record['hostPort']}:{record['containerPort']}",
        "-e",
        f"PORT={record['containerPort']}",
        "-e",
        f"WEIGHTS_PATH={container_weights}",
    ]
    for key, value in (record.get("env") or {}).items():
        args.extend(["-e", f"{key}={value}"])
    args.extend(_accelerator_args(int(record.get("accelerators") or record.get("gpu") or 0)))
    if "vllm" in str(record.get("image") or ""):
        args.extend(["--ipc", "host"])
    for item in mounts:
        host, container = item[0], item[1]
        mode = item[2] if len(item) > 2 else "ro"
        args.extend(["-v", f"{host}:{container}:{mode}"])
    args.append(record["image"])
    if start_cmd:
        args.extend(start_cmd)
    return args


def deploy(package_id: str, host_port: int | None = None) -> dict:
    view = get_package(package_id)
    manifest = view.manifest
    engine = manifest["engine"]
    weights = manifest["weights"]
    existing = _read(package_id)
    if existing:
        existing = _sync(existing)
    if existing and existing.get("status") == "running":
        return existing
    if any(_is_remote(weight) for weight in weights):
        raise HTTPException(status_code=400, detail="本机部署使用本机路径，不能用 S3 地址")
    code, output = docker_cli.run(["image", "inspect", engine["image"]])
    if code != 0:
        detail = output or "镜像还没构建"
        raise HTTPException(status_code=400, detail=f"镜像还没构建：{engine['image']}。{detail}")
    mounts, container_weights, pipeline = _mounts(weights, _container_weights(engine))
    host_port, port_note = _pick_host_port(host_port)
    logs = [f"使用已有镜像 {engine['image']}，不再构建", port_note]
    if machine_hardware() == "ascend":
        logs.extend(_ascend_host_notes())
    record = {
        "packageId": package_id,
        "name": manifest["metadata"]["name"],
        "target": "local",
        "status": "running",
        "image": engine["image"],
        "protocol": engine["protocol"],
        "healthPath": engine.get("healthPath") or "/health",
        "containerPort": engine["port"],
        "hostPort": host_port,
        "endpoint": _endpoint(engine["protocol"], host_port),
        "container": _container(package_id),
        "pipeline": pipeline,
        "command": [],
        "logs": logs,
        "accelerators": _accelerator_count(engine),
        "env": dict(engine.get("env") or {}),
        "createdAt": now_iso(),
    }
    dtype = _weight_dtype(Path(mounts[0][0])) if mounts else None
    if dtype:
        record["env"]["WEIGHT_DTYPE"] = dtype
        serve = repo_root() / "engines" / "sam3" / "serve.py"
        if serve.is_file() and "sam3" in str(engine.get("image") or ""):
            mounts.append((_docker_path(serve), "/opt/engine/serve.py"))
            record["logs"].append(f"权重是 {dtype}，加载后按这个精度放进显存")
    if pipeline:
        record["logs"].append(f"权重旁有 pipeline.py，容器里优先使用它：{pipeline}")
    if "flashrt" in str(engine.get("image") or ""):
        mounts.extend(_flashrt_tokenizer_mount())
    if machine_hardware() == "ascend" and "flashrt" in str(engine.get("image") or ""):
        mounts.extend(_flashrt_npu_loader_mounts())
        mounts.extend(_flashrt_npu_model_mounts())
    if "pi05-ascend-310p" in str(engine.get("image") or ""):
        cache = data_root() / "pi05-310p-cache"
        cache.mkdir(parents=True, exist_ok=True)
        mounts.append((_docker_path(cache), "/var/cache/pi05-torchair", "rw"))
        record["env"]["TASK_QUEUE_ENABLE"] = "0"
        record["logs"].append("310P 图缓存写到 data/pi05-310p-cache，首次加载会编译 TorchAir 图")
    args = _run_args(record, mounts, container_weights, list(engine.get("command") or []))
    record["command"] = ["docker", *args]
    docker_cli.run(["rm", "-f", record["container"]])
    code, output = docker_cli.run(args)
    record["logs"].append(output or "容器已启动")
    if code != 0:
        record["status"] = "failed"
        record["endpoint"] = None
        return _write(record)
    written = _write(record)
    return _sync(written)


def _live(package_id: str) -> dict:
    get_package(package_id)
    record = _read(package_id)
    if record:
        record = _sync(record)
    if not record or record.get("status") != "running" or not record.get("endpoint"):
        raise HTTPException(status_code=400, detail="这份模型包还没有在本机运行")
    return record


def _request(method: str, url: str, payload: dict | None, timeout: float) -> tuple[int, dict]:
    data = None
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
            body = json.loads(raw) if raw else {}
            if not isinstance(body, dict):
                body = {"result": body}
            return int(response.status), body
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        detail: object = raw or exc.reason
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and "detail" in parsed:
                detail = parsed["detail"]
            elif isinstance(parsed, dict):
                detail = parsed
        except json.JSONDecodeError:
            pass
        raise HTTPException(status_code=int(exc.code), detail=detail) from exc
    except urllib.error.URLError as exc:
        raise HTTPException(status_code=502, detail=f"连不上容器：{exc.reason}") from exc
    except OSError as exc:
        raise HTTPException(status_code=503, detail=f"服务还在加载权重，稍后再做健康检查或推理：{exc}") from exc
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=502, detail="容器返回的不是 JSON") from exc


def _http_base(endpoint: str) -> str:
    """Health checks use HTTP even when the inference entry is a WebSocket."""
    if endpoint.startswith("ws://"):
        return "http://" + endpoint[len("ws://"):]
    if endpoint.startswith("wss://"):
        return "https://" + endpoint[len("wss://"):]
    return endpoint


def probe(package_id: str) -> dict:
    record = _live(package_id)
    path = str(record.get("healthPath") or "/health")
    if not path.startswith("/"):
        path = "/" + path
    base = _http_base(str(record["endpoint"]).rstrip("/"))
    _status, body = _request("GET", f"{base}{path}", None, 10)
    return {"ok": True, "endpoint": record["endpoint"], "body": body}


def call_chat(package_id: str, prompt: str, max_tokens: int = 256, temperature: float = 0) -> dict:
    record = _live(package_id)
    if "vllm" not in str(record.get("image") or ""):
        raise HTTPException(status_code=400, detail="这个运行时不是 OpenAI 接口，请用页面上的 /infer 测试")
    base = str(record["endpoint"]).rstrip("/")
    _status, models = _request("GET", f"{base}/v1/models", None, 10)
    rows = models.get("data") if isinstance(models.get("data"), list) else []
    model_id = rows[0].get("id") if rows and isinstance(rows[0], dict) else None
    if not model_id:
        raise HTTPException(status_code=502, detail="容器没有返回可用模型")
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    _status, body = _request("POST", f"{base}/v1/chat/completions", payload, 180)
    return body


def call_infer(package_id: str, payload: dict) -> dict:
    record = _live(package_id)
    if "vllm" in str(record.get("image") or ""):
        raise HTTPException(
            status_code=400,
            detail="这个运行时是官方 OpenAI 接口，请直连 /v1/chat/completions，不要走 /infer",
        )
    if str(record.get("protocol") or "http") != "http":
        raise HTTPException(status_code=400, detail="这个测试页只转发 HTTP /infer")
    _status, body = _request("POST", f"{str(record['endpoint']).rstrip('/')}/infer", payload, 300)
    return body


def stop(package_id: str) -> dict:
    view = get_package(package_id)
    record = _read(package_id)
    if record is None:
        raise HTTPException(status_code=404, detail="这份模型包还没有部署")
    if record.get("container"):
        code, output = docker_cli.run(["rm", "-f", record["container"]])
        record["logs"].append(output or "已停止")
        if code != 0:
            record["status"] = "failed"
            return _write(record)
    record["status"] = "stopped"
    record["endpoint"] = None
    record["logs"].append("已停止。镜像和权重仍留在本机。")
    record["name"] = view.manifest["metadata"]["name"]
    return _write(record)
