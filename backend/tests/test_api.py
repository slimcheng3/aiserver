from __future__ import annotations

import hashlib
import io
import json
import socket
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app


def client_with(tmp_path: Path, monkeypatch) -> TestClient:
    monkeypatch.setenv("AISERVER_DATA", str(tmp_path))
    return TestClient(app)


def remember_tag(args: list[str], present: set[str]) -> tuple[int, str] | None:
    if args and args[0] == "pull":
        return 0, "pulled"
    if args and args[0] == "tag" and len(args) >= 3:
        present.add(args[2])
        return 0, ""
    if args[:2] == ["image", "inspect"]:
        return (0, "ok") if args[-1] in present else (1, "absent")
    return None


def patch_docker(monkeypatch, run_fn) -> None:
    monkeypatch.setattr("app.docker_cli.run", run_fn)

    def stream(args, on_line, cwd=None):
        code, output = run_fn(args, cwd)
        if output:
            for line in output.splitlines():
                on_line(line)
        return code

    monkeypatch.setattr("app.docker_cli.stream", stream)


def test_catalog_has_four_models(tmp_path: Path, monkeypatch) -> None:
    client = client_with(tmp_path, monkeypatch)
    response = client.get("/api/models")
    assert response.status_code == 200
    models = {item["id"]: item for item in response.json()}
    assert set(models) == {"sam3", "genpose2", "pi05", "qwen"}
    assert models["sam3"]["artifacts"][0]["role"] == "checkpoint"
    assert models["pi05"]["engine"]["protocol"] == "websocket"
    assert models["qwen"]["artifacts"][0]["role"] == "model_dir"
    assert models["pi05"]["displayName"] == "π0.5"
    assert models["sam3"]["engine"]["codeRef"] == "engines/sam3"
    assert models["genpose2"]["engine"]["codeRef"] == "engines/genpose2"
    assert models["pi05"]["engine"]["image"] == "local/flashrt-engine:latest"
    assert models["pi05"]["engine"]["codeRef"] == "engines/flashrt"
    assert models["qwen"]["engine"]["image"] == "local/vllm-engine:latest"
    assert models["qwen"]["engine"]["codeRef"] == "engines/vllm"
    assert models["qwen"]["engine"]["port"] == 8000
    assert models["qwen"]["engine"]["weightsPath"] == "/weights/checkpoint"
    assert models["qwen"]["engine"]["command"][:2] == ["--model", "/weights/checkpoint"]
    assert "--gpu-memory-utilization" in models["qwen"]["engine"]["command"]
    assert models["sam3"]["engine"]["models"] == ["sam3"]
    assert models["sam3"]["engine"]["hardware"] == "nvidia"
    assert models["sam3"]["engines"][0]["image"] == "local/sam3-ascend-engine:latest"
    assert models["sam3"]["engines"][0]["hardware"] == "ascend"
    assert models["pi05"]["engines"][0]["image"] == "local/pi05-ascend-310p-engine:latest"
    assert models["pi05"]["engines"][0]["hardware"] == "ascend"
    assert models["pi05"]["engines"][0]["hardwareModels"] == ["310P"]
    assert models["pi05"]["engines"][0]["protocol"] == "websocket"
    assert models["sam3"]["engine"]["weightQuants"] == ["fp16", "bf16", "int8"]
    assert "awq" in models["qwen"]["engine"]["weightQuants"]
    assert models["genpose2"]["artifacts"][1]["quantized"] is False


def test_local_weight_becomes_package(tmp_path: Path, monkeypatch) -> None:
    library = tmp_path / "library" / "local"
    library.mkdir(parents=True)
    payload = b"not-a-real-weight"
    (library / "demo.pt").write_bytes(payload)
    client = client_with(tmp_path, monkeypatch)

    assets = client.get("/api/weights").json()
    assert assets[0]["id"] == "local:demo.pt"
    assert assets[0]["sha256"] == hashlib.sha256(payload).hexdigest()

    created = client.post(
        "/api/packages",
        json={
            "modelId": "sam3",
            "name": "车间分割",
            "version": "1.0.0",
            "description": "本地权重",
            "weights": [{"role": "checkpoint", "assetId": "local:demo.pt", "quant": "fp16"}],
            "engine": _engine(),
        },
    )
    assert created.status_code == 200
    manifest = created.json()["manifest"]
    assert manifest["apiVersion"] == "aiserver.modelpackage/v1"
    assert manifest["model"]["id"] == "sam3"
    assert manifest["weights"][0]["path"].endswith("demo.pt")
    assert set(manifest) == {"apiVersion", "kind", "metadata", "model", "engine", "weights"}
    assert manifest["model"] == {"id": "sam3"}
    assert manifest["engine"]["image"] == "local/sam3-engine:latest"
    assert manifest["engine"]["weightsPath"] == "/weights/checkpoint"
    assert manifest["engine"]["resources"]["accelerators"] == 1
    assert manifest["engine"]["resources"]["acceleratorMemoryGi"] == 24
    pkg_id = manifest["metadata"]["id"]
    assert (tmp_path / "packages" / pkg_id / "manifest.json").exists()

    listed = client.get("/api/packages")
    assert listed.status_code == 200
    assert listed.json()[0]["manifest"]["metadata"]["id"] == pkg_id

    removed = client.delete(f"/api/packages/{pkg_id}")
    assert removed.status_code == 200
    assert client.get(f"/api/packages/{pkg_id}").status_code == 404


def test_manifest_download_can_include_local_weights(tmp_path: Path, monkeypatch) -> None:
    library = tmp_path / "library" / "local"
    library.mkdir(parents=True)
    (library / "demo.pt").write_bytes(b"file-weight")
    folder = tmp_path / "hf"
    (folder / "sub").mkdir(parents=True)
    (folder / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
    (folder / "sub" / "w.bin").write_bytes(b"dir-weight")
    client = client_with(tmp_path, monkeypatch)

    created = client.post(
        "/api/packages",
        json={
            "modelId": "sam3",
            "name": "车间分割",
            "version": "1",
            "description": "",
            "weights": [{"role": "checkpoint", "assetId": "local:demo.pt", "quant": "fp16"}],
            "engine": _engine(),
        },
    )
    pkg_id = created.json()["manifest"]["metadata"]["id"]
    plain = client.get(f"/api/packages/{pkg_id}/manifest")
    assert plain.status_code == 200
    assert plain.headers["content-type"].startswith("application/json")
    assert plain.content.startswith(b"{")
    assert json.loads(plain.content)["weights"][0]["path"].endswith("demo.pt")
    forced = client.get(f"/api/packages/{pkg_id}/manifest", params={"weights": "1"})
    assert forced.status_code == 200
    assert forced.headers["content-type"].startswith("application/json")
    assert forced.content.startswith(b"{")

    bundled = client.get(f"/api/packages/{pkg_id}/archive")
    assert bundled.status_code == 200
    assert bundled.headers["content-type"].startswith("application/zip")
    assert "filename*=UTF-8''" in bundled.headers["content-disposition"]
    assert bundled.headers["content-disposition"].endswith(".zip")
    archive = zipfile.ZipFile(io.BytesIO(bundled.content))
    assert archive.namelist() == ["manifest.json", "weights/checkpoint/demo.pt"]
    assert archive.read("weights/checkpoint/demo.pt") == b"file-weight"
    packed_manifest = json.loads(archive.read("manifest.json"))
    assert packed_manifest["metadata"]["id"] == pkg_id
    assert packed_manifest["weights"][0]["path"] == "weights/checkpoint/demo.pt"
    assert packed_manifest["engine"]["weightsPath"] == "/weights/checkpoint"
    assert json.loads(plain.content)["weights"][0]["path"] != "weights/checkpoint/demo.pt"

    registered = client.post("/api/weights/local-path", json={"path": str(folder), "note": ""})
    assert registered.json()["modelType"] == "qwen2"
    directory = client.post(
        "/api/packages",
        json={
            "modelId": "qwen",
            "name": "qwen-dir",
            "version": "1",
            "description": "",
            "weights": [{"role": "model_dir", "assetId": registered.json()["id"], "quant": "fp16"}],
            "engine": {**_engine(), "image": "local/vllm-engine:latest", "port": 8000, "protocol": "http"},
        },
    )
    assert directory.status_code == 200
    packed = client.get(f"/api/packages/{directory.json()['manifest']['metadata']['id']}/archive")
    packed_archive = zipfile.ZipFile(io.BytesIO(packed.content))
    assert packed_archive.namelist() == ["manifest.json", "weights/model_dir/config.json", "weights/model_dir/sub/w.bin"]
    assert json.loads(packed_archive.read("manifest.json"))["weights"][0]["path"] == "weights/model_dir"

    remote = client.post("/api/weights/s3", json={"uri": "s3://models/sam3/sam3.pt", "note": ""})
    s3_package = client.post(
        "/api/packages",
        json={
            "modelId": "sam3",
            "name": "s3",
            "version": "1",
            "description": "",
            "weights": [{"role": "checkpoint", "assetId": remote.json()["id"], "quant": "fp16"}],
            "engine": _engine(),
        },
    )
    refused = client.get(f"/api/packages/{s3_package.json()['manifest']['metadata']['id']}/archive")
    assert refused.status_code == 400


def test_s3_weight_is_referenced_not_downloaded(tmp_path: Path, monkeypatch) -> None:
    client = client_with(tmp_path, monkeypatch)
    registered = client.post(
        "/api/weights/s3",
        json={"uri": "s3://models/sam3/sam3.pt", "endpoint": "http://127.0.0.1:9000", "note": "预置"},
    )
    assert registered.status_code == 200
    asset = registered.json()
    assert asset["source"] == "s3"
    assert asset["bucket"] == "models"
    assert asset["key"] == "sam3/sam3.pt"

    created = client.post(
        "/api/packages",
        json={
            "modelId": "sam3",
            "name": "s3-sam3",
            "version": "0.1.0",
            "description": "",
            "weights": [{"role": "checkpoint", "assetId": asset["id"], "quant": "bf16"}],
            "engine": _engine(),
        },
    )
    assert created.status_code == 200
    weight = created.json()["manifest"]["weights"][0]
    assert weight["path"] == "s3://models/sam3/sam3.pt"
    assert weight["quant"] == "bf16"
    assert "endpoint" not in weight


def test_upload_and_reject_missing_required_weight(tmp_path: Path, monkeypatch) -> None:
    client = client_with(tmp_path, monkeypatch)
    rejected = client.post(
        "/api/packages",
        json={
            "modelId": "qwen",
            "name": "缺权重",
            "version": "1",
            "description": "",
            "weights": [],
            "engine": {**_engine(), "image": "local/vllm-engine:latest", "port": 8082},
        },
    )
    assert rejected.status_code == 400

    uploaded = client.post(
        "/api/weights/upload",
        files={"file": ("qwen.safetensors", b"abc", "application/octet-stream")},
    )
    assert uploaded.status_code == 200
    asset_id = uploaded.json()["id"]
    created = client.post(
        "/api/packages",
        json={
            "modelId": "qwen",
            "name": "上传的千问",
            "version": "1",
            "description": "",
            "weights": [{"role": "model_dir", "assetId": asset_id, "quant": "fp16"}],
            "engine": {**_engine(), "image": "local/vllm-engine:latest", "port": 8082},
        },
    )
    assert created.status_code == 200
    deleted = client.delete("/api/weights", params={"id": asset_id})
    assert deleted.status_code == 200
    assert all(item["id"] != asset_id for item in client.get("/api/weights").json())


def test_quant_must_match_runtime(tmp_path: Path, monkeypatch) -> None:
    library = tmp_path / "library" / "local"
    library.mkdir(parents=True)
    (library / "demo.pt").write_bytes(b"weight")
    client = client_with(tmp_path, monkeypatch)

    rejected = client.post(
        "/api/packages",
        json={
            "modelId": "sam3",
            "name": "awq-sam3",
            "version": "1",
            "description": "",
            "weights": [{"role": "checkpoint", "assetId": "local:demo.pt", "quant": "awq"}],
            "engine": _engine(),
        },
    )
    assert rejected.status_code == 400

    missing = client.post(
        "/api/packages",
        json={
            "modelId": "qwen",
            "name": "没标精度",
            "version": "1",
            "description": "",
            "weights": [{"role": "model_dir", "assetId": "local:demo.pt"}],
            "engine": {**_engine(), "image": "local/vllm-engine:latest", "port": 8082},
        },
    )
    assert missing.status_code == 400

    created = client.post(
        "/api/packages",
        json={
            "modelId": "qwen",
            "name": "awq-qwen",
            "version": "1",
            "description": "",
            "weights": [{"role": "model_dir", "assetId": "local:demo.pt", "quant": "awq"}],
            "engine": {**_engine(), "image": "local/vllm-engine:latest", "port": 8082},
        },
    )
    assert created.status_code == 200
    manifest = created.json()["manifest"]
    assert manifest["weights"][0]["quant"] == "awq"
    assert manifest["engine"]["image"] == "local/vllm-engine:latest"
    assert manifest["engine"]["port"] == 8000
    assert manifest["engine"]["command"][:2] == ["--model", "/weights/checkpoint"]

    custom = client.post(
        "/api/packages",
        json={
            "modelId": "qwen",
            "name": "qwen-half-gpu",
            "version": "1",
            "description": "",
            "weights": [{"role": "model_dir", "assetId": "local:demo.pt", "quant": "fp16"}],
            "engine": {
                **_engine(),
                "image": "local/vllm-engine:latest",
                "command": [
                    "--model",
                    "/weights/checkpoint",
                    "--host",
                    "0.0.0.0",
                    "--port",
                    "8000",
                    "--gpu-memory-utilization",
                    "0.5",
                ],
            },
        },
    )
    assert custom.status_code == 200
    assert custom.json()["manifest"]["engine"]["command"][-2:] == ["--gpu-memory-utilization", "0.5"]

    extras_only = client.post(
        "/api/packages",
        json={
            "modelId": "qwen",
            "name": "qwen-extra-only",
            "version": "1",
            "description": "",
            "weights": [{"role": "model_dir", "assetId": "local:demo.pt", "quant": "fp16"}],
            "engine": {
                **_engine(),
                "image": "local/vllm-engine:latest",
                "command": ["--gpu-memory-utilization", "0.4", "--max-model-len", "2048"],
            },
        },
    )
    assert extras_only.status_code == 200
    extras_cmd = extras_only.json()["manifest"]["engine"]["command"]
    assert extras_cmd[:6] == ["--model", "/weights/checkpoint", "--host", "0.0.0.0", "--port", "8000"]
    assert extras_cmd[-4:] == ["--gpu-memory-utilization", "0.4", "--max-model-len", "2048"]

    hijack = client.post(
        "/api/packages",
        json={
            "modelId": "qwen",
            "name": "qwen-lock-model",
            "version": "1",
            "description": "",
            "weights": [{"role": "model_dir", "assetId": "local:demo.pt", "quant": "fp16"}],
            "engine": {
                **_engine(),
                "image": "local/vllm-engine:latest",
                "command": ["--model", "/tmp/other", "--gpu-memory-utilization", "0.3"],
            },
        },
    )
    assert hijack.status_code == 200
    hijack_cmd = hijack.json()["manifest"]["engine"]["command"]
    assert hijack_cmd[:2] == ["--model", "/weights/checkpoint"]
    assert "/tmp/other" not in hijack_cmd


def test_reject_disk_root_and_bad_s3(tmp_path: Path, monkeypatch) -> None:
    client = client_with(tmp_path, monkeypatch)
    root = client.post("/api/weights/local-path", json={"path": "C:\\", "note": ""})
    assert root.status_code == 400
    bad = client.post("/api/weights/s3", json={"uri": "http://bucket/key", "note": ""})
    assert bad.status_code == 400


def _engine() -> dict:
    return {
        "image": "local/sam3-engine:latest",
        "codeRef": "services/sam3",
        "command": ["python", "serve.py"],
        "port": 8080,
        "healthPath": "/health",
        "protocol": "http",
        "resources": {"accelerators": 1, "acceleratorMemoryGi": 24, "cpu": 4, "memoryGi": 32},
        "env": {},
    }


_SERVE = """
def load(weights_path):
    return weights_path

def infer(model, request):
    return {"ok": True}

def main():
    return None
"""


def test_user_runtime_then_package(tmp_path: Path, monkeypatch) -> None:
    library = tmp_path / "library" / "local"
    library.mkdir(parents=True)
    (library / "demo.pt").write_bytes(b"weight")
    client = client_with(tmp_path, monkeypatch)
    rejected = client.post(
        "/api/runtimes",
        data={"name": "缺函数", "models": "sam3", "weightQuants": "fp16"},
        files={"serve": ("serve.py", "def load(path):\n    return path\n", "text/x-python")},
    )
    assert rejected.status_code == 400
    torch_req = client.post(
        "/api/runtimes",
        data={"name": "换 torch", "models": "sam3", "weightQuants": "fp16"},
        files={
            "serve": ("serve.py", _SERVE, "text/x-python"),
            "requirements": ("requirements.txt", "torch==2.4.0\n", "text/plain"),
        },
    )
    assert torch_req.status_code == 400
    created_runtime = client.post(
        "/api/runtimes",
        data={"name": "自定义分割", "models": "sam3", "weightQuants": "fp16"},
        files={
            "serve": ("serve.py", _SERVE, "text/x-python"),
            "requirements": ("requirements.txt", "pillow==10.4.0\n", "text/plain"),
        },
    )
    assert created_runtime.status_code == 200
    image = created_runtime.json()["image"]
    assert image.startswith("local/user-rt_")
    listed = client.get("/api/runtimes").json()
    assert any(item["image"] == image and item["kind"] == "user" for item in listed)
    assert any(item["kind"] == "base" for item in listed)

    mismatched = client.post(
        "/api/packages",
        json={
            "modelId": "sam3",
            "name": "不对的运行时",
            "version": "1",
            "description": "",
            "weights": [{"role": "checkpoint", "assetId": "local:demo.pt", "quant": "fp16"}],
            "engine": {**_engine(), "image": "local/not-a-runtime:latest"},
        },
    )
    assert mismatched.status_code == 400

    awq = client.post(
        "/api/packages",
        json={
            "modelId": "sam3",
            "name": "用户运行时不读 awq",
            "version": "1",
            "description": "",
            "weights": [{"role": "checkpoint", "assetId": "local:demo.pt", "quant": "awq"}],
            "engine": {**_engine(), "image": image},
        },
    )
    assert awq.status_code == 400

    created = client.post(
        "/api/packages",
        json={
            "modelId": "sam3",
            "name": "用户运行时",
            "version": "1",
            "description": "",
            "weights": [{"role": "checkpoint", "assetId": "local:demo.pt", "quant": "fp16"}],
            "engine": {**_engine(), "image": image, "port": 1, "command": ["nope"]},
        },
    )
    assert created.status_code == 200
    engine = created.json()["manifest"]["engine"]
    assert engine["image"] == image
    assert engine["port"] == 8080
    assert engine["command"] == ["python", "serve.py"]
    assert "weightQuants" not in engine


def test_build_skips_when_image_exists(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AISERVER_BUILD_SYNC", "1")
    client = client_with(tmp_path, monkeypatch)

    def present(args, cwd=None):
        if args[:2] == ["image", "inspect"]:
            return 0, "local"
        raise AssertionError(args)

    monkeypatch.setattr("app.docker_cli.run", present)
    ready = client.post("/api/builds", json={"image": "local/vllm-engine:latest"})
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    assert any("跳过构建" in line for line in ready.json()["logs"])


def test_build_force_rebuilds_when_image_exists(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AISERVER_BUILD_SYNC", "1")
    client = client_with(tmp_path, monkeypatch)
    builds: list[list[str]] = []

    def present(args, cwd=None):
        if args[:2] == ["image", "inspect"]:
            return 0, "local"
        if args and args[0] == "build":
            builds.append(list(args))
            return 0, "built"
        raise AssertionError(args)

    patch_docker(monkeypatch, present)
    job = client.post("/api/builds", json={"image": "local/vllm-engine:latest", "force": True})
    assert job.status_code == 200
    assert job.json()["status"] == "ready"
    assert builds
    assert any("重新构建" in line for line in job.json()["logs"])
    assert not any("跳过构建" in line for line in job.json()["logs"])


def test_sam3_build_uses_code_in_the_repo(tmp_path: Path, monkeypatch) -> None:
    from app.config import repo_root

    monkeypatch.setenv("AISERVER_BUILD_SYNC", "1")
    client = client_with(tmp_path, monkeypatch)
    builds: list[list[str]] = []
    pulls: list[str] = []
    present: set[str] = set()

    def git_run(args, cwd=None):
        raise AssertionError(args)

    def docker_run(args, cwd=None):
        if args and args[0] == "pull":
            pulls.append(args[-1])
        mirrored = remember_tag(args, present)
        if mirrored is not None:
            return mirrored
        if args and args[0] == "build":
            builds.append(list(args))
            return 0, "built"
        raise AssertionError(args)

    monkeypatch.setattr("app.git_cli.run", git_run)
    patch_docker(monkeypatch, docker_run)
    job = client.post("/api/builds", json={"image": "local/sam3-engine:latest"})
    assert job.status_code == 200
    assert job.json()["status"] == "ready"
    assert pulls == ["docker.m.daocloud.io/nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04"]
    assert builds
    assert not any(arg.startswith("sam3=") for arg in builds[0])
    assert (repo_root() / "engines" / "sam3" / "upstream" / "sam3" / "model_builder.py").is_file()


def test_genpose2_build_uses_code_in_the_repo(tmp_path: Path, monkeypatch) -> None:
    from app.config import repo_root

    monkeypatch.setenv("AISERVER_BUILD_SYNC", "1")
    client = client_with(tmp_path, monkeypatch)
    builds: list[list[str]] = []
    present: set[str] = set()

    def git_run(args, cwd=None):
        raise AssertionError(args)

    def docker_run(args, cwd=None):
        mirrored = remember_tag(args, present)
        if mirrored is not None:
            return mirrored
        if args and args[0] == "build":
            builds.append(list(args))
            return 0, "built"
        raise AssertionError(args)

    monkeypatch.setattr("app.git_cli.run", git_run)
    patch_docker(monkeypatch, docker_run)
    job = client.post("/api/builds", json={"image": "local/genpose2-engine:latest"})
    assert job.status_code == 200
    assert job.json()["status"] == "ready"
    assert builds
    assert "--progress" in builds[0]
    assert not any(arg.startswith("genpose2=") for arg in builds[0])
    assert (repo_root() / "engines" / "genpose2" / "upstream" / "runners" / "infer.py").is_file()
    assert (repo_root() / "engines" / "genpose2" / "torch-hub" / "facebookresearch_dinov2_main" / "hubconf.py").is_file()
    assert (repo_root() / "engines" / "genpose2" / "torch-hub" / "checkpoints" / "dinov2_vits14_pretrain.pth").is_file()


def test_flashrt_build_uses_code_in_the_repo(tmp_path: Path, monkeypatch) -> None:
    from app.config import repo_root

    monkeypatch.setenv("AISERVER_BUILD_SYNC", "1")
    monkeypatch.setenv("AISERVER_FLASHRT_GPU_ARCH", "89")
    monkeypatch.setattr("app.images._has_npu", lambda: False)
    client = client_with(tmp_path, monkeypatch)
    builds: list[list[str]] = []
    present: set[str] = set()

    def git_run(args, cwd=None):
        raise AssertionError(args)

    def docker_run(args, cwd=None):
        mirrored = remember_tag(args, present)
        if mirrored is not None:
            return mirrored
        if args and args[0] == "build":
            builds.append(list(args))
            return 0, "built"
        raise AssertionError(args)

    monkeypatch.setattr("app.git_cli.run", git_run)
    patch_docker(monkeypatch, docker_run)
    job = client.post("/api/builds", json={"image": "local/flashrt-engine:latest"})
    assert job.status_code == 200
    assert job.json()["status"] == "ready"
    assert builds
    assert "GPU_ARCH=89" in builds[0]
    assert not any(arg.startswith("flashrt=") for arg in builds[0])
    assert (repo_root() / "engines" / "flashrt" / "upstream" / "CMakeLists.txt").is_file()
    assert any("构建参数 GPU_ARCH=89" in line for line in job.json()["logs"])


def test_old_docker_inlines_the_common_context(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AISERVER_BUILD_SYNC", "1")
    monkeypatch.setenv("AISERVER_FLASHRT_GPU_ARCH", "89")
    monkeypatch.setattr("app.images._has_npu", lambda: False)
    monkeypatch.setattr("app.images.supports_named_context", lambda: False)
    client = client_with(tmp_path, monkeypatch)
    builds: list[list[str]] = []
    present: set[str] = set()

    def docker_run(args, cwd=None):
        mirrored = remember_tag(args, present)
        if mirrored is not None:
            return mirrored
        if args and args[0] == "build":
            builds.append(list(args))
            return 0, "built"
        raise AssertionError(args)

    patch_docker(monkeypatch, docker_run)
    job = client.post("/api/builds", json={"image": "local/flashrt-engine:latest"})
    assert job.status_code == 200
    assert job.json()["status"] == "ready"
    assert builds
    assert "--build-context" not in builds[0]
    dockerfile = Path(builds[0][builds[0].index("-f") + 1])
    text = dockerfile.read_text(encoding="utf-8")
    assert "COPY --from=common" not in text
    assert "COPY common/runtime_loader.py /opt/engine/runtime_loader.py" in text
    assert (dockerfile.parent / "common" / "runtime_loader.py").is_file()


def test_npu_build_uses_the_open_cann_image(tmp_path: Path, monkeypatch) -> None:
    cann = "ascendai/cann:9.1.0-310p-ubuntu22.04-py3.12-devel"
    mirror = "docker.m.daocloud.io/ascendai/cann:9.1.0-310p-ubuntu22.04-py3.12-devel"
    monkeypatch.setattr("app.images.ascend_chip", lambda: "310p")
    monkeypatch.setattr("app.images.host_nnrt_series", lambda: "9.1")
    monkeypatch.setenv("AISERVER_BUILD_SYNC", "1")
    monkeypatch.delenv("AISERVER_FLASHRT_GPU_ARCH", raising=False)
    monkeypatch.delenv("AISERVER_FLASHRT_NPU_BASE", raising=False)
    monkeypatch.delenv("AISERVER_FLASHRT_NNRT_SERIES", raising=False)
    monkeypatch.setattr("app.images._has_npu", lambda: True)
    monkeypatch.setattr("app.images._nvidia_arch", lambda: "")
    monkeypatch.setattr("app.images.supports_named_context", lambda: True)
    client = client_with(tmp_path, monkeypatch)
    builds: list[list[str]] = []
    present: set[str] = set()
    pulls: list[str] = []

    def docker_run(args, cwd=None):
        if args and args[0] == "pull":
            pulls.append(args[1])
        mirrored = remember_tag(args, present)
        if mirrored is not None:
            return mirrored
        if args[:1] == ["run"]:
            if cann in args:
                return 0, "/usr/local/Ascend/ascend-toolkit/latest"
            return 1, "missing"
        if args and args[0] == "build":
            builds.append(list(args))
            return 0, "built"
        raise AssertionError(args)

    patch_docker(monkeypatch, docker_run)
    job = client.post("/api/builds", json={"image": "local/sam3-ascend-engine:latest"})
    assert job.status_code == 200
    assert job.json()["status"] == "ready"
    assert pulls == [mirror]
    assert builds
    assert f"BASE_IMAGE={cann}" in builds[0]
    assert "ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest" in builds[0]
    assert any(f"使用带 CANN 的底包：{cann}" in line for line in job.json()["logs"])

    def no_pull(args, cwd=None):
        if args and args[0] == "pull":
            return 1, "unauthorized"
        if args[:2] == ["image", "inspect"]:
            return 1, "absent"
        if args and args[0] == "build":
            raise AssertionError(args)
        raise AssertionError(args)

    patch_docker(monkeypatch, no_pull)
    missed = client.post("/api/builds", json={"image": "local/flashrt-engine:latest", "force": True})
    assert missed.status_code == 200
    assert missed.json()["status"] == "failed"
    assert any("unauthorized" in line for line in missed.json()["logs"])


def test_user_runtime_build_builds_base_image_first(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AISERVER_BUILD_SYNC", "1")
    client = client_with(tmp_path, monkeypatch)
    created = client.post(
        "/api/runtimes",
        data={"name": "检测", "models": "yolo11", "weightQuants": "fp16", "baseImage": "local/base-cuda128-torch:latest"},
        files={"serve": ("serve.py", _SERVE, "text/x-python")},
    )
    image = created.json()["image"]
    calls: list[list[str]] = []
    present: set[str] = set()

    def run(args, cwd=None):
        calls.append(list(args))
        mirrored = remember_tag(args, present)
        if mirrored is not None:
            return mirrored
        if args and args[0] == "build":
            return 0, "built"
        return 0, ""

    patch_docker(monkeypatch, run)
    job = client.post("/api/builds", json={"image": image})
    assert job.status_code == 200
    assert job.json()["status"] == "ready"
    assert any("先构建它" in line for line in job.json()["logs"])
    builds = [args for args in calls if args and args[0] == "build"]
    assert len(builds) == 2
    assert "local/base-cuda128-torch:latest" in builds[0]
    assert image in builds[1]


def test_user_runtime_picks_the_base_for_this_machine(tmp_path: Path, monkeypatch) -> None:
    cann = "ascendai/cann:9.1.0-310p-ubuntu22.04-py3.12-devel"
    monkeypatch.setattr("app.images.ascend_chip", lambda: "310p")
    monkeypatch.setattr("app.images.host_nnrt_series", lambda: "9.1")
    client = client_with(tmp_path, monkeypatch)
    listed = {item["image"]: item for item in client.get("/api/runtimes").json()}
    assert listed[cann]["kind"] == "base"
    assert listed[cann]["hardware"] == "ascend"
    kept = client.delete("/api/bases", params={"image": cann})
    assert kept.status_code == 400

    monkeypatch.setattr("app.runtimes.machine_hardware", lambda: "ascend")
    created = client.post(
        "/api/runtimes",
        data={"name": "昇腾检测", "models": "yolo11", "weightQuants": "fp16"},
        files={"serve": ("serve.py", _SERVE, "text/x-python")},
    )
    assert created.status_code == 200
    assert created.json()["baseImage"] == cann
    assert created.json()["hardware"] == "ascend"
    dockerfile = (tmp_path / "runtimes" / created.json()["id"] / "Dockerfile").read_text(encoding="utf-8")
    assert dockerfile.startswith(f"# syntax=docker/dockerfile:1\nFROM {cann}\n")

    monkeypatch.setattr("app.runtimes.machine_hardware", lambda: "nvidia")
    nvidia = client.post(
        "/api/runtimes",
        data={"name": "英伟达检测", "models": "yolo11", "weightQuants": "fp16"},
        files={"serve": ("serve.py", _SERVE, "text/x-python")},
    )
    assert nvidia.status_code == 200
    assert nvidia.json()["baseImage"] == "local/base-cuda128-torch:latest"
    assert nvidia.json()["hardware"] == "nvidia"


def test_environment_detects_ascend_without_npu_smi(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("app.environment._probe", lambda argv: {"ok": argv[0] == "docker", "detail": "ok" if argv[0] == "docker" else f"没有 {argv[0]}"})
    monkeypatch.setattr("app.environment._has_npu", lambda: True)
    monkeypatch.setattr("app.environment.known_images", lambda: [])
    client = client_with(tmp_path, monkeypatch)
    payload = client.get("/api/environment").json()
    assert payload["device"] == "ascend"
    assert payload["ascend"]["ok"] is True
    assert payload["nvidia"]["ok"] is False
    assert "deviceModel" in payload


def test_ascend_chip_is_read_from_npu_smi() -> None:
    from app.images import parse_ascend_chip

    table_310p = (
        "+----------------------------------------------+\n"
        "| npu-smi 23.0.1.260825   Version: 26.0.t1     |\n"
        "| NPU     Name                  | Health       |\n"
        "| Chip    Device                | Bus-Id       |\n"
        "| 0       310P1                 | OK           |\n"
        "| 0       0                     | NA           |\n"
    )
    table_910 = table_310p.replace("310P1                 ", "910B4                 ")
    assert parse_ascend_chip(table_310p) == "310p"
    assert parse_ascend_chip(table_910) == "910"
    assert parse_ascend_chip("dcmi module initialize failed. ret is -8005") == ""


def test_nvidia_and_ascend_models_are_parsed() -> None:
    from app.images import parse_nvidia_model

    assert parse_nvidia_model("NVIDIA GeForce RTX 4090") == "4090"
    assert parse_nvidia_model("NVIDIA GeForce RTX 5090") == "5090"
    assert parse_nvidia_model("Orin") == "Orin"
    assert parse_nvidia_model("") == ""


def test_npu_base_image_follows_the_chip(monkeypatch) -> None:
    from app.images import NPU_CANN_IMAGES, npu_base_image

    monkeypatch.delenv("AISERVER_FLASHRT_NPU_BASE", raising=False)
    monkeypatch.delenv("AISERVER_FLASHRT_NNRT_SERIES", raising=False)
    monkeypatch.setattr("app.images.host_nnrt_series", lambda: "9.1")
    monkeypatch.setattr("app.images.ascend_chip", lambda: "910")
    assert npu_base_image() == NPU_CANN_IMAGES["910"]["9.1"]
    monkeypatch.setattr("app.images.ascend_chip", lambda: "310p")
    assert npu_base_image() == NPU_CANN_IMAGES["310p"]["9.1"]
    monkeypatch.setattr("app.images.ascend_chip", lambda: "")
    assert npu_base_image() == NPU_CANN_IMAGES["310p"]["9.1"]
    monkeypatch.setattr("app.images.host_nnrt_series", lambda: "8.3")
    assert npu_base_image() == NPU_CANN_IMAGES["310p"]["8.3"]
    monkeypatch.setenv("AISERVER_FLASHRT_NPU_BASE", "example.com/cann:custom")
    assert npu_base_image() == "example.com/cann:custom"


def test_npu_torch_stack_follows_host_nnrt(monkeypatch) -> None:
    from app.images import NPU_TORCH_STACK, npu_torch_stack

    monkeypatch.delenv("AISERVER_FLASHRT_NNRT_SERIES", raising=False)
    monkeypatch.setattr("app.images.host_nnrt_series", lambda: "8.3")
    assert npu_torch_stack() == NPU_TORCH_STACK["8.3"]
    monkeypatch.setattr("app.images.host_nnrt_series", lambda: "9.1")
    assert npu_torch_stack() == NPU_TORCH_STACK["9.1"]


def test_detect_flashrt_soc_follows_the_chip(monkeypatch) -> None:
    from app.images import detect_flashrt_soc

    monkeypatch.delenv("ASCEND_SOC_VERSION", raising=False)
    monkeypatch.setattr("app.images.ascend_chip", lambda: "310p")
    assert detect_flashrt_soc() == "Ascend310P1"
    monkeypatch.setattr("app.images.ascend_chip", lambda: "910")
    assert detect_flashrt_soc() == "Ascend910B4"
    monkeypatch.setattr("app.images.ascend_chip", lambda: "")
    assert detect_flashrt_soc() == "Ascend910B4"
    monkeypatch.setenv("ASCEND_SOC_VERSION", "Ascend310P1")
    monkeypatch.setattr("app.images.ascend_chip", lambda: "910")
    assert detect_flashrt_soc() == "Ascend310P1"


def test_registered_base_can_parent_a_runtime(tmp_path: Path, monkeypatch) -> None:
    client = client_with(tmp_path, monkeypatch)
    present = {"local/other-base:latest"}

    def run(args, cwd=None):
        if args[:2] == ["image", "inspect"]:
            return (0, "ok") if args[-1] in present else (1, "absent")
        if args and args[0] == "build":
            return 0, "built"
        return 0, ""

    patch_docker(monkeypatch, run)
    monkeypatch.setenv("AISERVER_BUILD_SYNC", "1")
    missing = client.post("/api/bases", json={"name": "别的 CUDA", "image": "local/missing-base:latest"})
    assert missing.status_code == 400
    assert "拉取结束" in missing.json()["detail"]
    bare = client.post("/api/bases", json={"name": "没标签", "image": "local/other-base"})
    assert bare.status_code == 400
    builtin = client.post("/api/bases", json={"name": "自带", "image": "local/base-cuda128-torch:latest"})
    assert builtin.status_code == 400

    created = client.post("/api/bases", json={"name": "别的 CUDA", "image": "local/other-base:latest", "note": "本机已有"})
    assert created.status_code == 200
    assert created.json()["base"]["kind"] == "base"
    assert created.json()["job"] is None
    assert any(item["image"] == "local/other-base:latest" for item in client.get("/api/runtimes").json())

    runtime = client.post(
        "/api/runtimes",
        data={"name": "检测", "models": "yolo11", "weightQuants": "fp16", "baseImage": "local/other-base:latest"},
        files={"serve": ("serve.py", _SERVE, "text/x-python")},
    )
    assert runtime.status_code == 200
    assert runtime.json()["baseImage"] == "local/other-base:latest"
    runtime_id = runtime.json()["id"]
    dockerfile = (tmp_path / "runtimes" / runtime_id / "Dockerfile").read_text(encoding="utf-8")
    assert dockerfile.startswith("# syntax=docker/dockerfile:1\nFROM local/other-base:latest\n")

    kept = client.delete("/api/bases", params={"image": "local/other-base:latest"})
    assert kept.status_code == 400
    shipped = client.delete("/api/bases", params={"image": "local/base-cuda128-torch:latest"})
    assert shipped.status_code == 400

    monkeypatch.setenv("AISERVER_BUILD_SYNC", "1")
    present.clear()
    job = client.post("/api/builds", json={"image": runtime.json()["image"]})
    assert job.status_code == 200
    assert job.json()["status"] == "failed"
    assert any("不在交付台的构建列表里" in line for line in job.json()["logs"])


def test_register_base_pulls_a_missing_image(tmp_path: Path, monkeypatch) -> None:
    client = client_with(tmp_path, monkeypatch)
    present: set[str] = set()
    pulled: list[str] = []

    def run(args, cwd=None):
        if args[:1] == ["pull"]:
            pulled.append(args[-1])
            return 0, "Downloaded newer image"
        mirrored = remember_tag(args, present)
        if mirrored is not None:
            return mirrored
        return 1, "no"

    patch_docker(monkeypatch, run)
    monkeypatch.setenv("AISERVER_BUILD_SYNC", "1")
    created = client.post(
        "/api/bases",
        json={"name": "NVIDIA PyTorch", "image": "nvcr.io/nvidia/pytorch:24.08-py3", "note": "外网"},
    )
    assert created.status_code == 200
    body = created.json()
    assert pulled == ["nvcr.m.daocloud.io/nvidia/pytorch:24.08-py3"]
    assert body["base"]["image"] == "nvcr.io/nvidia/pytorch:24.08-py3"
    assert body["base"]["kind"] == "base"
    assert any("拉取完成" in line for line in body["job"]["logs"])
    assert any(item["image"] == "nvcr.io/nvidia/pytorch:24.08-py3" for item in client.get("/api/runtimes").json())


def test_register_base_reports_pull_denial(tmp_path: Path, monkeypatch) -> None:
    client = client_with(tmp_path, monkeypatch)

    def run(args, cwd=None):
        if args[:1] == ["pull"]:
            return 1, "denied: unauthorized"
        if args[:2] == ["image", "inspect"]:
            return 1, "absent"
        return 1, "no"

    patch_docker(monkeypatch, run)
    monkeypatch.setenv("AISERVER_BUILD_SYNC", "1")
    denied = client.post("/api/bases", json={"name": "拒绝", "image": "example.com/private:latest"})
    assert denied.status_code == 400
    assert "unauthorized" in denied.json()["detail"]
    assert all(item["image"] != "example.com/private:latest" for item in client.get("/api/runtimes").json())


def test_deploy_on_ascend_mounts_davinci_not_gpus(tmp_path: Path, monkeypatch) -> None:
    library = tmp_path / "library" / "local" / "ckpt"
    library.mkdir(parents=True)
    (library / "model.pt").write_bytes(b"weight")
    client = client_with(tmp_path, monkeypatch)
    calls: list[list[str]] = []
    davinci = tmp_path / "davinci0"
    davinci.write_text("", encoding="utf-8")
    driver = tmp_path / "ascend-driver"
    driver.mkdir()

    def run(args, cwd=None):
        calls.append(list(args))
        if args[:2] == ["image", "inspect"]:
            return 0, "ok"
        if args[:2] == ["rm", "-f"]:
            return 0, ""
        if args[:2] == ["inspect", "-f"]:
            return 0, "true"
        if args and args[0] == "run":
            return 0, "cid"
        return 0, ""

    monkeypatch.setattr("app.docker_cli.run", run)
    monkeypatch.setattr("app.deploys.machine_hardware", lambda: "ascend")
    monkeypatch.setattr("app.deploys._ASCEND_DEVICES", (str(davinci), str(tmp_path / "missing")))
    monkeypatch.setattr("app.deploys._ASCEND_DRIVER", driver)
    created = client.post(
        "/api/packages",
        json={
            "modelId": "sam3",
            "name": "昇腾包",
            "version": "1",
            "description": "",
            "weights": [{"role": "checkpoint", "assetId": "local:ckpt", "quant": "fp16"}],
            "engine": _engine(),
        },
    )
    assert created.status_code == 200
    started = client.post("/api/deploys", json={"packageId": created.json()["manifest"]["metadata"]["id"]})
    assert started.status_code == 200
    run_args = next(args for args in calls if args and args[0] == "run")
    assert "--gpus" not in run_args
    assert "ASCEND_VISIBLE_DEVICES=0" in run_args
    assert "FLASHRT_HARDWARE=npu" in run_args
    assert "FLASHRT_NPU_SKIP_SOC_CHECK=1" not in run_args
    assert "--device" in run_args
    assert str(davinci) in run_args
    assert any(str(arg).endswith(":/usr/local/Ascend/driver:ro") for arg in run_args)


def test_ascend_device_list_includes_310p_svm0() -> None:
    from app.deploys import _ASCEND_DEVICES

    assert "/dev/devmm_svm" in _ASCEND_DEVICES
    assert "/dev/svm0" in _ASCEND_DEVICES
    assert "/dev/upgrade" in _ASCEND_DEVICES


def test_deploy_maps_host_port_and_rejects_s3_weights(tmp_path: Path, monkeypatch) -> None:
    library = tmp_path / "library" / "local" / "ckpt"
    library.mkdir(parents=True)
    (library / "model.pt").write_bytes(b"weight")
    (library / "pipeline.py").write_text("def load(path):\n    return path\ndef infer(model, request):\n    return {}\n")
    client = client_with(tmp_path, monkeypatch)
    calls: list[list[str]] = []

    def run(args, cwd=None):
        calls.append(list(args))
        if args[:2] == ["image", "inspect"]:
            return 0, "ok"
        if args[:2] == ["rm", "-f"]:
            return 0, ""
        if args[:2] == ["inspect", "-f"]:
            return 0, "true"
        if args and args[0] == "run":
            return 0, "cid"
        return 0, ""

    monkeypatch.setattr("app.docker_cli.run", run)
    created = client.post(
        "/api/packages",
        json={
            "modelId": "sam3",
            "name": "本机包",
            "version": "1",
            "description": "",
            "weights": [{"role": "checkpoint", "assetId": "local:ckpt", "quant": "fp16"}],
            "engine": _engine(),
        },
    )
    assert created.status_code == 200
    package_id = created.json()["manifest"]["metadata"]["id"]
    local = client.post("/api/deploys", json={"packageId": package_id})
    assert local.status_code == 200
    body = local.json()
    assert body["status"] == "running"
    assert body["hostPort"]
    assert body["endpoint"].startswith("http://127.0.0.1:")
    assert body["pipeline"]
    assert any(args and args[0] == "run" and "-p" in args for args in calls)
    run_args = next(args for args in calls if args and args[0] == "run")
    assert any(str(arg).endswith(":/weights/checkpoint:ro") for arg in run_args)
    assert "WEIGHTS_PATH=/weights/checkpoint" in run_args

    registered = client.post("/api/weights/s3", json={"uri": "s3://models/sam3/sam3.pt", "note": ""})
    s3_package = client.post(
        "/api/packages",
        json={
            "modelId": "sam3",
            "name": "S3 包",
            "version": "1",
            "description": "",
            "weights": [{"role": "checkpoint", "assetId": registered.json()["id"], "quant": "fp16"}],
            "engine": _engine(),
        },
    )
    refused = client.post(
        "/api/deploys",
        json={"packageId": s3_package.json()["manifest"]["metadata"]["id"]},
    )
    assert refused.status_code == 400


def test_deploy_uses_requested_host_port_or_rejects_busy(tmp_path: Path, monkeypatch) -> None:
    library = tmp_path / "library" / "local" / "ckpt"
    library.mkdir(parents=True)
    (library / "model.pt").write_bytes(b"weight")
    client = client_with(tmp_path, monkeypatch)
    calls: list[list[str]] = []

    def run(args, cwd=None):
        calls.append(list(args))
        if args[:2] == ["image", "inspect"]:
            return 0, "ok"
        if args[:2] == ["rm", "-f"]:
            return 0, ""
        if args[:2] == ["inspect", "-f"]:
            return 0, "true"
        if args and args[0] == "run":
            return 0, "cid"
        return 0, ""

    monkeypatch.setattr("app.docker_cli.run", run)
    created = client.post(
        "/api/packages",
        json={
            "modelId": "sam3",
            "name": "指定端口",
            "version": "1",
            "description": "",
            "weights": [{"role": "checkpoint", "assetId": "local:ckpt", "quant": "fp16"}],
            "engine": _engine(),
        },
    )
    package_id = created.json()["manifest"]["metadata"]["id"]
    local = client.post("/api/deploys", json={"packageId": package_id, "hostPort": 18080})
    assert local.status_code == 200
    body = local.json()
    assert body["hostPort"] == 18080
    assert body["endpoint"] == "http://127.0.0.1:18080"
    assert any(args and args[0] == "run" and "18080:8080" in args for args in calls)
    invalid = client.post("/api/deploys", json={"packageId": package_id, "hostPort": 70000})
    assert invalid.status_code == 422

    busy = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    busy.bind(("0.0.0.0", 0))
    busy.listen(1)
    occupied = int(busy.getsockname()[1])
    other = client.post(
        "/api/packages",
        json={
            "modelId": "sam3",
            "name": "占用端口",
            "version": "1",
            "description": "",
            "weights": [{"role": "checkpoint", "assetId": "local:ckpt", "quant": "fp16"}],
            "engine": _engine(),
        },
    )
    try:
        refused = client.post(
            "/api/deploys",
            json={"packageId": other.json()["manifest"]["metadata"]["id"], "hostPort": occupied},
        )
        assert refused.status_code == 400
        assert str(occupied) in refused.json()["detail"]
    finally:
        busy.close()


def test_running_deploy_reports_cpu_memory_and_gpu(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AISERVER_USAGE_SYNC", "1")
    library = tmp_path / "library" / "local"
    library.mkdir(parents=True)
    (library / "demo.pt").write_bytes(b"weight")
    client = client_with(tmp_path, monkeypatch)
    holder = {"id": ""}

    def run(args, cwd=None):
        if args[:2] == ["image", "inspect"]:
            return 0, "ok"
        if args[:2] == ["rm", "-f"]:
            return 0, ""
        if args[:2] == ["inspect", "-f"]:
            return 0, "true"
        if args[:1] == ["stats"]:
            return 0, f"aiserver-{holder['id']}\t12.50%\t1.5GiB / 62.58GiB"
        if args[:1] == ["top"]:
            return 0, "PID\n42\n99\n"
        if args and args[0] == "run":
            return 0, "cid"
        return 0, ""

    monkeypatch.setattr("app.docker_cli.run", run)
    monkeypatch.setattr("app.usage._nvidia", lambda: (0, "42, 2048\n7, 100"))
    created = client.post(
        "/api/packages",
        json={
            "modelId": "sam3",
            "name": "占用包",
            "version": "1",
            "description": "",
            "weights": [{"role": "checkpoint", "assetId": "local:demo.pt", "quant": "fp16"}],
            "engine": _engine(),
        },
    )
    package_id = created.json()["manifest"]["metadata"]["id"]
    holder["id"] = package_id
    started = client.post("/api/deploys", json={"packageId": package_id})
    assert started.status_code == 200
    listed = client.get("/api/deploys")
    usage = listed.json()[0]["usage"]
    assert usage["cpuPercent"] == 12.5
    assert usage["memoryBytes"] == round(1.5 * 1024**3)
    assert usage["gpuMemoryBytes"] == 2048 * 1024 * 1024


def test_deploy_list_marks_exited_container_failed(tmp_path: Path, monkeypatch) -> None:
    library = tmp_path / "library" / "local"
    library.mkdir(parents=True)
    (library / "demo.pt").write_bytes(b"weight")
    client = client_with(tmp_path, monkeypatch)
    alive = {"value": True}

    def run(args, cwd=None):
        if args[:2] == ["image", "inspect"]:
            return 0, "ok"
        if args[:2] == ["rm", "-f"]:
            return 0, ""
        if args[:2] == ["inspect", "-f"]:
            return (0, "true") if alive["value"] else (0, "false")
        if args[:1] == ["logs"]:
            return 0, "Traceback: boom"
        if args and args[0] == "run":
            return 0, "cid"
        return 0, ""

    monkeypatch.setattr("app.docker_cli.run", run)
    created = client.post(
        "/api/packages",
        json={
            "modelId": "sam3",
            "name": "退出包",
            "version": "1",
            "description": "",
            "weights": [{"role": "checkpoint", "assetId": "local:demo.pt", "quant": "fp16"}],
            "engine": _engine(),
        },
    )
    package_id = created.json()["manifest"]["metadata"]["id"]
    started = client.post("/api/deploys", json={"packageId": package_id})
    assert started.json()["status"] == "running"

    alive["value"] = False
    listed = client.get("/api/deploys")
    assert listed.status_code == 200
    body = listed.json()[0]
    assert body["status"] == "failed"
    assert body["endpoint"] is None
    assert any("容器已退出" in line for line in body["logs"])
    assert any("Traceback: boom" in line for line in body["logs"])

    alive["value"] = True
    again = client.post("/api/deploys", json={"packageId": package_id})
    assert again.status_code == 200
    assert again.json()["status"] == "running"


def test_deploy_infer_forwards_to_container(tmp_path: Path, monkeypatch) -> None:
    library = tmp_path / "library" / "local" / "ckpt"
    library.mkdir(parents=True)
    (library / "model.pt").write_bytes(b"weight")
    client = client_with(tmp_path, monkeypatch)

    def run(args, cwd=None):
        if args[:2] == ["image", "inspect"]:
            return 0, "ok"
        if args[:2] == ["rm", "-f"]:
            return 0, ""
        if args[:2] == ["inspect", "-f"]:
            return 0, "true"
        if args and args[0] == "run":
            return 0, "cid"
        return 0, ""

    monkeypatch.setattr("app.docker_cli.run", run)
    created = client.post(
        "/api/packages",
        json={
            "modelId": "sam3",
            "name": "测试包",
            "version": "1",
            "description": "",
            "weights": [{"role": "checkpoint", "assetId": "local:ckpt", "quant": "fp16"}],
            "engine": _engine(),
        },
    )
    package_id = created.json()["manifest"]["metadata"]["id"]
    started = client.post("/api/deploys", json={"packageId": package_id, "hostPort": 18080})
    assert started.json()["status"] == "running"

    def urlopen(request, timeout=None):
        class Resp:
            status = 200

            def read(self):
                if request.get_method() == "GET":
                    return b'{"status":"ok"}'
                return b'{"scores":[0.91],"boxes":[[1,2,3,4]],"masks":[]}'

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        assert "18080" in request.full_url
        return Resp()

    monkeypatch.setattr("app.deploys.urllib.request.urlopen", urlopen)
    health = client.get(f"/api/deploys/{package_id}/health")
    assert health.status_code == 200
    assert health.json()["ok"] is True
    infer = client.post(f"/api/deploys/{package_id}/infer", json={"image": "xx", "text": "person"})
    assert infer.status_code == 200
    assert infer.json()["scores"] == [0.91]
    stopped = client.delete(f"/api/deploys/{package_id}")
    assert stopped.json()["status"] == "stopped"
    refused = client.post(f"/api/deploys/{package_id}/infer", json={"text": "person"})
    assert refused.status_code == 400


def test_vllm_deploy_rejects_infer_proxy(tmp_path: Path, monkeypatch) -> None:
    library = tmp_path / "library" / "local" / "qwen"
    library.mkdir(parents=True)
    (library / "config.json").write_text("{}", encoding="utf-8")
    client = client_with(tmp_path, monkeypatch)
    calls: list[list[str]] = []

    def run(args, cwd=None):
        calls.append(list(args))
        if args[:2] == ["image", "inspect"]:
            return 0, "ok"
        if args[:2] == ["rm", "-f"]:
            return 0, ""
        if args[:2] == ["inspect", "-f"]:
            return 0, "true"
        if args and args[0] == "run":
            return 0, "cid"
        return 0, ""

    monkeypatch.setattr("app.docker_cli.run", run)
    created = client.post(
        "/api/packages",
        json={
            "modelId": "qwen",
            "name": "千问",
            "version": "1",
            "description": "",
            "weights": [{"role": "model_dir", "assetId": "local:qwen", "quant": "fp16"}],
            "engine": {**_engine(), "image": "local/vllm-engine:latest", "port": 8000},
        },
    )
    package_id = created.json()["manifest"]["metadata"]["id"]
    started = client.post("/api/deploys", json={"packageId": package_id, "hostPort": 18082})
    assert started.status_code == 200
    run_args = next(args for args in calls if args and args[0] == "run")
    assert "--ipc" in run_args
    assert "--gpu-memory-utilization" in run_args
    assert "--model" in run_args
    infer = client.post(f"/api/deploys/{package_id}/infer", json={"text": "hi"})
    assert infer.status_code == 400
    assert "OpenAI" in infer.json()["detail"]

    def urlopen(request, timeout=None):
        class Resp:
            status = 200

            def read(self):
                if "/v1/models" in request.full_url:
                    return b'{"data":[{"id":"Qwen2.5-1.5B-Instruct"}]}'
                return b'{"choices":[{"message":{"content":"hi"}}]}'

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        assert "18082" in request.full_url
        return Resp()

    monkeypatch.setattr("app.deploys.urllib.request.urlopen", urlopen)
    chat = client.post(f"/api/deploys/{package_id}/chat", json={"prompt": "你好"})
    assert chat.status_code == 200
    assert chat.json()["choices"][0]["message"]["content"] == "hi"


def test_pipeline_beside_weights(tmp_path: Path) -> None:
    import importlib.util

    loader = Path(__file__).resolve().parents[2] / "engines" / "common" / "runtime_loader.py"
    spec = importlib.util.spec_from_file_location("runtime_loader_test", loader)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    folder = tmp_path / "weights"
    folder.mkdir()
    (folder / "model.pt").write_bytes(b"x")
    (folder / "pipeline.py").write_text("def load(path):\n    return 'custom'\ndef infer(model, request):\n    return {'model': model}\n")
    load, infer, found = module.resolve_fns(str(folder / "model.pt"), lambda path: "default", lambda model, request: {})
    assert load("ignored") == "custom"
    assert infer("custom", {}) == {"model": "custom"}
    assert found.endswith("pipeline.py")


def test_custom_runtime_accepts_a_new_model_id(tmp_path: Path, monkeypatch) -> None:
    library = tmp_path / "library" / "local"
    library.mkdir(parents=True)
    (library / "demo.pt").write_bytes(b"weight")
    client = client_with(tmp_path, monkeypatch)
    rejected = client.post(
        "/api/runtimes",
        data={"name": "坏 id", "models": "a/b", "weightQuants": "fp16"},
        files={"serve": ("serve.py", _SERVE, "text/x-python")},
    )
    assert rejected.status_code == 400

    created_runtime = client.post(
        "/api/runtimes",
        data={"name": "检测", "models": "SAM 3\nyolo11", "weightQuants": "fp16"},
        files={"serve": ("serve.py", _SERVE, "text/x-python")},
    )
    assert created_runtime.status_code == 200
    assert created_runtime.json()["models"] == ["sam3", "yolo11"]

    models = {item["id"]: item for item in client.get("/api/models").json()}
    assert models["yolo11"]["displayName"] == "yolo11"
    assert models["yolo11"]["artifacts"][0]["role"] == "checkpoint"
    assert models["yolo11"]["engine"]["image"] == created_runtime.json()["image"]

    created = client.post(
        "/api/packages",
        json={
            "modelId": "yolo11",
            "name": "自定义检测",
            "version": "1",
            "description": "",
            "weights": [{"role": "checkpoint", "assetId": "local:demo.pt", "quant": "fp16"}],
            "engine": {**_engine(), "image": created_runtime.json()["image"]},
        },
    )
    assert created.status_code == 200
    assert created.json()["manifest"]["model"]["id"] == "yolo11"


def test_runtime_tar_exports_a_local_image(tmp_path: Path, monkeypatch) -> None:
    def run(args, cwd=None):
        if args[:2] == ["image", "inspect"] and args[2] == "local/flashrt-engine:latest":
            return 0, "ok"
        return 1, "missing"

    patch_docker(monkeypatch, run)
    saved: list[str] = []

    def save(image: str):
        saved.append(image)
        yield b"tar-bytes"

    monkeypatch.setattr("app.docker_cli.save", save)
    client = client_with(tmp_path, monkeypatch)

    unknown = client.get("/api/runtimes/tar", params={"image": "local/not-a-runtime:latest"})
    assert unknown.status_code == 404

    absent = client.get("/api/runtimes/tar", params={"image": "local/sam3-engine:latest"})
    assert absent.status_code == 404
    assert "还没构建" in absent.json()["detail"]

    ready = client.get("/api/runtimes/tar", params={"image": "local/flashrt-engine:latest"})
    assert ready.status_code == 200
    assert ready.headers["content-type"].startswith("application/zip")
    assert 'filename="local_flashrt-engine_latest.zip"' in ready.headers["content-disposition"]
    assert saved == ["local/flashrt-engine:latest"]
    bundle = zipfile.ZipFile(io.BytesIO(ready.content))
    assert bundle.namelist() == ["runtime.json", "runtime.tar"]
    assert bundle.read("runtime.tar") == b"tar-bytes"
    document = json.loads(bundle.read("runtime.json"))
    assert document["image"] == "local/flashrt-engine:latest"
    assert document["protocol"] == "websocket"
    assert document["models"] == ["pi05"]
    assert document["hardware"] in {"nvidia", "ascend"}
    assert "hardwareModels" in document


def test_runtime_hardware_follows_the_accelerator(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("app.runtimes.machine_hardware", lambda: "nvidia")
    client = client_with(tmp_path, monkeypatch)
    listed = {item["image"]: item for item in client.get("/api/runtimes").json()}
    assert listed["local/sam3-engine:latest"]["hardware"] == "nvidia"
    assert listed["local/sam3-ascend-engine:latest"]["hardware"] == "ascend"
    assert listed["local/sam3-ascend-engine:latest"]["hardwareModels"] == ["310P", "910B"]
    assert listed["local/pi05-ascend-310p-engine:latest"]["hardware"] == "ascend"
    assert listed["local/pi05-ascend-310p-engine:latest"]["hardwareModels"] == ["310P"]
    assert listed["local/vllm-engine:latest"]["hardware"] == "nvidia"
    assert listed["local/base-cuda128-torch:latest"]["hardware"] == "nvidia"
    assert listed["local/flashrt-engine:latest"]["hardware"] == "nvidia"
    assert listed["local/flashrt-engine:latest"]["hardwareModels"] == ["4090", "5090", "Orin"]
    assert listed["local/flashrt-engine:latest"]["catalogHardware"] == "auto"
    assert listed["local/flashrt-engine:latest"]["catalogHardwareModels"] == ["4090", "5090", "Orin", "910B"]

    monkeypatch.setattr("app.runtimes.machine_hardware", lambda: "ascend")
    listed = {item["image"]: item for item in client.get("/api/runtimes").json()}
    assert listed["local/flashrt-engine:latest"]["hardware"] == "ascend"
    assert listed["local/flashrt-engine:latest"]["hardwareModels"] == ["910B"]
    assert listed["local/flashrt-engine:latest"]["catalogHardware"] == "auto"
    assert listed["local/flashrt-engine:latest"]["catalogHardwareModels"] == ["4090", "5090", "Orin", "910B"]
    assert listed["local/sam3-engine:latest"]["hardware"] == "nvidia"
    assert listed["local/sam3-ascend-engine:latest"]["hardware"] == "ascend"
    assert listed["local/pi05-ascend-310p-engine:latest"]["hardware"] == "ascend"
    assert listed["local/pi05-ascend-310p-engine:latest"]["hardwareModels"] == ["310P"]
    assert listed["local/base-cuda128-torch:latest"]["hardware"] == "nvidia"


def test_reference_serve_sample_is_accepted(tmp_path: Path, monkeypatch) -> None:
    sample = Path(__file__).resolve().parents[2] / "frontend" / "public" / "samples" / "serve.py"
    client = client_with(tmp_path, monkeypatch)
    created = client.post(
        "/api/runtimes",
        data={"name": "样例", "models": "demo", "weightQuants": "fp16"},
        files={"serve": ("serve.py", sample.read_text(encoding="utf-8"), "text/x-python")},
    )
    assert created.status_code == 200
    assert created.json()["port"] == 8080
    assert created.json()["healthPath"] == "/health"


def test_vllm_fp8_quant_writes_a_new_directory(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AISERVER_BUILD_SYNC", "1")
    source = tmp_path / "qwen"
    source.mkdir()
    (source / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
    runs: list[list[str]] = []

    def run(args, cwd=None):
        if args[:2] == ["image", "inspect"]:
            return 0, ""
        if args and args[0] == "run":
            runs.append(args)
            for arg in args:
                if arg.endswith(":/quantized"):
                    host = Path(arg.split(":")[0])
                    host.mkdir(parents=True, exist_ok=True)
                    (host / "config.json").write_text(
                        json.dumps({"model_type": "qwen2", "quantization_config": {"quant_method": "compressed-tensors"}}),
                        encoding="utf-8",
                    )
            return 0, "量化完成"
        return 1, "未预期的 docker 调用"

    patch_docker(monkeypatch, run)
    client = client_with(tmp_path, monkeypatch)
    registered = client.post("/api/weights/local-path", json={"path": str(source), "note": ""})
    assert registered.status_code == 200

    refused = client.post("/api/quants", json={"assetId": registered.json()["id"], "quant": "int8"})
    assert refused.status_code == 400

    created = client.post("/api/quants", json={"assetId": registered.json()["id"], "quant": "fp8"})
    assert created.status_code == 200
    body = created.json()
    assert body["job"]["status"] == "ready"
    assert runs[0][runs[0].index("--entrypoint") + 1] == "python3"
    assert "QUANT=fp8" in runs[0]
    assert not any(str(arg).startswith("CALIBRATION_PATH=") for arg in runs[0])
    assert body["asset"]["name"] == "qwen-fp8"
    assert body["asset"]["localPath"].endswith("/qwen-fp8")
    listed = client.get("/api/quants")
    assert listed.status_code == 200
    assert [row["id"] for row in listed.json()] == [body["job"]["id"]]
    assert json.loads(Path(body["asset"]["localPath"], "config.json").read_text(encoding="utf-8"))["quantization_config"]
    assert len(runs) == 1

    again = client.post("/api/quants", json={"assetId": registered.json()["id"], "quant": "fp8"})
    assert again.status_code == 200
    assert again.json()["job"] is None
    assert again.json()["asset"]["id"] == body["asset"]["id"]
    assert len(runs) == 1


def test_awq_and_gptq_quant_pass_calibration_text(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AISERVER_BUILD_SYNC", "1")
    source = tmp_path / "qwen"
    source.mkdir()
    (source / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
    runs: list[list[str]] = []
    samples = "\n".join(f"第 {index} 条校准文本，用来看激活。" for index in range(8))

    def run(args, cwd=None):
        if args[:2] == ["image", "inspect"]:
            return 0, ""
        if args and args[0] == "run":
            runs.append(args)
            for arg in args:
                if arg.endswith(":/quantized"):
                    host = Path(arg.split(":")[0])
                    host.mkdir(parents=True, exist_ok=True)
                    (host / "config.json").write_text(
                        json.dumps({"model_type": "qwen2", "quantization_config": {"quant_method": "compressed-tensors"}}),
                        encoding="utf-8",
                    )
            return 0, "量化完成"
        return 1, "未预期的 docker 调用"

    patch_docker(monkeypatch, run)
    client = client_with(tmp_path, monkeypatch)
    registered = client.post("/api/weights/local-path", json={"path": str(source), "note": ""})
    asset_id = registered.json()["id"]
    short = client.post("/api/quants", json={"assetId": asset_id, "quant": "awq", "calibration": "只有一条"})
    assert short.status_code == 400

    created = client.post("/api/quants", json={"assetId": asset_id, "quant": "awq", "calibration": samples})
    assert created.status_code == 200
    body = created.json()
    assert body["job"]["status"] == "ready"
    assert body["asset"]["name"] == "qwen-awq"
    assert body["asset"]["note"].startswith("awq 量化自 ")
    assert "QUANT=awq" in runs[0]
    mounted = next(arg for arg in runs[0] if arg.endswith(":/opt/aiserver/calibration:ro"))
    payload = json.loads((Path(mounted.split(":")[0]) / "train.json").read_text(encoding="utf-8"))
    assert len(payload) == 8
    assert payload[0]["text"].startswith("第 0 条")

    gptq = client.post("/api/quants", json={"assetId": asset_id, "quant": "gptq"})
    assert gptq.status_code == 200
    assert gptq.json()["asset"]["name"] == "qwen-gptq"
    assert "QUANT=gptq" in runs[1]
    builtin = next(arg for arg in runs[1] if arg.endswith(":/opt/aiserver/calibration:ro"))
    rows = json.loads((Path(builtin.split(":")[0]) / "train.json").read_text(encoding="utf-8"))
    assert len(rows) >= 8
    assert "使用内置校准文本" in gptq.json()["job"]["logs"][0]


def test_sam3_quant_writes_a_checkpoint_file(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AISERVER_BUILD_SYNC", "1")
    source = tmp_path / "sam3.pt"
    source.write_bytes(b"checkpoint")
    runs: list[list[str]] = []

    def run(args, cwd=None):
        if args[:2] == ["image", "inspect"]:
            return 0, ""
        if args and args[0] == "run":
            runs.append(args)
            for arg in args:
                if arg.endswith(":/quantized"):
                    host = Path(arg.split(":")[0])
                    host.mkdir(parents=True, exist_ok=True)
                    (host / "checkpoint.pt").write_bytes(b"fp16")
            return 0, "量化完成"
        return 1, "未预期的 docker 调用"

    patch_docker(monkeypatch, run)
    client = client_with(tmp_path, monkeypatch)
    registered = client.post("/api/weights/local-path", json={"path": str(source), "note": ""})
    asset_id = registered.json()["id"]
    folder = tmp_path / "qwen-dir"
    folder.mkdir()
    (folder / "config.json").write_text("{}", encoding="utf-8")
    directory = client.post("/api/weights/local-path", json={"path": str(folder), "note": ""})
    refused = client.post(
        "/api/quants",
        json={"assetId": directory.json()["id"], "quant": "fp16", "image": "local/sam3-engine:latest"},
    )
    assert refused.status_code == 400

    created = client.post(
        "/api/quants",
        json={"assetId": asset_id, "quant": "fp16", "image": "local/sam3-engine:latest"},
    )
    assert created.status_code == 200
    body = created.json()
    assert body["job"]["status"] == "ready"
    assert body["asset"]["kind"] == "file"
    assert body["asset"]["name"] == "sam3-fp16.pt"
    assert body["asset"]["note"].startswith("fp16 量化自 ")
    assert "QUANT=fp16" in runs[0]
    assert "--gpus" not in runs[0]
    assert Path(body["asset"]["localPath"]).read_bytes() == b"fp16"

    again = client.post(
        "/api/quants",
        json={"assetId": asset_id, "quant": "fp16", "image": "local/sam3-engine:latest"},
    )
    assert again.json()["job"] is None
    assert again.json()["asset"]["id"] == body["asset"]["id"]
    assert len(runs) == 1

    int8 = client.post(
        "/api/quants",
        json={"assetId": asset_id, "quant": "int8", "image": "local/sam3-engine:latest"},
    )
    assert int8.status_code == 200
    assert int8.json()["asset"]["name"] == "sam3-int8.pt"
    assert "QUANT=int8" in runs[1]


def test_deploy_quantized_sam3_keeps_weight_dtype(tmp_path: Path, monkeypatch) -> None:
    weight = tmp_path / "outside" / "sam3-fp16.pt"
    weight.parent.mkdir()
    weight.write_bytes(b"fp16")
    calls: list[list[str]] = []

    def run(args, cwd=None):
        calls.append(list(args))
        if args[:2] == ["image", "inspect"]:
            return 0, "ok"
        if args[:2] == ["rm", "-f"]:
            return 0, ""
        if args[:2] == ["inspect", "-f"]:
            return 0, "true"
        if args and args[0] == "run":
            return 0, "cid"
        return 0, ""

    patch_docker(monkeypatch, run)
    client = client_with(tmp_path, monkeypatch)
    registered = client.post("/api/weights/local-path", json={"path": str(weight), "note": "fp16 量化自 /tmp/sam3.pt"})
    created = client.post(
        "/api/packages",
        json={
            "modelId": "sam3",
            "name": "sam3-fp16",
            "version": "1",
            "description": "",
            "weights": [{"role": "checkpoint", "assetId": registered.json()["id"], "quant": "fp16"}],
            "engine": _engine(),
        },
    )
    assert created.status_code == 200
    started = client.post("/api/deploys", json={"packageId": created.json()["manifest"]["metadata"]["id"]})
    assert started.status_code == 200
    run_args = next(args for args in calls if args and args[0] == "run")
    assert "WEIGHT_DTYPE=fp16" in run_args
    assert any(arg.endswith(":/opt/engine/serve.py:ro") for arg in run_args)


