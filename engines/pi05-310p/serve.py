"""π0.5 昇腾 310P。对外是 OpenPI 的 WebSocket 策略协议。

连上后服务端先发一条 msgpack metadata。之后每条请求是 msgpack 观测，
响应是 msgpack 动作字典，并带上 server_timing。出错时先发一段纯文本
traceback，再用 1011 关掉这条连接。GET /healthz 返回 OpenPI 的纯文本
OK；GET /health 仍返回 JSON，给交付台的健康检查用。
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import http
import json
import os
import time
import traceback
from pathlib import Path

# Must be set before torch_npu is imported.
os.environ.setdefault("TASK_QUEUE_ENABLE", "0")

import msgpack
import numpy as np
import websockets.asyncio.server as ws_server
import websockets.exceptions
import websockets.frames

WEIGHTS_PATH = os.environ.get("WEIGHTS_PATH", "/weights/checkpoint")
PORT = int(os.environ.get("PORT", "8000"))
MODE = os.environ.get("PI05_310P_MODE", "fidelity").strip() or "fidelity"
TOKENIZER_PATH = os.environ.get("TOKENIZER_PATH", "/opt/engine/tokenizer")
METADATA: dict = {}

_TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "tokenizer_config.json")
_IMAGE_ALIASES = (
    ("observation/image", "image", "observation/exterior_image_1_left", "observation.images.image"),
    ("observation/wrist_image", "wrist_image", "observation/wrist_image_left", "observation.images.image2"),
    ("observation/wrist_image_right", "wrist_image_right", "observation.images.image3"),
)


def pack_array(obj):
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    return obj


def unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


Packer = functools.partial(msgpack.Packer, default=pack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=unpack_array)


def parse_image(image) -> np.ndarray:
    """Match openpi's image parse: float [0, 1] to uint8, CHW to HWC."""
    array = np.asarray(image)
    if np.issubdtype(array.dtype, np.floating):
        array = (255 * array).astype(np.uint8)
    if array.ndim == 3 and array.shape[0] == 3:
        array = np.moveaxis(array, 0, -1)
    return np.ascontiguousarray(array)


def image_to_chw_float(image) -> np.ndarray:
    """310P layout-aware resize wants packed float32 CHW in [0, 1]."""
    array = parse_image(image)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"图像需要是 HWC RGB，收到 shape={array.shape}")
    chw = np.moveaxis(array, -1, 0).astype(np.float32) / 255.0
    return np.ascontiguousarray(chw)


def _feature_shape(feature) -> tuple[int, ...]:
    shape = getattr(feature, "shape", feature)
    if isinstance(shape, dict):
        shape = shape.get("shape")
    return tuple(int(item) for item in shape)


def _image_keys(config) -> list[str]:
    features = getattr(config, "image_features", None)
    if features:
        return list(features)
    inputs = getattr(config, "input_features", {}) or {}
    return [key for key in inputs if str(key).startswith("observation.images.")]


def _lookup(obs: dict, names: tuple[str, ...] | list[str]):
    for name in names:
        if name in obs and obs[name] is not None:
            return obs[name]
    return None


def to_lerobot_observation(obs: dict, config) -> dict:
    """Map an OpenPI or LeRobot observation onto the checkpoint feature keys."""
    if not isinstance(obs, dict):
        raise ValueError("观测需要是字典")
    prepared: dict = {}
    image_keys = _image_keys(config)
    unused_aliases = list(_IMAGE_ALIASES)
    for key in image_keys:
        value = _lookup(obs, (key, key.rsplit(".", 1)[-1]))
        if value is None and unused_aliases:
            value = _lookup(obs, unused_aliases.pop(0))
        elif value is not None and unused_aliases:
            unused_aliases.pop(0)
        if value is None:
            if "empty_camera" in key:
                continue
            raise ValueError(f"观测缺少相机 {key}")
        prepared[key] = image_to_chw_float(value)

    state = _lookup(obs, ("observation.state", "state", "observation/state", "proprio"))
    if state is None:
        joints = obs.get("observation/joint_position")
        if joints is not None:
            joints = np.asarray(joints).reshape(-1)
            gripper = obs.get("observation/gripper_position")
            state = joints if gripper is None else np.concatenate([joints, np.asarray(gripper).reshape(-1)])
    if state is None:
        raise ValueError("观测缺少 observation.state")
    prepared["observation.state"] = np.asarray(state, dtype=np.float32).reshape(-1)

    inputs = getattr(config, "input_features", {}) or {}
    if "observation.current" in inputs and "observation.current" not in prepared:
        current = _lookup(obs, ("observation.current", "current"))
        prepared["observation.current"] = (
            np.asarray(current, dtype=np.float32).reshape(-1)
            if current is not None
            else prepared["observation.state"].copy()
        )

    prompt = obs.get("task", obs.get("prompt", obs.get("text", "")))
    prepared["task"] = "" if prompt is None else str(prompt)
    return prepared


def _tokenizer_ready(path: Path) -> bool:
    return path.is_dir() and any((path / name).is_file() for name in _TOKENIZER_FILES)


def resolve_tokenizer(bundle: Path, fallback: str = TOKENIZER_PATH) -> str:
    """Prefer a tokenizer directory inside the checkpoint, then the image copy."""
    preprocessor = bundle / "policy_preprocessor.json"
    names: list[str] = []
    if preprocessor.is_file():
        try:
            payload = json.loads(preprocessor.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        names.extend(_tokenizer_names(payload))
    for name in names:
        candidate = Path(name)
        if not candidate.is_absolute():
            candidate = bundle / candidate
        if _tokenizer_ready(candidate):
            return str(candidate.resolve())
    for name in ("tokenizer", "paligemma-3b-pt-224", "bert-base-uncased"):
        candidate = bundle / name
        if _tokenizer_ready(candidate):
            return str(candidate.resolve())
    fallback_path = Path(fallback)
    if _tokenizer_ready(fallback_path):
        return str(fallback_path.resolve())
    raise FileNotFoundError(
        f"{bundle} 没有本地 tokenizer，镜像里也没有 {fallback}。"
        "310P 引擎需要一份能离线加载的 tokenizer 目录。"
    )


def _tokenizer_names(value) -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"tokenizer_name", "paligemma_tokenizer_name"} and isinstance(item, str) and item:
                found.append(item)
            else:
                found.extend(_tokenizer_names(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(_tokenizer_names(item))
    return found


def _packable(value):
    if isinstance(value, dict):
        if "action" in value and "actions" not in value:
            value = {**value, "actions": value["action"]}
        return {key: _packable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_packable(item) for item in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return value
    detach = getattr(value, "detach", None)
    if callable(detach):
        array = detach().cpu().numpy()
        if getattr(array, "ndim", 0) == 3 and array.shape[0] == 1:
            array = array[0]
        return array
    return value


def _dummy_observation(config) -> dict:
    obs: dict = {"prompt": "warmup", "observation.state": None}
    inputs = getattr(config, "input_features", {}) or {}
    state = inputs.get("observation.state")
    dim = _feature_shape(state)[0] if state is not None else 8
    obs["observation.state"] = np.zeros(dim, dtype=np.float32)
    for key in _image_keys(config):
        if "empty_camera" in key:
            continue
        feature = (getattr(config, "image_features", {}) or inputs).get(key)
        shape = _feature_shape(feature) if feature is not None else (3, 224, 224)
        _, height, width = shape if len(shape) == 3 else (3, 224, 224)
        obs[key] = np.zeros((height, width, 3), dtype=np.uint8)
    return obs


def _as_tensors(observation: dict) -> dict:
    import torch

    converted = {}
    for key, value in observation.items():
        if isinstance(value, np.ndarray):
            converted[key] = torch.from_numpy(np.ascontiguousarray(value))
        else:
            converted[key] = value
    return converted


class Pi05Ascend310PRuntime:
    def __init__(self, policy, preprocessor, postprocessor, config, device, provider=None):
        self.policy = policy
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.config = config
        self.device = device
        self.provider = provider

    def infer(self, obs: dict) -> dict:
        import torch

        observation = to_lerobot_observation(obs, self.config)
        transform = getattr(self.provider, "preprocess_inputs", None)
        if transform is not None:
            observation = dict(transform(observation, config=self.config))
        batch = self.preprocessor(_as_tensors(observation))
        with torch.inference_mode():
            action = self.policy.predict_action_chunk(batch)
        unpacked = self.postprocessor(action)
        packed = _packable(unpacked)
        if isinstance(packed, dict):
            if "actions" not in packed and "action" in packed:
                packed["actions"] = packed["action"]
            return packed
        return {"actions": packed}


def load(weights_path: str) -> Pi05Ascend310PRuntime:
    bundle = Path(weights_path)
    if not bundle.is_dir():
        raise FileNotFoundError(f"π0.5 的权重需要是 checkpoint 目录：{weights_path}")
    if not (bundle / "model.safetensors").is_file():
        raise FileNotFoundError(f"{weights_path} 里没有 model.safetensors")

    import torch
    import torch_npu
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors

    from torch_models.pi05_ascend_310p.inference_config import deployment_parameters
    from torch_models.policy_provider import resolve_policy_provider

    if MODE not in {"fidelity", "fast", "fast-plus"}:
        raise ValueError(f"PI05_310P_MODE 只能是 fidelity、fast 或 fast-plus，收到 {MODE!r}")

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    device_name = torch.npu.get_device_name(0)
    tokenizer_path = resolve_tokenizer(bundle)
    extra = deployment_parameters(MODE)
    deployment_name = "torch-npu-fast-plus" if MODE == "fast-plus" else f"torch-npu-{MODE}"

    config = PreTrainedConfig.from_pretrained(str(bundle), local_files_only=True)
    provider = resolve_policy_provider("pi05", "torch", "npu")
    if provider is None:
        raise RuntimeError("没有解析到 pi05/torch/npu provider")
    if provider.validate_deployment_name is not None:
        provider.validate_deployment_name(deployment_name, extra)
    options = {}
    if provider.resolve_load_options is not None:
        options = dict(provider.resolve_load_options(config=config, extra_parameters=extra))
    config = provider.configure_config(config, model_dtype="fp16")
    config.device = str(device)
    # Checkpoint may enable LeRobot torch.compile, which uses inductor and Triton.
    # 310P inference compiles prefix/denoise graphs with TorchAir instead.
    config.compile_model = False
    if getattr(config, "pretrained_backbone_weights", None) is not None:
        config.pretrained_backbone_weights = None
    provider.validate(
        config=config,
        bundle_root=bundle,
        tokenizer_path=tokenizer_path,
        device_name=device_name,
    )
    policy = provider.policy_class.from_pretrained(
        str(bundle),
        config=config,
        local_files_only=True,
        strict=True,
        **provider.load_options,
        **options,
    )
    moved = policy.to(device)
    if moved is not None:
        policy = moved
    policy.model.half()
    fingerprint = hashlib.sha256(f"{bundle.resolve()}|{MODE}|{device_name}".encode("utf-8")).hexdigest()
    provider.prepare(
        policy=policy,
        deployment_fingerprint=fingerprint,
        torch_module=torch,
        torch_npu_module=torch_npu,
        device_name=device_name,
    )
    evaluated = policy.eval()
    if evaluated is not None:
        policy = evaluated
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=str(bundle),
        preprocessor_overrides={
            "device_processor": {"device": str(device)},
            "tokenizer_processor": {"tokenizer_name": tokenizer_path},
        },
        postprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    if provider.configure_processors is not None:
        provider.configure_processors(preprocessor=preprocessor, postprocessor=postprocessor, config=config)

    runtime = Pi05Ascend310PRuntime(policy, preprocessor, postprocessor, config, device, provider)
    print(f"开始预热 π0.5 310P，模式 {MODE}，tokenizer {tokenizer_path}", flush=True)
    runtime.infer(_dummy_observation(config))
    print("预热完成", flush=True)
    METADATA.update(
        {
            "engine": "pi05-ascend-310p",
            "mode": MODE,
            "device": device_name,
        }
    )
    return runtime


def infer(model: Pi05Ascend310PRuntime, obs: dict) -> dict:
    return model.infer(obs)


def health_check(connection, request):
    path = request.path.split("?", 1)[0]
    if path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    if path == "/health":
        response = connection.respond(http.HTTPStatus.OK, '{"status":"ok"}')
        del response.headers["Content-Type"]
        response.headers["Content-Type"] = "application/json"
        return response
    return None


async def serve(model, infer_fn, host: str = "0.0.0.0", port: int = PORT):
    lock = asyncio.Lock()

    async def handler(websocket):
        packer = Packer()
        await websocket.send(packer.pack(METADATA))
        prev_total_time = None
        while True:
            try:
                start = time.monotonic()
                message = await websocket.recv()
                if isinstance(message, str):
                    raise ValueError("观测需要是 msgpack 二进制帧")
                obs = unpackb(message)
                infer_start = time.monotonic()
                async with lock:
                    action = await asyncio.to_thread(infer_fn, model, obs)
                infer_time = time.monotonic() - infer_start
                if not isinstance(action, dict):
                    action = {"actions": action}
                action = dict(action)
                action["server_timing"] = {"infer_ms": infer_time * 1000}
                if prev_total_time is not None:
                    action["server_timing"]["prev_total_ms"] = prev_total_time * 1000
                await websocket.send(packer.pack(action))
                prev_total_time = time.monotonic() - start
            except websockets.exceptions.ConnectionClosed:
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise

    return await ws_server.serve(
        handler,
        host,
        port,
        compression=None,
        max_size=None,
        process_request=health_check,
    )


async def _main() -> None:
    model = load(WEIGHTS_PATH)
    server = await serve(model, infer, "0.0.0.0", PORT)
    print(f"π0.5 310P 运行时监听 {PORT}，OpenPI WebSocket，权重 {WEIGHTS_PATH}，模式 {MODE}", flush=True)
    await server.serve_forever()


def main() -> None:
    asyncio.run(_main())


if __name__ == "__main__":
    main()
