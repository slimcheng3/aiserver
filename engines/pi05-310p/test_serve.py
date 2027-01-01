"""Observation mapping and tokenizer lookup for the 310P PI0.5 wrapper."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

import serve


def _libero_config():
    return SimpleNamespace(
        image_features={
            "observation.images.image": SimpleNamespace(shape=(3, 256, 256)),
            "observation.images.image2": SimpleNamespace(shape=(3, 256, 256)),
            "observation.images.empty_camera_0": SimpleNamespace(shape=(3, 224, 224)),
        },
        input_features={
            "observation.images.image": SimpleNamespace(shape=(3, 256, 256)),
            "observation.images.image2": SimpleNamespace(shape=(3, 256, 256)),
            "observation.state": SimpleNamespace(shape=(8,)),
            "observation.images.empty_camera_0": SimpleNamespace(shape=(3, 224, 224)),
        },
    )


def test_openpi_libero_observation_maps_to_chw_float() -> None:
    image = np.zeros((16, 20, 3), dtype=np.uint8)
    image[..., 0] = 255
    obs = {
        "observation/image": image,
        "observation/wrist_image": np.zeros((3, 12, 10), dtype=np.uint8),
        "observation/state": np.arange(8, dtype=np.float32),
        "prompt": "pick up the bowl",
    }
    prepared = serve.to_lerobot_observation(obs, _libero_config())
    assert prepared["observation.images.image"].shape == (3, 16, 20)
    assert prepared["observation.images.image"].dtype == np.float32
    assert prepared["observation.images.image"][0, 0, 0] == 1.0
    assert prepared["observation.images.image2"].shape == (3, 12, 10)
    assert "observation.images.empty_camera_0" not in prepared
    assert prepared["observation.state"].tolist() == list(range(8))
    assert prepared["task"] == "pick up the bowl"


def test_resolve_tokenizer_prefers_bundle_then_fallback(tmp_path: Path) -> None:
    bundle = tmp_path / "ckpt"
    bundle.mkdir()
    (bundle / "policy_preprocessor.json").write_text(
        '{"steps":[{"config":{"tokenizer_name":"google/paligemma-3b-pt-224"}}]}',
        encoding="utf-8",
    )
    fallback = tmp_path / "paligemma"
    fallback.mkdir()
    (fallback / "tokenizer.json").write_text("{}", encoding="utf-8")
    assert serve.resolve_tokenizer(bundle, str(fallback)) == str(fallback.resolve())

    local = bundle / "bert-base-uncased"
    local.mkdir()
    (local / "tokenizer.model").write_bytes(b"spm")
    (bundle / "policy_preprocessor.json").write_text(
        '{"steps":[{"config":{"tokenizer_name":"bert-base-uncased"}}]}',
        encoding="utf-8",
    )
    assert serve.resolve_tokenizer(bundle, str(fallback)) == str(local.resolve())
