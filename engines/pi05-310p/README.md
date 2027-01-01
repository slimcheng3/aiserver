# π0.5 昇腾 310P

这份运行时把 [IB_Robot `pi05_ascend_310p`](https://atomgit.com/openeuler/IB_Robot/tree/master/src/torch_models/torch_models/pi05_ascend_310p) 接到交付台的 OpenPI WebSocket 协议上，只给 Ascend 310P 用。

- 镜像：`local/pi05-ascend-310p-engine:latest`
- 权重：LeRobot 布局的 checkpoint 目录，需要 `model.safetensors`、`config.json` 和 processor 文件
- 分词器：checkpoint 里如果已有本地 tokenizer 目录就用它；否则用镜像里的 PaliGemma tokenizer
- 默认模式：`PI05_310P_MODE=fidelity`（Euler 10 步，语言长度 200）。也可设 `fast` 或 `fast-plus`
- 首次加载会编译 TorchAir 图，缓存写在容器的 `/var/cache/pi05-torchair`，部署时会挂到宿主机 `data/pi05-310p-cache`

LeRobot 用 IB_Robot 自带的 0.6.0 源码，因为 PyPI 包要求 Python 3.12，而 CANN 8.3 底包是 3.11。

上游图缓存按 TorchAir B238 ABI 1.0.2 校验。本机 CANN 8.3 / torch_npu 2.8 是 1.0.3，接口仍是同一套 load/save/get_cache_bin，运行时接受 1.0.2、1.0.3、1.0.5。

上游许可见 `upstream/LICENSE` 和 `upstream/NOTICE`。LeRobot 许可见 `lerobot/LICENSE`。
