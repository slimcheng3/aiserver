# Ascend 310P1 FlashRT（Pi0.5）

FlashRT 原生 NPU 内核支持双目标：

| SoC | AICore 架构 | Cube/AICore | Vector blocks | CANN 底包（按宿主机 nnrt） |
|---|---|---|---|---|
| Ascend910B4 | `dav-c220` | 20 | 40 | nnrt 8.3 → `8.3.rc2-910b-…`；nnrt≥8.5 → `9.1.0-910b-…-devel` |
| Ascend310P1 | `dav-m200` | 10 | 8 | nnrt 8.3 → `8.3.rc2-310p-…`；nnrt≥8.5 → `9.1.0-310p-…-devel` |

本机（OPI AI Station）常见：**nnrt 8.3.RC1** → 容器走 CANN **8.3** + `torch==2.8.0` / `torch-npu==2.8.0`，避免 OPP E30006。

## 构建

aiserver 在本机检测到昇腾时，会按芯片系列与宿主机 `nnrt` 主线传入：

- `SOC_VERSION`：`Ascend310P1` / `Ascend910B4`
- `BASE_IMAGE`：见上表
- `TORCH_VERSION` / `TORCH_NPU_VERSION`：8.3→`2.8.0`；9.1→`2.12.0` / `2.12.0.post2`

```bash
# 本机 310P1 + nnrt 8.3
ASCEND_SOC_VERSION=Ascend310P1 bash engines/flashrt/upstream/scripts/npu/build.sh
```

环境变量：

- `ASCEND_SOC_VERSION` — `Ascend310P1` 或 `Ascend910B4`
- `AISERVER_FLASHRT_NPU_BASE` — 覆盖 CANN 底包
- `AISERVER_FLASHRT_NNRT_SERIES` — 强制 `8.3` 或 `9.1`
- `FLASHRT_ENABLE_NPU_GROOT_N17=ON` — 仅 910B4；在 310P1 上会直接失败（本期未移植）

## 加载契约

每个 `.so` 导出 `flashrt_npu_soc_version` / `flashrt_npu_cube_cores` / `flashrt_npu_vec_blocks`。  
Python `flash_rt.npu.core.abi.verify` 要求编译目标与当前设备名一致，不再依赖 `FLASHRT_NPU_SKIP_SOC_CHECK`。

## BF16 → FP16 存储层

310P1 平台 intrinsic **没有 BF16**（仅 FP16/FP32）。`flashrt_bf16` 在 310P 上别名为 `float16_t`（见 `csrc/npu/bf16_compat.h`）。910B4 仍用原生 `bfloat16_t`。

## Fixpipe / Attention

dav-m200 **不支持 AscendC Fixpipe**。因此：

- `libflashrt_npu.so`（vector，含无 DataCopyPad 的 ImagePatches）与 `libflashrt_npu_cube.so`（gate/up）为真实 310P 内核
- `libflashrt_npu_decoder.so`：Matmul+vector dequant（`decoder_gemm_310p.cpp` + `decoder_tiling_310p.cpp`）；NZ 布局仍返回 6
- `libflashrt_npu_attn.so`：ABI 占位（launch 返回 99）；部署设 `FLASHRT_NPU_TRANSPOSED_ATTENTION=0` 走 `npu_incre_flash_attention`

## 范围

本期仅 Pi0.5 四个库：`libflashrt_npu.so`、`libflashrt_npu_cube.so`、`libflashrt_npu_decoder.so`、`libflashrt_npu_attn.so`。

## 部署验收（本机）

- 镜像 `ASCEND_SOC_VERSION=Ascend310P1`，四个 `.so` 字符串均为 `Ascend310P1`
- 镜像与部署都**不要**再带 `FLASHRT_NPU_SKIP_SOC_CHECK`
- 310P 部署注入 `FLASHRT_NPU_TRANSPOSED_ATTENTION=0`
- 设备挂载：910 常见 `/dev/devmm_svm`；本机 310P1 只有 `/dev/svm0`，aiserver 会两者都尝试挂载（缺的跳过）
- 部署挂载宿主机 `/usr/local/Ascend/nnrt`，并设 `ASCEND_AICPU_PATH=/usr/local/Ascend/nnrt/latest`

## 设备起不来：`Package_Error_Verify_OPP(E30006)`

与 FlashRT SoC 无关。本机实测阻塞点：

1. **host / 容器 runtime 不对齐**（主因）
   - 容器 CANN **9.1.0** OPP 要求 `runtime >= 8.5`
   - 宿主机 `nnrt` 为 **8.3.RC1** → **不要升 host**：把容器降到 CANN **8.3** + torch-npu **2.8.0**
2. **SVM 设备名**：容器若未挂到 `/dev/svm0`（或 `/dev/devmm_svm`），device retain 也会失败
3. dmesg 曾见 `ascend_queue: Unknown symbol devmm_get_pages_list` —— driver 模块不完整/不匹配

## 本机驱动注意（OPI AI Station）

本机 `/proc/device-tree/model` 为 **OPI AI Station**，内核 **`5.10.0+`**（aarch64）。旧驱动为 run 包 **7.6.T7 / scene 26.0.t1**。

**不要**直接 `apt install ascend310p-driver`：deb 预编译 `.ko` 是 `6.8.0-41-generic`，对不上本机 vermagic。

资料下载（香橙派 AI Station → 固件与驱动，百度网盘）：

- 页面：http://www.orangepi.cn/html/hardWare/computerAndMicrocontrollers/service-and-support/Orange-Pi-AI-Station.html  
- 网盘：https://pan.baidu.com/s/1LC50SxR-WTmDxepeujlmhw?pwd=ew9t  
- 选 **aarch64 / AI Station** 包；不要用 x86 的 `opiaistudio` PCIe 卡包

恢复：

```bash
sudo bash engines/flashrt/scripts/recover_opi_ai_station_driver.sh \
  /path/to/Ascend-hdk-310p-npu-driver_*.run \
  [/path/to/Ascend-hdk-310p-npu-firmware_*.run]
```

半安装失败后的现场：

- `dpkg` 可能显示 `ascend310p-driver` 为 `iF`
- 旧 `.ko` 可能仍在内存，`/dev/davinci0`、`/dev/svm0` 仍在 → **恢复成功前不要 reboot**
- 捞回的旧用户态库：`data/ascend-recovery/`（见其中 README）

### 本机当前进度（容器侧已完成）

- `local/flashrt-engine:latest` 已按宿主机 nnrt **8.3** 重建：底包 `quay.io/ascend/cann:8.3.rc2-310p-ubuntu22.04-py3.11`，`torch`/`torch-npu` **2.8.0**，SoC=`Ascend310P1`
- aiserver 会自动选这套栈（`host_nnrt_series()` → `8.3`）
- 冒烟：能 `is_available`、认出 `Ascend310P1`、四个 `.so` 在；**tensor 仍失败**（日志里还有 E30006），与宿主机驱动半坏一致
- **仍阻塞**：`ascend310p-driver` apt 半安装（`iF` / dcmi **-8010**）。用原厂 `.run` 恢复后再部署 pi05（恢复成功前不要 reboot）
