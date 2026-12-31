#!/usr/bin/env bash
# Smoke local/flashrt-engine:latest on Ascend310P — tensor alloc on NPU.
# Usage: bash engines/flashrt/scripts/smoke_npu_tensor.sh [image]
set -euo pipefail
image=${1:-local/flashrt-engine:latest}
devices=()
for d in /dev/davinci0 /dev/davinci_manager /dev/svm0 /dev/hisi_hdc /dev/ascend_manager /dev/upgrade; do
  [[ -e "$d" ]] && devices+=(--device "$d")
done
if [[ ${#devices[@]} -eq 0 ]]; then
  echo "no /dev/davinci* — cannot smoke" >&2
  exit 2
fi
args=(run --rm --network=host "${devices[@]}")
[[ -d /usr/local/Ascend/driver ]] && args+=(-v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro)
# Do not force host nnrt AICPU; entrypoint prefers container toolkit.
[[ -d /usr/local/Ascend/nnrt ]] && args+=(-v /usr/local/Ascend/nnrt:/usr/local/Ascend/nnrt:ro)
args+=(--entrypoint /opt/engine/entrypoint-npu.sh "$image" python3 -c "
import torch, torch_npu, os
print('AICPU', os.environ.get('ASCEND_AICPU_PATH'))
print('torch', torch.__version__, 'torch_npu', torch_npu.__version__, 'available', torch.npu.is_available())
print('name', torch.npu.get_device_name(0))
x = torch.ones(2, device='npu')
print('tensor', float(x.sum().cpu()))
")
exec docker "${args[@]}"
