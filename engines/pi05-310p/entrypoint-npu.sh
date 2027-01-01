#!/usr/bin/env bash
# Ascend 310P PI0.5 container entry: load CANN env, then pick AICPU OPP path.
set -euo pipefail

for cand in \
  /usr/local/Ascend/ascend-toolkit/set_env.sh \
  /usr/local/Ascend/cann-9.1.0/bin/setenv.bash \
  /usr/local/Ascend/nnrt/set_env.sh
do
  if [[ -f "$cand" ]]; then
    # shellcheck disable=SC1090
    source "$cand"
    break
  fi
done

# Prefer the container's own toolkit AICPU when present (CANN 8.3/9.1 image).
# set_env may reset ASCEND_AICPU_PATH; host nnrt is only a fallback for older
# images that lack Ascend310P aicpu packages (or when explicitly forced).
if [[ -n "${ASCEND_AICPU_PATH:-}" && -d "${ASCEND_AICPU_PATH}" ]]; then
  export ASCEND_AICPU_PATH
elif [[ -d /usr/local/Ascend/ascend-toolkit/latest/opp/Ascend310P/aicpu ]]; then
  export ASCEND_AICPU_PATH=/usr/local/Ascend/ascend-toolkit/latest
elif [[ -d /usr/local/Ascend/nnrt/latest ]]; then
  export ASCEND_AICPU_PATH=/usr/local/Ascend/nnrt/latest
fi

# Driver userspace lives in driver/lib64 as well as lib64/driver. AICPU looks
# up libaicpu_scheduler.so on LD_LIBRARY_PATH, not only under /usr/lib64.
driver_lib64=/usr/local/Ascend/driver/lib64
if [[ -d "$driver_lib64" ]]; then
  export LD_LIBRARY_PATH="${driver_lib64}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
# Half-installed host drivers can miss userspace libs such as
# libascend_drvupgrade.so. Deploy mounts recovered copies here.
if [[ -d /opt/ascend-recovery ]]; then
  export LD_LIBRARY_PATH="/opt/ascend-recovery${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# CANN 8.3 finds tikcpp headers from dirname(bisheng)/../../tikcpp.
# set_env puts latest/bin first; that symlink makes the lookup miss
# kernel_operator.h and AddLayerNorm JIT compile fails.
compiler_bin=/usr/local/Ascend/ascend-toolkit/latest/compiler/ccec_compiler/bin
if [[ -x "$compiler_bin/bisheng" ]]; then
  export PATH="${compiler_bin}:${PATH}"
  export BISHENG_REAL_PATH="${compiler_bin}/bisheng"
fi

# 310P graph capture is unstable if the NPU task queue is left on.
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-0}"

cd /opt/engine
exec "$@"
