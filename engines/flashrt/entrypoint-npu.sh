#!/usr/bin/env bash
# Ascend FlashRT container entry: load CANN env, then pick AICPU OPP path.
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

cd /opt/engine
exec "$@"
