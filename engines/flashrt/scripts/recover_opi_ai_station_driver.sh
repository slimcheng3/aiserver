#!/usr/bin/env bash
# Recover / reinstall Ascend driver on Orange Pi AI Station (aarch64, kernel 5.10.0+).
#
# DO NOT reboot until a board-matched .run is installed: apt ascend310p-driver
# ships 6.8.0-generic kos and will not load on this kernel.
#
# Usage:
#   sudo bash engines/flashrt/scripts/recover_opi_ai_station_driver.sh /path/to/Ascend-hdk-310p-npu-driver_*.run
# Optional firmware:
#   sudo bash engines/flashrt/scripts/recover_opi_ai_station_driver.sh driver.run firmware.run
set -euo pipefail

if [[ $(id -u) -ne 0 ]]; then
  echo "need root" >&2
  exit 1
fi

driver_run=${1:-}
firmware_run=${2:-}
if [[ -z "$driver_run" || ! -f "$driver_run" ]]; then
  cat >&2 <<'EOF'
Usage: recover_opi_ai_station_driver.sh <driver.run> [firmware.run]

Board: OPI AI Station (aarch64, uname -r should be 5.10.0+).
Get packages from Orange Pi AI Station support page → 固件与驱动:
  http://www.orangepi.cn/html/hardWare/computerAndMicrocontrollers/service-and-support/Orange-Pi-AI-Station.html

Prefer the vendor package that matches this board/kernel (often named like
Ascend-hdk-310p-npu-driver_*_linux-aarch64*.run). Do NOT use the x86-64
"opiaistudio" PCIe-card package.
EOF
  exit 2
fi

model=$(tr -d '\0' </proc/device-tree/model 2>/dev/null || true)
echo "model=${model:-unknown} kernel=$(uname -r)"
if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "this helper is for aarch64 AI Station only" >&2
  exit 3
fi

# Clear broken apt half-install without unloading live modules if possible.
if dpkg -l ascend310p-driver 2>/dev/null | grep -q '^iF\|^iU\|^in'; then
  echo "clearing broken ascend310p-driver dpkg state (force-remove)"
  dpkg --remove --force-remove-reinstreq ascend310p-driver 2>/dev/null || true
fi
if dpkg -l ascend310p-firmware 2>/dev/null | grep -q '^iF\|^iU\|^in'; then
  dpkg --remove --force-remove-reinstreq ascend310p-firmware 2>/dev/null || true
fi

chmod +x "$driver_run"
echo "installing driver: $driver_run"
# quiet avoids interactive rebuild prompts; board packages usually ship matching kos
bash "$driver_run" --full --quiet --install-for-all \
  --install-username=HwHiAiUser --install-usergroup=HwHiAiUser \
  || bash "$driver_run" --upgrade --quiet --install-for-all \
  --install-username=HwHiAiUser --install-usergroup=HwHiAiUser

if [[ -n "$firmware_run" ]]; then
  if [[ ! -f "$firmware_run" ]]; then
    echo "firmware package missing: $firmware_run" >&2
    exit 4
  fi
  chmod +x "$firmware_run"
  echo "installing firmware: $firmware_run"
  bash "$firmware_run" --upgrade --quiet || bash "$firmware_run" --full --quiet
fi

if [[ -x /usr/local/Ascend/host_sys_init.sh ]]; then
  bash /usr/local/Ascend/host_sys_init.sh || true
fi
if [[ -x /usr/local/Ascend/host_servers_setup.sh ]]; then
  bash /usr/local/Ascend/host_servers_setup.sh || true
fi

echo "---- npu-smi ----"
npu-smi info || {
  echo "npu-smi still failing; a reboot may be required AFTER a successful board .run install" >&2
  exit 5
}
echo "driver recover OK"
