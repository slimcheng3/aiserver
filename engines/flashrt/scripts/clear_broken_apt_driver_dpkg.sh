#!/usr/bin/env bash
# Clear half-installed apt ascend310p-driver (iF) without unloading live modules.
# Does NOT install a working driver — still need the board .run afterwards.
# Safe on OPI AI Station while /dev/davinci0 still exists: do not reboot yet.
set -euo pipefail
if [[ $(id -u) -ne 0 ]]; then
  echo "need root" >&2
  exit 1
fi
echo "kernel=$(uname -r) model=$(tr -d '\0' </proc/device-tree/model 2>/dev/null || true)"
if [[ -e /dev/davinci0 ]]; then
  echo "note: /dev/davinci0 still present — do not reboot until board .run is installed"
fi
for pkg in ascend310p-driver ascend310p-firmware; do
  if dpkg -l "$pkg" 2>/dev/null | grep -qE '^iF|^iU|^in'; then
    echo "force-remove broken $pkg"
    dpkg --remove --force-remove-reinstreq "$pkg" 2>/dev/null || true
  fi
done
dpkg -l 'ascend310p*' 2>/dev/null | tail -5 || true
echo "next: sudo bash engines/flashrt/scripts/recover_opi_ai_station_driver.sh /path/to/Ascend-hdk-310p-npu-driver_*.run"
