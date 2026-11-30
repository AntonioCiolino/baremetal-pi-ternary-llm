#!/bin/bash
# Holds the Pi 5 fan at full speed. The kernel thermal governor keeps resetting it, so re-apply every 2 s.
# Stop with: sudo pkill -f fan-max.sh   (the kernel takes control back on its next temperature step)
CD=/sys/class/thermal/cooling_device0
H=$(ls -d /sys/devices/platform/cooling_fan/hwmon/hwmon* | head -1)
MAX=$(cat $CD/max_state)
while true; do
  echo $MAX > $CD/cur_state 2>/dev/null
  echo 255 > $H/pwm1 2>/dev/null
  sleep 2
done
