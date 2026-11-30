#!/bin/sh
# Adds Wi-Fi to the Pi boot card (the card mounted as /Volumes/bootfs) and makes cloud-init
# re-apply the network config on the next boot. The password is typed here, hidden, and goes
# only into the card's network-config file.
set -eu
B=/Volumes/bootfs
SSID="Urban Paradise"
[ -f "$B/cmdline.txt" ] && [ -f "$B/user-data" ] || { echo "bootfs not mounted: put the Pi boot card in the Mac first"; exit 1; }
printf 'Wi-Fi password for "%s": ' "$SSID"
stty -echo; read -r PSK; stty echo; echo
[ -n "$PSK" ] || { echo "empty password"; exit 1; }
case "$PSK" in *\"*|*\\*) echo "password contains a quote or backslash; edit network-config by hand"; exit 1;; esac
umask 077
cat > "$B/network-config" <<EOF
network:
  version: 2
  ethernets:
    eth0:
      dhcp4: true
      optional: true
  wifis:
    wlan0:
      dhcp4: true
      optional: true
      regulatory-domain: US
      access-points:
        "$SSID":
          password: "$PSK"
          band: 5GHz
EOF
# a new instance id makes cloud-init treat the next boot as a first boot and re-apply this file
sed -i '' "s/^instance_id:.*/instance_id: rpios-wifi-$(date +%s)/" "$B/meta-data"
sync
diskutil eject "$B" >/dev/null && echo "done: card ejected, put it back in the Pi and power it on"
