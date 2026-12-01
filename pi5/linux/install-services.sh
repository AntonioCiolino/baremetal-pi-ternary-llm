#!/bin/bash
# Installs fan-max and llama-server (router mode) as systemd services, router.ini and llm-model.
# Run on the Pi from a copy of this directory: bash install-services.sh
set -e
cd "$(dirname "$0")"
sudo install -m 755 fan-max.sh /usr/local/bin/fan-max.sh
sudo install -m 755 llm-model /usr/local/bin/llm-model
sudo tee /etc/systemd/system/fan-max.service >/dev/null <<EOF
[Unit]
Description=Hold the Pi 5 fan at full speed
[Service]
ExecStart=/usr/local/bin/fan-max.sh
Restart=always
[Install]
WantedBy=multi-user.target
EOF
# llama-server in router mode: all models in /mnt/nvme/srv/llm/models, base coder preloaded.
sudo install -m 644 llama-server.service /etc/systemd/system/llama-server.service
install -m 644 router.ini /mnt/nvme/srv/llm/router.ini
sudo systemctl daemon-reload
sudo systemctl enable --now fan-max llama-server
for i in $(seq 1 40); do curl -sf localhost:8012/health && break; sleep 1; done; echo
systemctl is-active llama-server fan-max
