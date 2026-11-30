#!/bin/bash
# Installs fan-max and llama-server as systemd services and the llm-model switcher.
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
sudo tee /etc/systemd/system/llama-server.service >/dev/null <<EOF
[Unit]
Description=llama.cpp server (Qwen2.5-Coder FIM) on :8012
After=network-online.target
Wants=network-online.target
RequiresMountsFor=/mnt/nvme/srv/llm
[Service]
User=admin
WorkingDirectory=/mnt/nvme/srv/llm
Environment=LD_LIBRARY_PATH=/mnt/nvme/srv/llm/llama.cpp/build/bin
ExecStart=/mnt/nvme/srv/llm/llama.cpp/build/bin/llama-server -m /mnt/nvme/srv/llm/models/qwen2.5-coder-1.5b-instruct-q4_0.gguf --host 0.0.0.0 --port 8012 -t 4 -c 4096 -b 1024 -ub 512 --cache-reuse 256 --alias qwen2.5-coder-1.5b
Restart=on-failure
[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now fan-max llama-server
for i in $(seq 1 40); do curl -sf localhost:8012/health && break; sleep 1; done; echo
systemctl is-active llama-server fan-max
