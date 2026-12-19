#!/usr/bin/env bash
# One-time setup of a fresh Ubuntu 22.04 / 24.04 VM that will run ONLY this app (e.g. Oracle Always-Free Ampere A1).
# Installs Docker + Compose and opens ports 80 / 443 in the VM's own firewall. Safe to run again.
#   sudo bash deploy/setup_vm.sh
# Oracle Cloud also needs ports 80 and 443 opened in the VCN security list (console), see deploy/README.md.
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }
export DEBIAN_FRONTEND=noninteractive

if ! docker compose version >/dev/null 2>&1; then
  apt-get update -q
  # Ubuntu's own packages first; if this release has no docker-compose-v2, use Docker's official apt repository
  if ! apt-get install -y -q docker.io docker-compose-v2; then
    apt-get install -y -q ca-certificates curl
    install -m 0755 -d /etc/apt/keyrings
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
      > /etc/apt/sources.list.d/docker.list
    apt-get update -q
    apt-get install -y -q docker-ce docker-ce-cli containerd.io docker-compose-plugin
  fi
fi
systemctl enable --now docker
docker compose version

# Oracle's Ubuntu images reject new connections in iptables (INPUT ... REJECT). Allow web traffic and keep it after reboot.
for p in 80 443; do
  iptables -C INPUT -p tcp --dport "$p" -m state --state NEW -j ACCEPT 2>/dev/null \
    || iptables -I INPUT 1 -p tcp --dport "$p" -m state --state NEW -j ACCEPT
done
iptables -C INPUT -p udp --dport 443 -j ACCEPT 2>/dev/null || iptables -I INPUT 1 -p udp --dport 443 -j ACCEPT
if command -v netfilter-persistent >/dev/null; then netfilter-persistent save; fi
if command -v ufw >/dev/null && ufw status | grep -q "Status: active"; then ufw allow 80/tcp; ufw allow 443; fi
echo "setup done: $(uname -m), $(nproc) CPU, $(free -m | awk '/Mem:/{print $2}') MB RAM"
