#!/usr/bin/env bash
# One-time setup of a fresh Ubuntu 22.04/24.04 VM (Azure, Oracle Cloud, or any VPS).
# Run as the default user (ubuntu) from the repo root:  bash deploy/server_setup.sh
set -euo pipefail

echo "== Docker"
if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
fi

echo "== Firewall: open 80/443 in iptables (Oracle Ubuntu images reject everything but SSH; harmless elsewhere)"
for port in 80 443; do
  sudo iptables -C INPUT -p tcp --dport "$port" -m state --state NEW -j ACCEPT 2>/dev/null \
    || sudo iptables -I INPUT 1 -p tcp --dport "$port" -m state --state NEW -j ACCEPT
done
if command -v netfilter-persistent >/dev/null; then sudo netfilter-persistent save; fi

echo "== 4 GB swap (headroom on a 4 GB VM while the index loads)"
if ! swapon --show | grep -q /swapfile; then
  sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

mkdir -p logs data/processed indexes/vectors
[ -f deploy/.env ] || { cp deploy/.env.example deploy/.env; echo "Created deploy/.env: fill in SITE_DOMAIN and API keys."; }

cat <<'MSG'

Done. Next:
  1. Log out and back in (so your user can run docker without sudo).
  2. Unpack the data bundle in the repo root:  tar xzf ~/deploy_bundle.tar.gz
  3. Edit deploy/.env (SITE_DOMAIN, API keys).
  4. docker compose -f deploy/docker-compose.yml up -d --build
  5. docker compose -f deploy/docker-compose.yml logs -f app   (wait for "Application startup complete")
Also allow inbound TCP 80 and 443 in the cloud firewall: Azure NSG or Oracle VCN security list (docs/deploy.md).
MSG
