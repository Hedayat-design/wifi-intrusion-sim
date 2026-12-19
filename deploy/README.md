# Hosting the system publicly (Ubuntu VPS + CyberPanel)

Target: **https://wifi.smile-fintech.com**, fully public (decided by the user, Dec 17 2026). The whole system
(MQTT broker, scenario engine, inference, dashboard) runs in Docker on the VPS. CyberPanel's web server
(OpenLiteSpeed) handles the domain and the SSL certificate and passes requests to the dashboard.

```
visitor ──https──> OpenLiteSpeed (CyberPanel, ports 80/443) ──> 127.0.0.1:8000 dashboard (Docker)
                                                                   │ private Docker network
                                         broker (no public port) ── engine ── inference
```

What is different from running it on a PC (`docker-compose.server.yml`, `PUBLIC_MODE=1`):
- Nothing but the website is reachable from the internet: the dashboard listens on 127.0.0.1 only and the MQTT
  broker has no published port. So the "Live ESP32" source is switched off (a real ESP32 can't reach the broker).
- **One simulation is shared by every visitor**: if one visitor picks "3 people trapped", everyone sees it. The
  engine starts with auto-play on; a visitor's own scene choice stops auto-play.
- Limits per visitor: 4 commands per second, 2 CSV uploads per minute (5 MB each, only the newest 20 kept),
  at most 100 open live views. Every command is rebuilt from known fields, and the engine streams uploaded files
  only from `data/uploads` (before this, a command could make the engine read any file).
- The page footer credits the datasets. The site replays TEST-split data derived from WiCount / WiFall (no licence
  stated) and Wallhack1.8k (CC BY 4.0, its page says non-commercial research only): keep the site a
  non-commercial student demo. CSI-Bench data is not on the server (only measured numbers in the result tables).

## Server size: measured, not guessed

Dec 17 2026, on Oracle Cloud's free **VM.Standard.E2.1.Micro** (1 GB RAM, small throttled CPU share) that also
hosts another site: the full system was built and started with the caps in `docker-compose.server.yml`. Within about
two minutes the server swapped heavily (load 12, CPU steal 55%) and the other site took 8–13 s per request
instead of 0.02 s. The containers were stopped and the site recovered. **A 1 GB micro VM shared with other sites is
too small for this system.** Use a machine with at least 2 GB of RAM that is free for this app, e.g. Oracle's
Always-Free **Ampere A1** VM (ARM, up to 4 OCPU / 24 GB). The steps below are the same there.
Always check the other sites' response times before and after starting it (`curl -w '%{time_total}'`).
Later the same day the user chose to run the full version on that VPS anyway (informed about the slowdown); it is
live there behind CyberPanel and Cloudflare (sections 5 and 6 below).

## Dedicated VM (Oracle Ampere A1, no CyberPanel): the short way

For a VM that runs only this app. Caddy replaces CyberPanel and gets the HTTPS certificate by itself
(`docker-compose.caddy.yml`, `deploy/caddy/Caddyfile`). All pinned packages, PyTorch included, have ARM64 builds
(checked Dec 17 2026 with `pip install --dry-run --platform manylinux_2_28_aarch64`).

1. Oracle console: create `VM.Standard.A1.Flex` (e.g. 2 OCPU / 12 GB), Ubuntu 22.04, public IPv4, public key
   `ssh-key-2026-02-19.key.pub` (made from the private key with `ssh-keygen -y -f <key>`). In the VCN's security list
   add ingress TCP 80 and 443 from `0.0.0.0/0`.
2. From the project folder on Windows (replace the IP):
   ```powershell
   .\deploy\make_package.ps1 -SshTarget ubuntu@VM_IP -IdentityFile "$env:USERPROFILE\Downloads\ssh-key-2026-02-19.key"
   ```
3. On the VM:
   ```
   cd ~/wifi-intrusion-sim
   sudo bash deploy/setup_vm.sh
   sudo docker compose -f docker-compose.server.yml up -d --build      # app only; check it on 127.0.0.1:8000
   ```
4. Cloudflare DNS: A record `wifi` → VM_IP, **DNS only (grey cloud)** at first, so Let's Encrypt can reach the VM.
   Then start Caddy:
   ```
   sudo docker compose -f docker-compose.server.yml -f docker-compose.caddy.yml up -d
   sudo docker compose -f docker-compose.server.yml -f docker-compose.caddy.yml logs caddy | grep -i certificate
   ```
   Starting Caddy only after the DNS change avoids failed certificate attempts (Let's Encrypt limits those).
5. Optional: turn the Cloudflare proxy on (orange cloud) with SSL/TLS mode **Full (strict)**. Caddy serves http too
   without redirecting, so "Flexible" would also work, but it sends the last leg unencrypted.

Visitor addresses for the rate limits: Caddy trusts `CF-Connecting-IP` only from Cloudflare's address ranges and
overwrites it for everyone else, so it can't be faked (update the ranges in the Caddyfile if Cloudflare changes them).
Use the same `-f ... -f docker-compose.caddy.yml` pair for `ps`, `logs`, `down` and updates.

## What you need (CyberPanel server)

- Ubuntu 22.04 or 24.04 VPS, x86_64 or ARM64 (`uname -m`; all packages have ARM64 builds),
  at least **2 GB RAM free for this app** (PyTorch + models
  use about 1 GB) and about **6 GB free disk** (Docker images ~4 GB, package ~22 MB).

Tested on the Windows PC without Docker (Dec 17 2026): public mode, limits, upload and engine file guard, and the
package. Docker itself and the CyberPanel / OpenLiteSpeed proxy could not be tested there (no Docker, no server):
the first run on the VPS is the real test of steps 5 and 6.
- CyberPanel already installed (it brings OpenLiteSpeed).
- Access to the DNS of `smile-fintech.com`.

## 1. DNS

Add an **A record**: name `wifi`, value = the VPS's public IPv4 address (AAAA too if the VPS has IPv6). If the
domain's DNS is in CyberPanel: DNS → Add/Delete Records → zone `smile-fintech.com`. Check from Windows:

```powershell
Resolve-DnsName wifi.smile-fintech.com
```

## 2. SSH key from the Windows PC (once)

This PC has no SSH key yet. Create one (press Enter for the defaults; a passphrase is optional but recommended):

```powershell
ssh-keygen -t ed25519
```

Then give the server the **public** key. This asks once for the server password; type it yourself:

```powershell
type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh root@SERVER_IP "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
```

Check that login now works without a password: `ssh root@SERVER_IP "echo ok"`. (CyberPanel can also add keys:
Users / SSH keys, depending on the version.) Never send the private key (`id_ed25519` without `.pub`) anywhere.

## 3. Install Docker on the VPS (once)

Official Docker repository (docs.docker.com/engine/install/ubuntu), on the server:

```bash
sudo apt-get update && sudo apt-get install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update && sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo docker run --rm hello-world
```

Port 8000 must be free on the server (`ss -ltnp | grep :8000` prints nothing). If it is taken, put `DASH_PORT=8010`
in a file `.env` next to `docker-compose.server.yml` and use 8010 in step 6.

## 4. Upload the project (from the Windows PC, repo root)

```powershell
.\deploy\make_package.ps1 -SshTarget root@SERVER_IP
```

It packs code, models, result tables and the TEST-split replay folders (about 22 MB; not `data\raw`), uploads
the package and unpacks it into `~/wifi-intrusion-sim` on the server. Without `-SshTarget` it only builds
`deploy\out\wifi-intrusion-sim.tar.gz`, which you can upload with CyberPanel's File Manager and unpack with
`tar -xzf`.

## 5. Start it on the VPS

```bash
cd ~/wifi-intrusion-sim
docker compose -f docker-compose.server.yml up -d --build      # first build ~5-10 min (PyTorch download)
docker compose -f docker-compose.server.yml ps
curl -s http://127.0.0.1:8000/api/state | head -c 300; echo
```

The containers restart by themselves after a crash or a reboot (`restart: unless-stopped`).

## 6. Website, SSL and proxy in CyberPanel

1. **Websites → Create Website**: domain `wifi.smile-fintech.com`, any package / PHP version, owner admin.
2. **SSL → Manage SSL** → pick `wifi.smile-fintech.com` → Issue SSL (needs step 1 to be live).
3. **Websites → List Websites → wifi.smile-fintech.com → Manage → vHost Conf**: paste the contents of
   `deploy/litespeed/vhost-proxy.conf` at the end, Save. (Port 8010 instead of 8000 if you changed `DASH_PORT`.)
   It has a proxy target and a `context /` block that sends the whole site to it.
4. Leave **Rewrite Rules** empty. Don't proxy with a `[P]` rewrite rule: on OpenLiteSpeed 1.9.0 that answered 503
   to every browser request with an `Origin` header (all scene buttons). Found and fixed on the live server, Dec 17 2026.
5. Graceful restart of the web server (other sites keep running): `sudo /usr/local/lsws/bin/lswsctrl restart`

Open https://wifi.smile-fintech.com. The live view should start moving within about 20 s (the inference service
loads the models first).

## Updating after a change

```powershell
.\deploy\make_package.ps1 -SshTarget root@SERVER_IP
```
```bash
cd ~/wifi-intrusion-sim && docker compose -f docker-compose.server.yml up -d --build
```

## Useful commands on the server

```bash
cd ~/wifi-intrusion-sim
docker compose -f docker-compose.server.yml logs -f --tail 50 dashboard   # or engine / inference / broker
docker compose -f docker-compose.server.yml restart engine
docker compose -f docker-compose.server.yml down                          # stop everything
```

## Troubleshooting

| Symptom | Check |
|---|---|
| 503 / "Bad gateway" | `docker compose ... ps` (dashboard running?), `curl 127.0.0.1:8000/api/state`, vHost Conf saved, `systemctl restart lsws` |
| Page loads, live view never moves | `docker compose ... logs inference` (models loading, out of memory?) and `logs engine` |
| Live view stops after a while | the proxy buffers the stream: `respBuffer 0` must be in the vHost `extprocessor` block |
| Page loads but buttons do nothing (503 on `POST /api/cmd`) | the site is proxied with a `.htaccess` `[P]` rewrite: use the `context /` block instead (step 6.4) |
| SSL fails | DNS not pointing to the VPS yet (step 1), or Cloudflare proxy on (issue the certificate with DNS only first) |
| "Too many requests" | the per-visitor limits above; wait a second |
