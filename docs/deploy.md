# Deploying the public demo (free)

Always-on public link on a small Linux VM (**Azure for Students** credit, or an **Oracle Cloud Always
Free** VM), with free LLM APIs for the answers and per-stage P50/P95/P99 latency from real traffic.
The same Docker setup runs on either; only the VM creation steps differ.

```
browser ──https──> Caddy (Let's Encrypt cert) ──> FastAPI app (Docker)
                                                    ├─ BM25 + bge-small dense, hybrid RRF   (CPU, in memory)
                                                    ├─ MiniLM-L6 cross-encoder rerank        (CPU, ONNX)
                                                    ├─ answer: Groq → Gemini → OpenRouter    (free tiers, first one with quota)
                                                    └─ logs/queries.jsonl → /metrics/latency → Performance panel
```

## Why this setup (checked December 2026)

| Option | Free? | Always on | Notes |
|---|---|---|---|
| **Oracle Cloud Always Free, Ampere A1** | yes (card for verification) | yes | 2 ARM cores, 12 GB RAM since June 2026 (was 4/24). Enough: the index needs ~5-6 GB. |
| **Azure for Students** ($100 credit / 12 months, no card) | yes, ~4.5 months | yes | Standard_B2als_v2 (2 vCPU, 4 GB) ≈ $22/month with a static IP (the 64 GB P6 disk is free for 12 months). Subscription just stops when credit runs out (no bill). |
| Hugging Face Spaces | no | mostly | Docker/Gradio Spaces need PRO ($9/mo) since mid-2026; only static Spaces are free. |
| Laptop + Cloudflare Tunnel | yes | no | Full GPU quality, but the link dies when the laptop sleeps. |
| Render / Railway / Koyeb free | yes | sleeps | 512 MB RAM: too small for 138K+ chunks. |

Free LLM API limits are small and change often (Dec 2026: Groq ~100 requests/day per model and 8K
tokens/min; OpenRouter `:free` 50/day; Gemini varies by model). The app copes by:
- trying providers in order and resting one for a minute (or its `Retry-After`) after a 429,
- caching answers to repeated questions for 24 h (the example questions are asked a lot),
- limiting each visitor to 6 answers a minute,
- returning search results with a "models are busy" note when every provider is out of quota.

## What changes from the local GPU setup

| | Local (run 27) | Hosted (configs/deploy/cloud_cpu.yaml) |
|---|---|---|
| Retrieval | structure/256, bge-small + BM25 hybrid | same, same document vectors (built on the GPU) |
| Reranker | bge-reranker-base, 50 candidates, GPU (~0.8 s) | none (see below) |
| Generator | qwen3.5:9b via Ollama | gpt-oss-120b / qwen3.8-27b on Groq, Gemini Flash, OpenRouter |

CPU reranker sweep (214 questions, retrieval only, `configs/deploy/sweep/`):

| Setting | recall@10 | MRR | rerank P50 (laptop, 1 thread) |
|---|---|---|---|
| GPU best (run 17, bge-reranker-base) | 0.823 | 0.710 | ~0.8 s on GPU |
| MiniLM c30, full passages | 0.781 | 0.673 | 902 ms (~4 s on the B2als_v2) |
| MiniLM c30, 96 words | 0.793 | 0.657 | 299 ms |
| **No reranker (deployed)** | **0.779** | **0.676** | 0 (retrieval 61 ms) |

The small CPU reranker adds almost nothing over hybrid search, so the hosted config turns it off.
Live load test (100 eval questions, search only, Azure B2als_v2): server P50/P95/P99 73/98/126 ms,
client incl. network 191/316/498 ms.

## Option A: Azure for Students

**Check the credit first.** The Education page can show US$0 for a day or two after activation. The
authoritative balance is <https://www.microsoftazuresponsorships.com/balance> (or Cost Management +
Billing → Credits). If it still shows $0 after 48 hours, open a free billing support request.

**Cost** (pay-as-you-go list prices, Dec 2026, cheapest regions incl. Central India). The free services
for 12 months cover two 64 GB P6 Premium SSDs and 15 GB/month outbound traffic, so the OS disk costs
nothing; the free 750 h/month VMs (B2ats_v2 / B2pts_v2) have only 1 GB RAM, too small for the index.

| VM | vCPU / RAM | VM $/month | + static IP (~$3.65) | Months on $100 |
|---|---|---|---|---|
| **Standard_B2als_v2** (recommended) | 2 / 4 GB, x64 | ~$18 | ~$22 | ~4.5 |
| Standard_B2pls_v2 | 2 / 4 GB, ARM | ~$16 | ~$20 | ~5 |
| Standard_B2as_v2 | 2 / 8 GB, x64 | ~$36 | ~$40 | ~2.5 |

Check actual spend after a few days in Cost Management → Cost analysis.

The app peaked at 3.9 GB RAM in the CPU eval; the server image drops the full documents after
indexing (`ENTSEARCH_LOW_MEMORY=1`) and the setup script adds 4 GB swap, so 4 GB should hold. If
`docker stats` shows memory near the limit or the app restarts, resize to B2as_v2 (VM → Size; keeps the disk).
B-series VMs run at a 30-40% CPU baseline and burst from saved credits: fine for demo traffic, but a
long load test will drain the credits and slow it down.

**Create the VM** (portal → Virtual machines → Create):
- Subscription: Azure for Students. Region: the closest one the student policy allows (student
  subscriptions are limited to a few regions; a "RequestDisallowedByAzure" error means pick another).
- Image: Ubuntu Server 24.04 LTS (x64 for B2als_v2). Size: Standard_B2als_v2.
- Authentication: SSH public key, username `azureuser`.
- Inbound ports: SSH (22), HTTP (80), HTTPS (443).
- Disks: OS disk type **Premium SSD**, size **64 GiB (P6)**. That exact size is the free one; the default 30 GiB is a P4, which is billed. (Disks → OS disk size → 64 GiB.)
- Networking: public IP → set to Static. After creation, open the public IP resource → Configuration →
  DNS name label, e.g. `omkar-search` gives `omkar-search.<region>.cloudapp.azure.com`, a free stable
  hostname for `SITE_DOMAIN` (no DuckDNS needed).
- Management: leave auto-shutdown **off** (the link must stay up).

Then follow steps 3-5 below with `azureuser@<hostname>` instead of `ubuntu@<public-ip>`.

When the credit runs out the subscription is disabled rather than billed; you can renew Azure for
Students each year while eligible, or move the same setup to any other VM.

## Option B: Oracle Cloud Always Free

### 1. Accounts (once)
- Oracle Cloud: <https://signup.cloud.oracle.com>. A credit card is needed for identity verification;
  Always Free resources are never charged unless you upgrade the account. Pick a home region close to your users.
- DuckDNS: <https://www.duckdns.org>, create e.g. `your-name.duckdns.org`.
- API keys: Groq <https://console.groq.com/keys>, Google AI Studio <https://aistudio.google.com/apikey>,
  optionally OpenRouter <https://openrouter.ai/keys>.

### 2. Create the VM (Oracle)
Compute → Instances → Create instance:
- Image: Canonical Ubuntu 24.04 (aarch64). Shape: VM.Standard.A1.Flex, **2 OCPU, 12 GB**.
- Add your SSH public key. Boot volume: default (up to 200 GB is free).
- "Out of host capacity": try another availability domain, or retry later.

Then open the ports: Networking → Virtual cloud networks → your VCN → Security Lists → Default →
Add ingress rules: source `0.0.0.0/0`, TCP, destination ports `80` and `443`.

Point DuckDNS at the instance's public IP.

## Deploy (both options)

You need the free LLM API keys from Groq, Google AI Studio and optionally OpenRouter (links in Option B, step 1).

### 3. Package the index on the GPU laptop
```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python scripts\package_deploy.py          # -> deploy_bundle.tar.gz (corpus + vectors)
scp deploy_bundle.tar.gz ubuntu@<public-ip>:~/
```

### 4. Set up the server
```bash
ssh ubuntu@<public-ip>
git clone https://github.com/chashmishcoder/enterprise-search && cd enterprise-search
bash deploy/server_setup.sh          # Docker, firewall, swap, deploy/.env
exit                                 # log in again so docker works without sudo
ssh ubuntu@<public-ip> && cd enterprise-search
tar xzf ~/deploy_bundle.tar.gz && sha256sum -c deploy_manifest.txt
nano deploy/.env                     # SITE_DOMAIN + API keys
docker compose -f deploy/docker-compose.yml up -d --build
docker compose -f deploy/docker-compose.yml logs -f app   # wait for "Application startup complete"
```
Open `https://<SITE_DOMAIN>`. The sidebar's index status shows the doc count and which LLMs have keys.

If the repo is private, clone with a GitHub fine-grained token (read-only, this repo) or copy it with `scp`.

### 5. Updating
```bash
git pull && docker compose -f deploy/docker-compose.yml up -d --build
```
`logs/queries.jsonl` is on the host, so the latency history survives rebuilds.

## Latency tracking

Every `/search` writes one line to `logs/queries.jsonl`:
`ts, status, answer_status (ok | cached | llm_busy | rate_limited), provider, model, fallbacks,
timings_ms {queue, search, rerank, retrieval, generation, total, server}, n_citations, refused, synthetic`.
The question text is not stored unless `ENTSEARCH_LOG_QUERIES=1`.

- `server` = end-to-end time inside the app; `queue` = time waiting for the retrieval lock (one search at
  a time on 2 cores, so under load this is where P99 grows).
- `GET /metrics/latency?window=1h|24h|7d|30d|all&synthetic=false&cached=true` gives P50/P95/P99 per
  stage, error rate, answer-status counts, per-provider answer time, and a time series.
- The **Performance** button in the app shows the same, with a window picker and chart.
- Load tests (`scripts/loadtest.py`) send `X-Load-Test: 1` and are left out of the real-traffic numbers:
  ```bash
  python scripts/loadtest.py --url https://<SITE_DOMAIN> --n 200 --concurrency 2   # retrieval only, no LLM quota used
  ```
- Raw log analysis: `scp ubuntu@<ip>:~/enterprise-search/logs/queries.jsonl .`

## Keeping it free and alive
- Oracle may reclaim an Always Free instance that is idle for 7 days (low CPU, network *and* memory).
  The loaded index keeps memory use around 50%, which should count as active. Upgrading the account to
  Pay As You Go removes the reclaim rule while Always Free resources stay free; set a budget alert of $1 if you do.
- If a free model is renamed or retired, set `GROQ_MODEL` / `GEMINI_MODEL` / `OPENROUTER_MODEL` in
  `deploy/.env` and `docker compose ... up -d` (no rebuild needed).
