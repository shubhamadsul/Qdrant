# Step-by-Step: Moving the PDF Vector Store to a VM

Current local setup (what we're moving):

| Component | Local location | Notes |
|---|---|---|
| Qdrant | Docker container `qdrant-Unstructured` (`localhost:6333`) | data in Docker volume `qdrant_pdf_storage`, API key in `.env` |
| Ollama + model | native app (`localhost:11434`) | model `qwen3-embedding:0.6b` |
| Repo | this folder (GitHub: `shubhamadsul/Qdrant`) | scripts, `pdfs/`, `queries.txt`, compose |

Two migration paths — pick one in step 5:

- **Path A (simplest):** clone the repo on the VM, re-ingest the PDFs.
- **Path B (fastest if the corpus is large):** also copy the Qdrant volume so
  the existing vectors come over — no re-embedding needed.

---

## Step 1 — Prepare the VM

Install on the VM (any Linux distro with Docker works):

```bash
# Docker + Compose plugin
sudo apt-get update && sudo apt-get install -y docker.io docker-compose-plugin
sudo systemctl enable --now docker

# Python 3.10+ for the scripts
sudo apt-get install -y python3 python3-pip
```

Optional but recommended — **GPU support for Ollama** (only if the VM has a
GPU; on CPU-only VMs skip this, embedding is slower but works):

```bash
# NVIDIA: install the NVIDIA container toolkit, then run Ollama with GPU
sudo apt-get install -y nvidia-container-toolkit
```

## Step 2 — Install Ollama on the VM

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3-embedding:0.6b
```

Verify:

```bash
curl http://localhost:11434/api/tags        # should list qwen3-embedding:0.6b
```

The installer registers Ollama as a systemd service, so it survives reboots
automatically (same as the current Windows setup).

## Step 3 — Clone the repo and start Qdrant

```bash
git clone https://github.com/shubhamadsul/Qdrant.git && cd Qdrant
cp .env.example .env                        # then edit QDRANT_API_KEY
python3 -m pip install -r requirements.txt
docker compose up -d
curl http://localhost:6333/                 # expect {"title":"qdrant - ..."}
```

`restart: unless-stopped` and a pinned image version are already set, so
Qdrant comes back after reboots at the same version.

## Step 4 — Move the data (pick Path A or Path B)

### Path A — re-ingest (simple, recommended unless the corpus is huge)

1. The manifest is gitignored, so the VM starts fresh by design.
2. On the VM:

   ```bash
   python3 ingest_pdfs.py
   ```

   This re-embeds all PDFs on the VM. Time depends on PDF size and CPU;
   the current 66-page NEP takes a few minutes.

### Path B — carry the existing vectors over (no re-embedding)

On the **local machine**, export the Qdrant volume:

```powershell
docker run --rm -v qdrant_pdf_storage:/qdrant/storage -v ${PWD}:/backup alpine ^
  tar czf /backup/qdrant_storage_backup.tar.gz -C /qdrant storage
```

Copy `qdrant_storage_backup.tar.gz` to the VM, then on the VM (with the
compose Qdrant container **stopped**):

```bash
docker compose stop qdrant
docker run --rm -v qdrant_pdf_storage:/qdrant/storage -v ${PWD}:/backup alpine ^
  tar xzf /backup/qdrant_storage_backup.tar.gz -C /qdrant
docker compose start qdrant
```

> Note: the compose file pins the volume name to `qdrant_pdf_storage`, so the
> same commands work on both machines. Also copy `ingestion_manifest.json`
> from the local machine so the VM knows the PDFs are already ingested.

Also copy the model so you don't re-download it (optional):

```powershell
# local: copy C:\Users\<you>\.ollama\models to the VM's ~/.ollama/models
```

## Step 5 — Configure addresses (only if services are split across machines)

If Ollama and Qdrant both run **on the VM itself**, do nothing — the
defaults (`localhost`) already apply.

If a script runs somewhere else and reaches the VM over the network, set
environment variables (or edit `.env`) before running it:

```powershell
# PowerShell example
$env:QDRANT_URL = "http://vm-ip:6333"
$env:OLLAMA_URL = "http://vm-ip:11434"
python search_pdfs.py "test query"
```

> Security note: the compose file enables a Qdrant API key — keep it in
> sync between `.env` (server side) and wherever clients read
> `QDRANT_API_KEY` (client side). Ollama has no auth: if the VM is reachable
> from other machines, keep it on the private network or put a reverse proxy
> with auth in front.

## Step 6 — Verify on the VM

```bash
# 1. Qdrant healthy and populated
curl -H "api-key: $QDRANT_API_KEY" http://localhost:6333/collections/pdfs | python3 -m json.tool
#    expect: status ok, points_count = 383 (Path B) or your chunk count (Path A)

# 2. Ollama model responds
curl -s http://localhost:11434/api/embed -d '{"model":"qwen3-embedding:0.6b","input":["test"]}' | head -c 120

# 3. End-to-end search
python3 search_pdfs.py "what is this document about" 3
```

## Step 7 — Cut over and clean up

1. Point your workflow at the VM (set env vars if not on the VM itself).
2. Run a few real queries and sanity-check the answers.
3. Once satisfied, stop the local services (optional — they can idle):

   ```powershell
   docker stop qdrant-Unstructured   # local Qdrant
   # Ollama: quit the tray app if you want it off too
   ```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Connection refused` to 6335 | `docker ps` — is `qdrant-Unstructured` up? `docker compose up -d` |
| `Connection refused` to 11434 | `systemctl status ollama`; `ollama serve` to test manually |
| 401 from Qdrant | `.env` key and client `QDRANT_API_KEY` don't match |
| Ollama says model not found | `ollama pull qwen3-embedding:0.6b` |
| Ingest skips everything but collection is empty | manifest and collection out of sync — delete `ingestion_manifest.json` and re-run |
| Embedding very slow | normal on CPU for the 0.6B model; large batches help (BATCH_SIZE in `ingest_pdfs.py`) or use a GPU |