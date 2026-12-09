# Deploy CVAT with local SAM 2.1 or SAM 3.1

This runbook targets **Ubuntu 24.04, Linux x86-64, an NVIDIA GPU, and CVAT/SAM on the same host**. Run commands as your normal user unless they explicitly use `sudo`. Start with HTTP over an SSH tunnel; enable HTTPS before public access.

Supported versions: CVAT **v2.78.0**, Nuclio **1.16.3**, plugin **2026-12-07.2-sam3.1**. The root source is the promoted release; **no ZIP download or extraction is required**.

Planning recommendation: 8 CPU cores, 32 GB RAM, 24 GB GPU VRAM, and 80 GB free SSD plus video storage. These are not measured minimums. Actual capacity depends on frames and objects. Begin acceptance with one object and 20–30 frames.

## 1. Prepare the host

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl git unzip gnupg python3 python3-venv gh ubuntu-drivers-common
nvidia-smi
```

If `nvidia-smi` works, keep the existing compatible driver. Otherwise use your cloud provider's GPU driver procedure, or on a standard Ubuntu host:

```bash
sudo ubuntu-drivers autoinstall
sudo reboot
```

Reconnect and rerun `nvidia-smi`. Use a host driver that supports CUDA 12.1 for SAM 2.1 or CUDA 12.8 for SAM 3.1. The containers supply the CUDA runtime.

Install Docker from its Ubuntu repository on a fresh machine (for an existing installation, verify it rather than reinstalling):

```bash
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
. /etc/os-release
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${UBUNTU_CODENAME:-$VERSION_CODENAME} stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
```

**Log out and reconnect** to activate Docker group membership. This group grants administrative access through Docker. Then:

```bash
docker run --rm hello-world
docker compose version
```

Install NVIDIA Container Toolkit:

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
docker run --rm --gpus all --entrypoint nvidia-smi \
  pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime
```

Continue when the container lists the GPU successfully. Restarting Docker on an existing machine can interrupt its other workloads.

## 2. Clone the source

Authenticate on the deployment machine if the repository is private. A ChatGPT GitHub connection does not authenticate this machine:

```bash
gh auth login
gh auth setup-git
mkdir -p ~/cvat
cd ~/cvat
git clone --branch v2.78.0 --depth 1 https://github.com/cvat-ai/cvat.git cvat
git clone https://github.com/avd201/cvat-sam2.git cvat-sam2
cd ~/cvat/cvat-sam2
cat plugin/VERSION
git -C ../cvat describe --tags --exact-match
```

The current plugin version is `2026-12-07.2-sam3.1`. The CVAT tag is `v2.78.0`. Record `git rev-parse HEAD` with deployment records. To deploy a reviewed commit later, check out that commit explicitly before building.

The directory layout matters: the helper defaults to the sibling `../cvat` checkout. For another location, export `CVAT_DIR=/absolute/path/to/cvat`; supply the same path to `plugin/build_ui.sh`.

## 3. Set one shared configuration

From `~/cvat/cvat-sam2`:

```bash
cp .env.example .env
```

Edit `.env`. For local access or an SSH tunnel, keep:

```dotenv
CVAT_HOST=localhost
```

For direct remote access, use the exact DNS name or IP used in the browser, **without scheme, port, or path**. For example `CVAT_HOST=cvat.example.org`.

`scripts/compose.sh` passes this file to both projects and consistently includes the serverless and custom UI overlays. You do not need a second `.env` in the CVAT checkout. Exported shell variables take precedence over `.env` in Compose; unset an old exported `CVAT_HOST` before changing the file. The helper pins backend/worker images to v2.78.0.

Check rendered SAM configuration without starting anything:

```bash
./scripts/compose.sh sam2 config --quiet
```

For a remote host with `localhost`, run this **on your laptop** and keep it open:

```bash
ssh -N -L 8080:127.0.0.1:8080 user@server
```

Browse to `http://localhost:8080`. Limit server port 8080 to trusted access; the default CVAT Compose file publishes it on all host interfaces. Keep SAM port 8000 loopback-only. Public deployments should use the HTTPS steps below.

## 4. Build the custom UI, then start CVAT

The UI build needs the CVAT checkout, but does not need a running server:

```bash
cd ~/cvat/cvat-sam2
./plugin/build_ui.sh ~/cvat/cvat
./scripts/compose.sh cvat config --quiet
./scripts/compose.sh cvat up -d
./scripts/compose.sh cvat ps
docker logs --tail 100 cvat_server
```

The initial UI build can take 10+ minutes and several GB RAM. It compiles the plugin into:

```text
cvat/ui:sam2-v2.78.0-2026-12-07.2-sam3.1
```

The custom UI overlay has `pull_policy: never`; missing-image errors mean the local build has not completed. Stock `cvat/ui:v2.78.0` is not used by the helper. Use the helper for subsequent CVAT operations so the custom image and serverless settings stay applied.

Allow CVAT to finish database initialization. Inspect the logs if startup fails. Then create an administrator:

```bash
docker exec -it cvat_server bash -ic 'python3 ~/manage.py createsuperuser'
docker network inspect cvat_cvat
```

Open `http://localhost:8080` (or `http://YOUR_HOST:8080`) and log in. The `cvat_cvat` network must exist before starting SAM. Do not change the CVAT Compose project name; the proxy and service depend on that network name.

### CVAT disk usage health check

CVAT reports a failed disk health check when the container's root filesystem reaches the configured usage threshold. The default is 90%. To carry over a custom threshold from the CVAT checkout's Compose override, set `CVAT_HEALTH_DISK_USAGE_MAX` in this project's shared `.env`. Use an integer percentage.

The helper loads an explicit set of Compose files. A plain `docker compose up` from the CVAT checkout can apply its local override while dropping the helper's Nuclio settings. Apply the shared `.env` threshold and Nuclio settings together from the `cvat-sam2` checkout.

```bash
./scripts/compose.sh cvat up -d --no-deps --force-recreate cvat_server cvat_worker_annotation
docker exec cvat_server printenv CVAT_HEALTH_DISK_USAGE_MAX CVAT_NUCLIO_INVOKE_METHOD
docker exec cvat_worker_annotation printenv CVAT_NUCLIO_INVOKE_METHOD
```

The server should print the chosen threshold and `dashboard`. The annotation worker should print `dashboard`. Add `--https` before `cvat` for HTTPS deployments.

### Approved accounts only

The helper always includes `docker-compose.cvat-accounts.yml`. It mounts `deployment/cvat_accounts` read-only at `/opt/cvat/cvat_accounts` and selects settings that extend CVAT's production settings. CVAT v2.78.0 adds `/opt/cvat` to the Python import path used by `django-admin`. The account package must be readable by the container's Django user (UID 1000). Public REST registration is denied explicitly; allauth signup is also closed. Existing login, password changes/reset, and administrator account creation remain available. The registration page may still appear in the UI, but it cannot create an account. This policy applies to the supported BASIC-auth deployment, not a custom SSO/LDAP configuration.

Create the initial administrator with `createsuperuser` above. Then use `https://YOUR_HOST/admin/` (or HTTP through the SSH tunnel during setup):

1. Sign in as the administrator and open **Users → Add user**.
2. Create an individual account for each approved annotator with a unique username, email and strong temporary password. Share credentials through a private channel and have the user change the password after signing in.
3. Keep annotators active, but **do not grant staff or superuser status or the admin group**. CVAT assigns its default `user` role to newly created ordinary accounts.
4. Assign only the intended projects/jobs, or invite the already-created account to the intended CVAT organization using the matching email and minimum necessary role.

An organization invitation grants membership; it does not authorize self-registration. Create the account first. This deployment does not implement invitation-token signup or automated invitation emails for new accounts. All approved accounts with access to a job can use SAM; there is no separate GPU entitlement policy.

For an existing installation, review existing users in Django Admin and deactivate unapproved accounts before opening external access. Disabling signup does not revoke existing accounts. Apply the policy with:

```bash
./scripts/compose.sh cvat up -d --no-deps --force-recreate cvat_server
```

Use `./scripts/compose.sh --https cvat ...` on HTTPS installations. No image rebuild is needed. Keep the mounted package present; a missing package must prevent startup, not silently restore open signup. If you already customize `DJANGO_SETTINGS_MODULE`, integrate and verify this policy with your custom settings before deployment.

If `cvat_server` restarts with `ModuleNotFoundError: No module named 'cvat_accounts'`, update the deployment checkout to a revision that mounts the package at `/opt/cvat/cvat_accounts`. Run this import check, then recreate only the CVAT server. The database and annotations stay on their existing volumes.

```bash
./scripts/compose.sh cvat run --rm --no-deps --entrypoint python cvat_server \
  -P -c 'import cvat_accounts; print(cvat_accounts.__file__)'
./scripts/compose.sh cvat up -d --no-deps --force-recreate cvat_server
./scripts/compose.sh cvat logs --tail 50 cvat_server
```

The import check should print `/opt/cvat/cvat_accounts/__init__.py`. Use the `--https` flag before `cvat` when your deployment uses HTTPS.

Before onboarding, verify on the target installation:

- A direct unauthenticated POST to `/api/auth/register`, with valid registration fields, returns 401/403 and creates no user. Repeat with an authenticated account; it must also fail. A registration request with an invitation query parameter must not bypass the policy.
- A normal administrator-created annotator can log in, access only their assigned data, and use interactive segmentation and propagation. An inactive account cannot log in.
- An organization invitation can be accepted by its intended existing account. Password change/reset still works (email reset requires working SMTP).

The isolated policy tests exercise the pinned Django/dj-rest-auth stack and the upstream CVAT account adapter, without a running CVAT database or GPU:

```bash
python3 -m venv .venv-accounts
.venv-accounts/bin/pip install -r tests/requirements-accounts.txt
CVAT_CHECKOUT=/path/to/cvat .venv-accounts/bin/python tests/accounts/check_policy.py
```

The ordinary pytest suite also runs this integration check when these dependencies and `CVAT_CHECKOUT` are available; otherwise it reports a skip. Live CVAT acceptance remains required.

## 5. Install Nuclio CLI and start SAM

Match the CLI to CVAT's Nuclio dashboard version:

```bash
mkdir -p ~/cvat/downloads
curl -fL https://github.com/nuclio/nuclio/releases/download/1.16.3/nuctl-1.16.3-linux-amd64 \
  -o ~/cvat/downloads/nuctl
sudo install -m 0755 ~/cvat/downloads/nuctl /usr/local/bin/nuctl
nuctl version

cd ~/cvat/cvat-sam2
./sam-service/scripts/download_checkpoints.sh ./checkpoints
ls -lh checkpoints/sam2.1_hiera_large.pt
./scripts/compose.sh sam2 up -d --build
./scripts/compose.sh sam2 ps
docker logs --tail 150 sam2-service
```

Wait for model loading, then check:

```bash
curl -fsS http://127.0.0.1:8000/healthz | python3 -m json.tool
```

Expect `status: ok`, `backend: sam2`, `model_loads: 2`, `outputs: ["mask", "polygon"]`, `roi_max_lines: 8`, and queue/GPU statistics. At idle, `propagation_busy` is false and `queue_waiting` is zero. Keep exactly one Uvicorn worker; each extra worker reloads the model weights and creates a separate queue.

Deploy the lightweight interactive proxy for point and box prompts.

```bash
./deploy_nuclio.sh
nuctl get function --platform local
```

Expect `sam2-service-interactor` to become `ready`. The proxy reaches `http://sam2-service:8000` on `cvat_cvat`; it does not load another GPU model. Its HTTP trigger has `disablePortPublishing: true`: there must be no published host port for this function. CVAT's server and annotation worker invoke it through the internal Nuclio dashboard using `CVAT_NUCLIO_INVOKE_METHOD=dashboard`, set by `docker-compose.cvat-serverless.yml` through the helper. Keep this overlay applied to both HTTP and HTTPS deployments.

The Nuclio dashboard **must remain private**: it can invoke functions and has Docker-socket access. The overlay clears its published ports and disables its Traefik routing. Keep SAM's raw port loopback-only and allow only required ingress at the cloud firewall. Raw inference endpoints still trust the host/Docker network; do not attach untrusted workloads to it. Do not add a function trigger `port`: Nuclio 1.16.3 gives an explicit port precedence over `disablePortPublishing`.

### Select SAM 3.1

The `SEG_BACKEND` setting in `.env` selects the model at build and deployment time. The default `sam2` uses SAM 2.1 Hiera-Large. Set `SEG_BACKEND=sam3.1` for SAM 3.1 Object Multiplex. The SAM 3.1 image uses PyTorch 2.10 and CUDA 12.8 and requires an NVIDIA driver compatible with CUDA 12.8 and a GPU with native BF16 support.

Request access to Meta's SAM 3.1 checkpoint on Hugging Face. Once approved, use a read token from the same account. [SAM 3.1 checkpoint](https://huggingface.co/facebook/sam3.1)

Install the Hugging Face CLI in a Python virtual environment from the project root. Run these commands as your regular user.

```sh
python3 -m venv .venv-hf
.venv-hf/bin/python -m pip install -U huggingface_hub
.venv-hf/bin/hf auth login
.venv-hf/bin/hf download facebook/sam3.1 sam3.1_multiplex.pt --local-dir ./checkpoints
```

If the host lacks Python's `venv` support, download the checkpoint on a machine where you can run `hf` and copy `sam3.1_multiplex.pt` into `./checkpoints` on the deployment host.

With the checkpoint in place, build and start SAM.

```sh
./scripts/compose.sh sam2 up -d --build
curl -fsS http://127.0.0.1:8000/healthz | python3 -m json.tool
```

The health response should contain `backend: sam3.1`, `text_prompts: true`, and `model_loads: 1`. The weights are mounted read-only from `./checkpoints`.

On an existing installation, rebuild and recreate the CVAT UI once to add the text dialog.

```sh
./plugin/build_ui.sh ../cvat
./scripts/compose.sh cvat up -d --no-deps cvat_ui
```

In a CVAT job, open the top-left **Menu → Segment with text…**. Enter a short description and choose **Mask** or **Polygon** output. Select a compatible label, find the matches, and add them to the current frame. The **AI Tools → Interactors** panel provides the click and box workflow through the local service. The Nuclio interactor's display name is independent of the backend reported by `/healthz`.

Use `--https` before the project name in both Compose commands on HTTPS deployments. Switching back to SAM 2.1 uses `SEG_BACKEND=sam2` and a rebuild of the SAM service with the SAM 2.1 checkpoint present.

### Upgrade an existing installation to private Nuclio invocation

Updating files alone does not remove the old function's published port. During a maintenance window, update CVAT's invocation method and redeploy the function:

```bash
./scripts/compose.sh cvat up -d --no-deps --force-recreate cvat_server cvat_worker_annotation nuclio
./deploy_nuclio.sh
```

For HTTPS deployments, use `./scripts/compose.sh --https cvat ...` for the first command. No SAM model or UI rebuild is needed for this security change. Restrict ingress before migrating so the old function port is not exposed during the change.

Inspect `docker ps --format 'table {{.Names}}\t{{.Ports}}'` and identify the `sam2-service-interactor` function container. For that actual container name, run `docker port CONTAINER_NAME`: it must print nothing. `docker port nuclio` must also print nothing. An internal `8080/tcp` in `docker ps` is not a published port; a host mapping such as `0.0.0.0:32768->8080/tcp` is. Stop rollout if either container still has a host mapping.

Verify AI Tools interactive segmentation from an authenticated CVAT job, then propagation. From another machine, verify that the previous function port and dashboard port cannot be reached. Check this again after redeployment. CVAT login protects the public invocation path; internal networking provides the boundary around the unauthenticated proxy and raw SAM endpoints.

## 6. Verify the plugin and routing

Hard-refresh the browser with Ctrl+Shift+R. Open developer tools and find:

```text
[SAM 2 plugin] version 2026-12-07.2-sam3.1 loaded
```

In an annotation job, the top-left Menu should offer SAM 2 propagation, deletion from here, and box conversion. The interactor should appear as **AI Tools → Interactors → Segment Anything 2 (local service)**.

Traefik routes the plugin's `/sam2/v1/video/propagate-job` and `/sam2/v1/interact-job` endpoints on the CVAT origin. SAM checks the caller's session and job access against CVAT before fetching frames or running inference.

As a routing-only check, open `http://YOUR_HOST:8080/sam2/v1/video/propagate-job` in a browser. A GET should receive **405 Method Not Allowed**, since the endpoint accepts POST. HTML from CVAT or a 404 usually means a hostname/overlay mismatch. This does not prove successful authenticated propagation.

## 7. Run live acceptance on a disposable job

These checks are required on the target machine; automated CPU tests do not establish GPU/browser readiness.

1. Upload a short video and add an object label.
2. Create a mask with the point interactor, accept it, and save with Ctrl+S. For SAM 3.1, also run **Menu → Segment with text…** on a frame with several instances of the same object. Enter a short description, choose a compatible label, and verify you can find and add both masks and polygons.
3. Select the object and run **Menu → SAM 2: propagate object…** (Alt+Shift+P). Choose 20–30 frames and one object initially.
4. Try grouped-mask output, then polygon-track output on a fresh object. Results should appear without reloading. Save, reload, and confirm persistence.
5. Correct an object on a later frame and re-propagate. Earlier geometry should stay unchanged. With a redrawn mask, use **Result belongs to** to replace the intended existing object.
6. Test multi-selection and **convert to box tracks**. Confirm originals are kept by default, then separately test replacement on a fresh copy.
7. For the retained-interpolation fix, create sparse polygon keyframes with different shapes/vertex counts. From an intermediate interpolated frame, independently test re-propagation and both deletion modes. Compare every retained frame, metadata, and track ID. Include an outside gap and an unrelated object. Save, reload, and export/reimport to check persistence.
8. Check `/healthz` again: propagation counters grow, `model_loads` stays at its startup value, and the queue becomes idle.

Grouped masks are separate shapes sharing a group ID; polygon output is one track but loses holes and detached components. The interpolation fix can add explicit keyframes to preserve geometry. Whole-operation Undo and general transaction rollback are not available. Save/export a baseline before large changes. The release notes list remaining audit findings; this runbook does not claim they are resolved.

## HTTPS with a public domain

The supplied HTTPS overlays have configuration checks but still require live validation. Use a public DNS name pointing to this host, allow inbound TCP 80/443 in the relevant network firewall, and add to the same `.env`:

```dotenv
CVAT_HOST=cvat.example.org
ACME_EMAIL=you@example.org
```

Save browser annotations before changing endpoints. From the project root:

```bash
./scripts/compose.sh --https cvat config --quiet
./scripts/compose.sh --https sam2 config --quiet
./scripts/compose.sh --https cvat up -d
./scripts/compose.sh --https sam2 up -d --force-recreate
```

Visit `https://cvat.example.org`, log in again, and repeat interactive segmentation and propagation acceptance. CVAT's overlay enables the `lets-encrypt` certificate resolver; SAM's overlay moves its route to `websecure`. **Use `--https` for every subsequent helper command on both projects** to keep both overlays applied. Restrict the old 8080/8090 ports at the network boundary if still published. If another reverse proxy terminates TLS, preserve the `/sam2` path, cookies and streaming responses; that topology is outside this runbook's verified configuration.

## Limits, queue and reproducibility

Edit `.env`, then recreate SAM. The HTTP command is:

```bash
./scripts/compose.sh sam2 up -d --force-recreate
```

For HTTPS use `./scripts/compose.sh --https sam2 ...` instead.

| Variable | Default | Meaning |
|---|---:|---|
| `MAX_PROPAGATION_FRAMES` | 600 | Total frames including prompt; end frame is inclusive |
| `MAX_OBJECTS` | 8 | Objects tracked in one run |
| `MAX_QUEUE` | 8 | Waiting runs behind one active propagation |
| `EMBEDDING_CACHE_SIZE` | 4 | Cached image embeddings for SAM 2.1 |
| `GPU_MEMORY_LIMIT_GB` | unset | Optional PyTorch allocator cap in GiB |

GPU memory grows with objects and frames. 600 model input frames use roughly 7 GB CPU RAM before other overhead; queued runs also retain JPEGs on container disk. Split long ranges into segments starting at the previous segment's final frame. Temporal memory is lost at segment boundaries. Reduce ranges/objects on OOM. The optional memory cap excludes the CUDA context and is intended for rehearsing a smaller card, not guaranteeing capacity.

For idle GPU memory, check `/healthz` once `propagation_busy` is false. `gpu.allocated_mib` measures live PyTorch allocations, `gpu.reserved_mib` measures the total held by the PyTorch allocator, and `gpu.peak_allocated_mib` records the high-water mark since the last propagation began. Compare the idle allocations before and after repeating the same run. SAM 3.1 logs the allocated and reserved values after it clears the run state and releases unused CUDA cache blocks.

The SAM commit, model, and major image tags are pinned; the archive does not contain a complete service dependency lock or image digests. After a tested deployment:

```bash
./scripts/freeze_service_deps.sh
```

Preserve the generated constraints file with deployment records or commit it for subsequent builds. SAM 2.1 uses `sam-service/constraints.txt` and SAM 3.1 uses `sam-service/constraints-sam3.1.txt`. Keep tested image backups; a future build without constraints may resolve different transitive packages. Do not add weights, `.env`, or credentials to Git.

## Existing installations, updates and rollback

For a machine deployed from the old ZIP/top-level source, first save annotations and back up jobs, the CVAT database, and uploaded data. Stop using the old checkout's Compose commands once switching. Keep the same container/project/network names and paths to checkpoints. Place this checkout at `~/cvat/cvat-sam2` beside the existing CVAT checkout (preserve the old folder as a rollback copy). Copy the old `.env` and `checkpoints/` into it. Review the new `.env.example`; keep only one authoritative configuration file.

The old UI script overwrote `cvat/ui:v2.78.0`. Preserve it before building:

```bash
docker image tag cvat/ui:v2.78.0 cvat/ui:sam2-before-source-promotion
```

Record the current service image ID and source commit as well. Confirm `../cvat` is at v2.78.0, then run the build/start commands in steps 4–5. If starting CVAT through the helper first, it may briefly run the new UI against the old service; keep annotators out until SAM has been rebuilt and acceptance passes. Promotion from the old root requires **both UI and SAM rebuilds**; the proxy only needs redeployment if missing or changed.

For later updates, use a clean checkout and review the new commit before applying it:

```bash
git status --short
git pull --ff-only
./plugin/build_ui.sh ../cvat
./scripts/compose.sh sam2 up -d --build --force-recreate
./scripts/compose.sh cvat up -d --no-deps --force-recreate cvat_ui
```

Insert `--https` in both helper commands for HTTPS installations. Redeploy `./deploy_nuclio.sh` if the proxy changed. For a UI-only change, omit the service rebuild. Hard-refresh, verify the console version, and rerun acceptance. A future plugin version also needs a corresponding custom image tag in `docker-compose.cvat-ui.yml`.

Rollback uses a known-good source checkout and its recorded configuration/images: rebuild the UI from that checkout and recreate the affected containers with matching overlays. To restore the tagged legacy UI without rebuilding, use a final temporary CVAT Compose override setting `cvat_ui.image` to `cvat/ui:sam2-before-source-promotion` and `pull_policy: never`; keep serverless/HTTPS overlays applied. UI rollback does not undo annotations already saved; restore job/data backups for those. Do not use `down -v` for routine maintenance: it deletes persistent volumes.

## Optional CLI

The UI plugin does not need a host Python environment. For CLI scripting:

```bash
cd ~/cvat/cvat-sam2
python3 -m venv .venv
. .venv/bin/activate
pip install -r cli/requirements.txt
export CVAT_HOST_URL=http://localhost:8080
export CVAT_USERNAME=your_username
read -rsp 'CVAT password: ' CVAT_PASSWORD
export CVAT_PASSWORD
printf '\n'
python cli/cvat_sam2.py list --job 123
```

Use the actual CVAT URL (including HTTPS) and real job ID. Run the CLI on the deployment host so it can reach `127.0.0.1:8000`. See [CLI workflows](WORKFLOWS.md). Save browser changes before CLI writes and reload afterward to avoid overwriting them with stale browser state.

## Troubleshooting

| Symptom | Action |
|---|---|
| Docker cannot access GPU | Fix the driver/toolkit until the container `nvidia-smi` test works. |
| `cvat_cvat` not found | Start CVAT through the helper first; keep project name `cvat`. |
| `cvat_server` cannot import `cvat_accounts` | Verify the bind mount and recreate the server. See [Approved accounts only](#approved-accounts-only). |
| Custom UI image missing | Complete `plugin/build_ui.sh`; the UI is intentionally never pulled. |
| Build says wrong/no CVAT tag | Check v2.78.0 and run as the checkout owner; avoid `sudo` Git ownership issues. |
| SAM restarts/unhealthy | Inspect logs; check weights, GPU access, VRAM and free RAM/disk. |
| `DiskUsage` exceeds the threshold | Free disk space or use the shared `.env` to apply a custom threshold. See [CVAT disk usage health check](#cvat-disk-usage-health-check). |
| `host.docker.internal:None` | Recreate CVAT through the helper and verify Nuclio uses dashboard mode. See [CVAT disk usage health check](#cvat-disk-usage-health-check). |
| Interactor absent | Check Nuclio function state and logs; redeploy proxy after SAM is healthy. |
| Wrong UI version | Check `plugin/VERSION`, rebuild, recreate UI through the helper, hard-refresh. |
| `/sam2` returns HTML/404 | Check shared hostname and HTTPS overlays; use the exact configured browser host. |
| Frame fetch HTTP 400 | `CVAT_HOST_HEADER` must be a valid hostname, not underscore-containing `cvat_server`. |
| 401/403 | Log in again and confirm permission to read the job. |
| 429 | Queue is full; wait and retry. |
| OOM | Reduce frames/objects, inspect `/healthz` GPU stats; a GPU allocator cap can also cause OOM. |
| Queue never advances | Inspect service logs/GPU; restart SAM only after accounting for interrupted runs. |
| Changes disappear on reload | Save plugin output with Ctrl+S. |

```bash
docker logs --tail 150 sam2-service
docker logs --tail 100 cvat_server
docker logs --tail 100 nuclio
nuctl get function --platform local
curl -fsS http://127.0.0.1:8000/healthz | python3 -m json.tool
```

For useful bug reports include the source commit, plugin console version, image IDs, health response, and relevant error logs. Redact passwords, cookies, access tokens, and private annotation data.
