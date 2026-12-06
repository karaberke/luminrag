[← Back to LuminRAG](../README.md)

# Getting started

Python 3.12+ and Node 22+ with pnpm 10 are required. Use a virtual environment.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip --isolated install --index-url https://pypi.org/simple --require-hashes --only-binary=:all: -r requirements-bootstrap.lock
.venv/Scripts/python.exe -m pip --isolated install --index-url https://pypi.org/simple --require-hashes --only-binary=:all: -r requirements-hosted.lock
.venv/Scripts/python.exe -m pip check
pnpm --dir frontend install --frozen-lockfile
```

Start the backend and frontend in separate terminals:

```powershell
# Public-mode development: isolated temporary workspaces and browser BYOK.
$env:LUMIN_HOSTED = '1'
.venv/Scripts/python.exe -m backend
```

```powershell
pnpm --dir frontend dev --host 127.0.0.1
```

Open http://127.0.0.1:5173. Connect a provider in **AI settings**, choose fast and smart models, and upload material. The default frontend proxy sends API requests to localhost:8000; frontend/.env.example documents a separate API origin. First model startup downloads the pinned ONNX snapshots; every runtime load verifies their SHA-256 hashes. Matching cached files are reused. The hosted image verifies them during its build and runs offline.

## macOS and Linux

Use the same Node.js and pnpm requirements. Create and install the Python environment with POSIX paths:

```bash
python3 -m venv .venv
.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple --require-hashes --only-binary=:all: -r requirements-bootstrap.lock
.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple --require-hashes --only-binary=:all: -r requirements-hosted.lock
.venv/bin/python -m pip check
pnpm --dir frontend install --frozen-lockfile
LUMIN_HOSTED=1 .venv/bin/python -m backend
```

In a second terminal, run `pnpm --dir frontend dev --host 127.0.0.1`. The PowerShell launcher below is for Windows.

## Native acceleration

Docker includes the Rust library used for retrieval and concept graph queries. A source checkout uses the Python fallback until you build the library. To enable it on Windows, macOS or Linux, install Rust with the native linker for the same architecture as your Python interpreter. On Windows, the MSVC toolchain uses the Visual Studio C++ Build Tools. [Rust installation guide](https://www.rust-lang.org/tools/install)

Run these commands from the repository root in PowerShell or a POSIX shell. They use the same compiler version as the Docker build.

```sh
rustup toolchain install 1.91.1 --profile minimal
cargo +1.91.1 build --release --locked --offline --manifest-path native/Cargo.toml
```

Restart the backend to load the library from `native/target/release/`. Rebuild it after pulling changes to `native/`.

## Installation notes

Keep the virtual environment isolated: `.venv/pyvenv.cfg` must say `include-system-site-packages = false`. Use `requirements.lock` instead of `requirements-hosted.lock` for self-hosted audio/video and the test dependencies. The optional `requirements-av.lock` and `requirements-ner.lock` include their complete dependency sets. All locks include hashes and platform markers for supported Windows/Linux Python versions; the adjacent `.txt` files are their maintained inputs. Container bases use immutable digests. Retrieval models are allowlisted in `backend/utils/model_manifest.json`; adding a different model requires recording its immutable revision and verified file hashes there. ONNX Runtime telemetry is disabled before model or parser initialization.

After installing dependencies, Windows users can start both services with one command:

```powershell
.\scripts\run_local.ps1
```

Use `-SelfHosted` for persistent local mode, or `-BackendPort 8010 -FrontendPort 5174` if the default ports are busy. Ctrl+C stops the services started by the script.

For a persistent self-hosted server, omit LUMIN_HOSTED. Local loopback access is allowed; remote access requires LUMINRAG_API_TOKEN. The backend can use .env and config/llm.yaml, or credentials supplied through the UI. Local Ollama is available only in private self-hosted mode. Ollama Cloud is available in both modes using a visitor's key in AI settings; it needs no local installation or additional server configuration. The local .env is ignored by Git and Docker.

For local Ollama, install the two recommended vision models on the Ollama server with `ollama pull gemma4:e2b` and `ollama pull gemma4:e4b`. To use models you already have, open **AI settings → Customize models** and choose from the installed list.

### Self-hosted Docker with audio/video

```powershell
# Copy .env.selfhost.example to .env.selfhost if that file does not exist.
# Set a long random LUMINRAG_API_TOKEN in .env.selfhost.
docker compose --env-file .env.selfhost -f docker-compose.selfhost.yml up --build
```

The frontend is at http://localhost and the backend port binds to loopback. The self-hosted Dockerfile installs the hashed `requirements.lock` plus ffmpeg. Optional NER is in `requirements-ner.lock`. The public image excludes torch, FAISS, Whisper, OpenCV, scikit-image, matplotlib, GLiNER, spaCy and AWS libraries.

Application code, configuration and pinned retrieval weights are root-owned and read-only in both images. Compose also makes the container filesystems read-only, disables privilege escalation and drops capabilities; only data volumes, the optional model cache and temporary directories are writable. A short self-hosted bootstrap retains the four permissions needed to repair older data volumes and switch users, then Python runs as UID 1000 with no capabilities. The frontend runs as UID 101 on internal port 8080, mapped to localhost port 80.
