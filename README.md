# FaceSwap Studio (Web UI + Telegram Bot)

A clean, mobile-responsive **Gradio Web UI** and companion **Telegram Bot** for ONNX-based face swapping (`hyperswap_1a_256` / `inswapper_128_fp16`) with optional face enhancement (`gpen_bfr_512` / `gpen_bfr_256`) and occlusion masking (`xseg_1`).

## Features

- **Mobile-Responsive Web UI (`app.py`)**
  - Step-by-step **Batch Queue**:
    1. Tap a **Saved Source** face
    2. Upload images or videos **one by one** (or multiple at once) — each upload appends to your staged list
    3. Tap **Start**
    4. Watch the live numbered log update every 2 seconds:
       ```text
       1. Image done 100% (5.2s) — photo1.jpg ✅
       2. Image processing 55% (2.1s) — photo2.jpg
       3. Video processing 42% (18.4s) — clip.mp4
       ```
    5. View and download results right from the **Results** gallery
  - Quick **Image** and **Video** tabs
  - **Saved Faces** manager (caches embeddings so you never re-process source faces)
  - Basic auth (`FF_UI_USER` / `FF_UI_PASS`)
- **Telegram Bot (`bot.py`, built with `aiogram` 3 + `aiogram_dialog`)**
  - Multi-window dialog UI (`MainSG`: Home, Source Faces, Save Face wizard, Upload Media, Live Log, Settings)
  - Uses `ScrollingGroup` / `Select`, `Radio` buttons, `MessageInput`, and reactive getters
  - Reuses the running `app.py` backend via `gradio_client` (no duplicate ONNX models in RAM)
  - Send target images or videos one by one to stage them
  - Live-edited numbered progress message (`%` and elapsed seconds)
  - Automatically sends finished swapped images/videos back to chat
  - Optional user allowlist via `BOT_ALLOWED_USERS`

## Project Structure

```text
.
├── app.py              # Gradio Web UI & background batch queue worker
├── bot.py              # Telegram Bot client (connects to app.py)
├── db.py               # Secured local SQLite persistence (data/faceswap.db, gitignored)
├── requirements.txt    # Python dependencies
├── .env.example        # Sample environment configuration
├── .gitignore          # Excludes secrets, DBs, models, logs, and user media
└── LICENSE             # GNU AGPL-3.0 License
```

## Quick Start

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and set your credentials / Telegram bot token
```

Make sure the required ONNX models (`yoloface_8n.onnx`, `arcface_w600k_r50.onnx`, `inswapper_128_fp16.onnx`, `hyperswap_1a_256.onnx`, `gpen_bfr_256.onnx`, `gpen_bfr_512.onnx`, `xseg_1.onnx`, `2dfan4.onnx`) are available in `MODEL_DIR` inside `app.py`.

### 3. Run the Web UI

```bash
set -a && source .env && set +a
python -u app.py
```

### 4. Run the Telegram Bot (optional)

In a second terminal:

```bash
set -a && source .env && set +a
python -u bot.py
```

### 5. Expose Privately via Cloudflare Tunnel (optional)

```bash
cloudflared tunnel --no-autoupdate --url http://127.0.0.1:7860
```

## Telegram Bot Commands

| Command | Description |
| --- | --- |
| `/start` / `/menu` | Open inline control menu |
| `/faces` | Choose a saved source face |
| `/save <name>` | Reply to a photo to save it as a reusable source face |
| `/status` | Show live numbered progress log |
| `/clear` | Clear your staged batch list |
| `/stop` | Stop the currently running job |

## Responsible Use

Only use this software with media and likenesses for which you have explicit permission. This repository contains no model weights, credentials, or user media.

## License

[GNU AGPL-3.0](LICENSE) — Anyone who modifies this software or runs a modified version as a network service (such as a web app or Telegram bot) must make the complete corresponding source code available under the same license.
