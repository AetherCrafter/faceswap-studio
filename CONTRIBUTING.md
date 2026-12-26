# Contributing to FaceSwap Studio

Thanks for your interest in improving **FaceSwap Studio**! Contributions of all kinds — bug fixes, performance improvements, UI/UX polish, Telegram bot flows, Docker support, and documentation — are welcome.

## License

This project is licensed under the **GNU AGPL-3.0**. By submitting a Pull Request, you agree that your contributions will be licensed under the same terms.

## Quick Setup

```bash
git clone https://github.com/AetherCrafter/faceswap-studio.git
cd faceswap-studio
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

> **Security Rule:** Never commit `.env`, `.ui_creds`, `data/`, `*.db`, `saved_faces/`, `queue_uploads/`, `queue.json`, model weights (`*.onnx`), or user media.

## Workflow

1. **Fork** this repository and clone your fork.
2. Create a feature or fix branch from `main`:
   ```bash
   git checkout -b feat/your-feature-name
   ```
3. Make clean, focused changes. Keep `app.py`, `bot.py`, and `db.py` modular and readable.
4. Run basic syntax checks before committing:
   ```bash
   python3 -m py_compile app.py bot.py db.py
   ```
5. Push your branch and open a **Pull Request** describing what you changed and how you tested it.

## Good Areas to Help

- **Performance:** CUDA / GPU execution provider auto-detection & benchmarks
- **Architecture:** Split `app.py` into `engine.py`, `queue.py`, and `ui.py`
- **Deployment:** `Dockerfile` & `docker-compose.yml`
- **Telegram Bot (`aiogram_dialog`):** Multi-user queues, webhook mode, video result previews
- **Web UI (Gradio):** Video output gallery & improved mobile controls

## Responsible Use

Please ensure all examples, tests, and documentation respect privacy and consent. Never submit personal or non-consensual media to issues or pull requests.
