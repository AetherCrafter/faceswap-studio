#!/usr/bin/env python3
"""
FaceSwap Studio — Telegram Bot

Controls the FaceSwap Studio backend (`app.py`) from Telegram with a clean
mobile-first workflow:
  1. Select a saved source face (tap inline button)
  2. Send target images or videos one by one (appends to your staged batch)
  3. Tap "Start Batch" -> live numbered progress log (`%` and `seconds`)
  4. Receive finished swapped images/videos directly in chat

Zero extra heavy dependencies: uses `httpx` and `gradio_client`.
Reads configuration from environment variables or a local `.env` file.
"""

import json
import os
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import httpx
from gradio_client import Client, handle_file

APP_DATA_DIR = os.environ.get("FACESWAP_DATA_DIR", os.path.dirname(os.path.abspath(__file__)))
SAVED_FACES_DIR = os.path.join(APP_DATA_DIR, "saved_faces")
QUEUE_FILE = os.path.join(APP_DATA_DIR, "queue.json")
BOT_UPLOAD_DIR = os.path.join(tempfile.gettempdir(), "faceswap_bot_uploads")
os.makedirs(BOT_UPLOAD_DIR, exist_ok=True)
os.makedirs(SAVED_FACES_DIR, exist_ok=True)

SWAPPER_CHOICES = ["hyperswap_1a_256", "inswapper_128_fp16"]
ENHANCER_CHOICES = ["gpen_bfr_512", "gpen_bfr_256", "none"]


def _load_dotenv(path: str) -> None:
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


_load_dotenv(os.path.join(APP_DATA_DIR, ".env"))

BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
API_URL = os.environ.get("FACESWAP_API_URL", "http://127.0.0.1:7860").rstrip("/")
UI_USER = os.environ.get("FF_UI_USER", "").strip()
UI_PASS = os.environ.get("FF_UI_PASS", "").strip()
ALLOWED_USERS_RAW = os.environ.get("BOT_ALLOWED_USERS", "").strip()
ALLOWED_USERS = {int(x.strip()) for x in ALLOWED_USERS_RAW.split(",") if x.strip().isdigit()}

TG_API = f"https://api.telegram.org/bot{BOT_TOKEN}"
TG_FILE_API = f"https://api.telegram.org/file/bot{BOT_TOKEN}"


@dataclass
class UserSession:
    selected_face: Optional[str] = None
    model_name: str = SWAPPER_CHOICES[0]
    enhancer_name: str = ENHANCER_CHOICES[0]
    swap_all: bool = False
    use_occlusion: bool = True
    staged: List[Dict[str, str]] = field(default_factory=list)  # [{path, kind, name}]
    awaiting_save_name: Optional[str] = None
    active_job_ids: List[str] = field(default_factory=list)
    sent_job_ids: set = field(default_factory=set)
    monitor_msg_id: Optional[int] = None


_sessions: Dict[int, UserSession] = {}
_sessions_lock = threading.Lock()
_client_lock = threading.Lock()
_gradio_client: Optional[Client] = None


def list_saved_faces() -> List[str]:
    if not os.path.isdir(SAVED_FACES_DIR):
        return []
    names = []
    for fn in sorted(os.listdir(SAVED_FACES_DIR)):
        if fn.lower().endswith(".png"):
            names.append(os.path.splitext(fn)[0])
    return names


def get_session(chat_id: int) -> UserSession:
    with _sessions_lock:
        sess = _sessions.get(chat_id)
        if sess is None:
            faces = list_saved_faces()
            sess = UserSession(selected_face=faces[0] if faces else None)
            _sessions[chat_id] = sess
        return sess


def is_authorized(user_id: int) -> bool:
    if not ALLOWED_USERS:
        return True
    return user_id in ALLOWED_USERS


def get_gradio_client() -> Client:
    global _gradio_client
    with _client_lock:
        if _gradio_client is None:
            auth = (UI_USER, UI_PASS) if (UI_USER and UI_PASS) else None
            _gradio_client = Client(API_URL, auth=auth)
        return _gradio_client


def reset_gradio_client() -> None:
    global _gradio_client
    with _client_lock:
        _gradio_client = None


# ---------------- Telegram API Helpers ---------------- #

def tg_call(method: str, data: Optional[Dict[str, Any]] = None, timeout: float = 35.0) -> Dict[str, Any]:
    with httpx.Client(timeout=timeout) as client:
        r = client.post(f"{TG_API}/{method}", json=data or {})
        r.raise_for_status()
        return r.json()


def tg_send_message(chat_id: int, text: str, reply_markup: Optional[Dict[str, Any]] = None) -> Optional[int]:
    payload: Dict[str, Any] = {"chat_id": chat_id, "text": text}
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup
    try:
        res = tg_call("sendMessage", payload)
        return res.get("result", {}).get("message_id")
    except Exception as e:
        print(f"[tg] sendMessage failed: {e}", flush=True)
        return None


def tg_edit_message(chat_id: int, message_id: int, text: str, reply_markup: Optional[Dict[str, Any]] = None) -> None:
    payload: Dict[str, Any] = {"chat_id": chat_id, "message_id": message_id, "text": text}
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup
    try:
        tg_call("editMessageText", payload)
    except Exception:
        pass


def tg_answer_callback(callback_id: str, text: str = "") -> None:
    try:
        tg_call("answerCallbackQuery", {"callback_query_id": callback_id, "text": text})
    except Exception:
        pass


def tg_send_media(chat_id: int, filepath: str, kind: str, caption: str = "") -> None:
    if not os.path.exists(filepath):
        return
    method = "sendVideo" if kind == "video" else "sendPhoto"
    field_name = "video" if kind == "video" else "photo"
    try:
        with httpx.Client(timeout=180.0) as client, open(filepath, "rb") as f:
            r = client.post(
                f"{TG_API}/{method}",
                data={"chat_id": str(chat_id), "caption": caption[:1000]},
                files={field_name: (os.path.basename(filepath), f)},
            )
            r.raise_for_status()
    except Exception as e:
        print(f"[tg] {method} failed for {filepath}: {e}", flush=True)
        tg_send_message(chat_id, f"Saved on server (upload failed): {filepath}")


def tg_download_file(file_id: str, fallback_name: str) -> Tuple[str, str]:
    info = tg_call("getFile", {"file_id": file_id})
    remote_path = info["result"]["file_path"]
    ext = os.path.splitext(remote_path)[1].lower() or os.path.splitext(fallback_name)[1].lower() or ".jpg"
    safe_base = os.path.splitext(os.path.basename(fallback_name))[0][:40] or uuid.uuid4().hex[:8]
    local_path = os.path.join(BOT_UPLOAD_DIR, f"{uuid.uuid4().hex[:6]}_{safe_base}{ext}")
    with httpx.Client(timeout=180.0) as client:
        with client.stream("GET", f"{TG_FILE_API}/{remote_path}") as r:
            r.raise_for_status()
            with open(local_path, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
    return local_path, os.path.basename(local_path)


# ---------------- UI Keyboards ---------------- #

def main_menu_keyboard(sess: UserSession) -> Dict[str, Any]:
    return {
        "inline_keyboard": [
            [
                {"text": f"👤 Source: {sess.selected_face or 'None'}", "callback_data": "menu:faces"},
                {"text": f"📦 List ({len(sess.staged)})", "callback_data": "menu:staged"},
            ],
            [
                {"text": "🚀 Start Batch", "callback_data": "batch:start"},
                {"text": "🗑 Clear List", "callback_data": "batch:clear"},
            ],
            [
                {"text": f"🧠 {sess.model_name}", "callback_data": "toggle:model"},
                {"text": f"✨ {sess.enhancer_name}", "callback_data": "toggle:enhancer"},
            ],
            [
                {"text": "📊 Status", "callback_data": "batch:status"},
                {"text": "⏹ Stop Current", "callback_data": "batch:stop"},
            ],
        ]
    }


def faces_keyboard(sess: UserSession) -> Dict[str, Any]:
    faces = list_saved_faces()
    rows: List[List[Dict[str, str]]] = []
    for i in range(0, len(faces), 2):
        row = []
        for name in faces[i : i + 2]:
            prefix = "✅ " if name == sess.selected_face else ""
            row.append({"text": f"{prefix}{name}", "callback_data": f"face:{name}"})
        rows.append(row)
    rows.append([{"text": "⬅️ Back", "callback_data": "menu:home"}])
    return {"inline_keyboard": rows}


def format_staged_text(sess: UserSession) -> str:
    if not sess.staged:
        return "তালিকা খালি। একে একে Target ছবি বা ভিডিও পাঠান।"
    lines = [f"Source: {sess.selected_face or 'None'} | Staged ({len(sess.staged)}):"]
    for i, item in enumerate(sess.staged, start=1):
        kind_lbl = "Video" if item["kind"] == "video" else "Image"
        lines.append(f"{i}. {kind_lbl} — {item['name']}")
    return "\n".join(lines)


def read_queue_jobs() -> List[Dict[str, Any]]:
    if not os.path.exists(QUEUE_FILE):
        return []
    try:
        with open(QUEUE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def format_job_log(job_ids: Optional[List[str]] = None) -> str:
    all_jobs = read_queue_jobs()
    if job_ids:
        id_set = set(job_ids)
        jobs = [j for j in all_jobs if j.get("id") in id_set]
    else:
        jobs = all_jobs[-15:]
    if not jobs:
        return "এখনো কোনো জব নেই।"
    now = time.time()
    lines = []
    for idx, j in enumerate(jobs, start=1):
        kind_lbl = "Video" if j.get("kind") == "video" else "Image"
        status = j.get("status", "pending")
        pct = int(j.get("pct", 0))
        name = j.get("filename", "")
        if status == "running":
            started = j.get("started_at")
            sec = f"{max(0.0, now - started):.1f}s" if started else (j.get("elapsed") or "0.0s")
            lines.append(f"{idx}. {kind_lbl} processing {pct}% ({sec}) — {name}")
        elif status == "done":
            lines.append(f"{idx}. {kind_lbl} done 100% ({j.get('elapsed') or '0.0s'}) — {name} ✅")
        elif status == "pending":
            lines.append(f"{idx}. {kind_lbl} waiting 0% (0.0s) — {name}")
        elif status == "cancelled":
            lines.append(f"{idx}. {kind_lbl} cancelled {pct}% — {name} ⏹")
        else:
            lines.append(f"{idx}. {kind_lbl} failed ({j.get('progress', 'Error')}) — {name} ❌")
    return "\n".join(lines)


# ---------------- Background Job Monitor ---------------- #

def _monitor_batch(chat_id: int, job_ids: List[str]) -> None:
    sess = get_session(chat_id)
    msg_id = tg_send_message(chat_id, "⏳ Batch শুরু হয়েছে...\n\n" + format_job_log(job_ids))
    sess.monitor_msg_id = msg_id
    id_set = set(job_ids)
    last_text = ""

    while True:
        time.sleep(2.0)
        jobs = [j for j in read_queue_jobs() if j.get("id") in id_set]
        if not jobs:
            continue
        text = "📊 Batch Live Progress\n\n" + format_job_log(job_ids)
        if msg_id and text != last_text:
            tg_edit_message(chat_id, msg_id, text)
            last_text = text

        for j in jobs:
            jid = j.get("id")
            if j.get("status") == "done" and jid not in sess.sent_job_ids:
                sess.sent_job_ids.add(jid)
                out_path = j.get("output_path", "")
                if out_path and os.path.exists(out_path):
                    cap = f"✅ {j.get('filename')} ({j.get('elapsed', '')})"
                    tg_send_media(chat_id, out_path, j.get("kind", "image"), caption=cap)

        if all(j.get("status") in ("done", "failed", "cancelled") for j in jobs):
            if msg_id:
                tg_edit_message(chat_id, msg_id, "✅ Batch সম্পন্ন!\n\n" + format_job_log(job_ids))
            break


def start_batch_for_chat(chat_id: int) -> None:
    sess = get_session(chat_id)
    if not sess.selected_face:
        tg_send_message(chat_id, "আগে একটি Saved Source ফেস সিলেক্ট করুন।", faces_keyboard(sess))
        return
    if not sess.staged:
        tg_send_message(chat_id, "আগে অন্তত ১টি Target ছবি বা ভিডিও পাঠান।", main_menu_keyboard(sess))
        return

    before_ids = {j.get("id") for j in read_queue_jobs()}
    target_handles = [handle_file(item["path"]) for item in sess.staged]

    try:
        client = get_gradio_client()
        # Select face in backend session if supported, otherwise backend uses default saved face
        res = client.predict(
            upload_source_rgb=None,
            target_files=target_handles,
            model_name=sess.model_name,
            enhancer_name=sess.enhancer_name,
            swap_all=sess.swap_all,
            score_thresh=0.45,
            mask_blur=0.3,
            enhancer_blend=0.65,
            use_occlusion=sess.use_occlusion,
            api_name="/add_batch_to_queue",
        )
        msg = res[2] if isinstance(res, (list, tuple)) and len(res) > 2 else "Queued"
    except Exception as e:
        reset_gradio_client()
        tg_send_message(chat_id, f"❌ Start করতে সমস্যা হয়েছে: {e}")
        return

    after_jobs = read_queue_jobs()
    new_ids = [j["id"] for j in after_jobs if j.get("id") not in before_ids]
    sess.staged.clear()
    sess.active_job_ids = new_ids
    tg_send_message(chat_id, str(msg), main_menu_keyboard(sess))
    if new_ids:
        threading.Thread(target=_monitor_batch, args=(chat_id, new_ids), daemon=True).start()


def stop_current_backend_job(chat_id: int) -> None:
    try:
        get_gradio_client().predict(api_name="/stop_current_job")
        tg_send_message(chat_id, "⏹ বর্তমান জব থামানোর সিগন্যাল পাঠানো হয়েছে।")
    except Exception as e:
        reset_gradio_client()
        tg_send_message(chat_id, f"Stop failed: {e}")


# ---------------- Update Handlers ---------------- #

def handle_message(msg: Dict[str, Any]) -> None:
    chat_id = msg["chat"]["id"]
    user_id = msg.get("from", {}).get("id", chat_id)
    if not is_authorized(user_id):
        tg_send_message(chat_id, "⛔ Unauthorized user.")
        return

    sess = get_session(chat_id)
    text = (msg.get("text") or "").strip()

    # Commands
    if text in ("/start", "/menu", "/help"):
        welcome = (
            "🎭 FaceSwap Studio Bot\n\n"
            "1. Saved Source ফেস সিলেক্ট করুন\n"
            "2. একে একে Target ছবি বা ভিডিও পাঠান\n"
            "3. 🚀 Start Batch চাপুন\n\n"
            "কমান্ড:\n"
            "/faces — Saved faces তালিকা\n"
            "/save <name> — (ছবি রিপ্লাই দিয়ে) নতুন Source ফেস সেভ করুন\n"
            "/status — Live progress দেখুন\n"
            "/clear — Staged তালিকা খালি করুন\n"
            "/stop — বর্তমান জব থামান"
        )
        tg_send_message(chat_id, welcome, main_menu_keyboard(sess))
        return

    if text == "/faces":
        tg_send_message(chat_id, "Saved Source ফেস সিলেক্ট করুন:", faces_keyboard(sess))
        return

    if text == "/status":
        tg_send_message(chat_id, "📊 Status\n\n" + format_job_log(sess.active_job_ids or None), main_menu_keyboard(sess))
        return

    if text == "/clear":
        sess.staged.clear()
        tg_send_message(chat_id, "🗑 Staged তালিকা খালি করা হয়েছে।", main_menu_keyboard(sess))
        return

    if text == "/stop":
        stop_current_backend_job(chat_id)
        return

    if text.startswith("/save"):
        parts = text.split(maxsplit=1)
        if len(parts) < 2:
            tg_send_message(chat_id, "ব্যবহার: ছবির রিপ্লাইতে লিখুন `/save myface`")
            return
        name = parts[1].strip()
        replied = msg.get("reply_to_message") or {}
        if not replied.get("photo"):
            tg_send_message(chat_id, "একটি ছবির রিপ্লাই দিয়ে `/save <name>` পাঠান।")
            return
        file_id = replied["photo"][-1]["file_id"]
        path, _ = tg_download_file(file_id, f"{name}.jpg")
        try:
            res = get_gradio_client().predict(name=name, img=handle_file(path), api_name="/_save_and_sync")
            status_msg = res[-1] if isinstance(res, (list, tuple)) else "Saved!"
            sess.selected_face = name
            tg_send_message(chat_id, f"✅ {status_msg}", main_menu_keyboard(sess))
        except Exception as e:
            reset_gradio_client()
            tg_send_message(chat_id, f"❌ Save failed: {e}")
        return

    # Media upload -> append one by one to staged batch
    if msg.get("photo"):
        file_id = msg["photo"][-1]["file_id"]
        path, local_name = tg_download_file(file_id, f"photo_{len(sess.staged)+1}.jpg")
        sess.staged.append({"path": path, "kind": "image", "name": local_name})
        tg_send_message(chat_id, f"➕ Image যোগ হয়েছে!\n\n{format_staged_text(sess)}", main_menu_keyboard(sess))
        return

    if msg.get("video"):
        v = msg["video"]
        path, local_name = tg_download_file(v["file_id"], v.get("file_name") or f"video_{len(sess.staged)+1}.mp4")
        sess.staged.append({"path": path, "kind": "video", "name": local_name})
        tg_send_message(chat_id, f"➕ Video যোগ হয়েছে!\n\n{format_staged_text(sess)}", main_menu_keyboard(sess))
        return

    if msg.get("document"):
        doc = msg["document"]
        mime = doc.get("mime_type", "")
        fname = doc.get("file_name") or f"file_{len(sess.staged)+1}"
        if mime.startswith("image/"):
            kind = "image"
        elif mime.startswith("video/"):
            kind = "video"
        else:
            tg_send_message(chat_id, "শুধু ছবি বা ভিডিও ফাইল পাঠান।")
            return
        path, local_name = tg_download_file(doc["file_id"], fname)
        sess.staged.append({"path": path, "kind": kind, "name": local_name})
        tg_send_message(chat_id, f"➕ {kind.title()} যোগ হয়েছে!\n\n{format_staged_text(sess)}", main_menu_keyboard(sess))
        return

    tg_send_message(chat_id, "ছবি/ভিডিও পাঠান অথবা নিচের মেনু ব্যবহার করুন।", main_menu_keyboard(sess))


def handle_callback(cb: Dict[str, Any]) -> None:
    cb_id = cb["id"]
    msg = cb.get("message") or {}
    chat_id = msg.get("chat", {}).get("id")
    user_id = cb.get("from", {}).get("id", chat_id)
    data = cb.get("data", "")

    if not chat_id or not is_authorized(user_id):
        tg_answer_callback(cb_id, "Unauthorized")
        return

    sess = get_session(chat_id)

    if data == "menu:home":
        tg_answer_callback(cb_id)
        tg_edit_message(chat_id, msg["message_id"], format_staged_text(sess), main_menu_keyboard(sess))
    elif data == "menu:faces":
        tg_answer_callback(cb_id)
        tg_edit_message(chat_id, msg["message_id"], "Saved Source ফেস সিলেক্ট করুন:", faces_keyboard(sess))
    elif data == "menu:staged":
        tg_answer_callback(cb_id)
        tg_edit_message(chat_id, msg["message_id"], format_staged_text(sess), main_menu_keyboard(sess))
    elif data.startswith("face:"):
        chosen = data.split(":", 1)[1]
        sess.selected_face = chosen
        tg_answer_callback(cb_id, f"Selected: {chosen}")
        tg_edit_message(chat_id, msg["message_id"], f"✅ Source: {chosen}\n\n{format_staged_text(sess)}", main_menu_keyboard(sess))
    elif data == "toggle:model":
        idx = (SWAPPER_CHOICES.index(sess.model_name) + 1) % len(SWAPPER_CHOICES)
        sess.model_name = SWAPPER_CHOICES[idx]
        tg_answer_callback(cb_id, sess.model_name)
        tg_edit_message(chat_id, msg["message_id"], format_staged_text(sess), main_menu_keyboard(sess))
    elif data == "toggle:enhancer":
        idx = (ENHANCER_CHOICES.index(sess.enhancer_name) + 1) % len(ENHANCER_CHOICES)
        sess.enhancer_name = ENHANCER_CHOICES[idx]
        tg_answer_callback(cb_id, sess.enhancer_name)
        tg_edit_message(chat_id, msg["message_id"], format_staged_text(sess), main_menu_keyboard(sess))
    elif data == "batch:clear":
        sess.staged.clear()
        tg_answer_callback(cb_id, "Cleared")
        tg_edit_message(chat_id, msg["message_id"], "🗑 তালিকা খালি করা হয়েছে।", main_menu_keyboard(sess))
    elif data == "batch:start":
        tg_answer_callback(cb_id, "Starting...")
        threading.Thread(target=start_batch_for_chat, args=(chat_id,), daemon=True).start()
    elif data == "batch:status":
        tg_answer_callback(cb_id)
        tg_send_message(chat_id, "📊 Status\n\n" + format_job_log(sess.active_job_ids or None), main_menu_keyboard(sess))
    elif data == "batch:stop":
        tg_answer_callback(cb_id, "Stopping...")
        stop_current_backend_job(chat_id)


def run_polling() -> None:
    if not BOT_TOKEN:
        raise SystemExit("ERROR: Set TELEGRAM_BOT_TOKEN in .env or environment before running bot.py")
    print(f"[bot] Started polling | backend={API_URL} | allowed_users={ALLOWED_USERS or 'ALL'}", flush=True)
    offset = 0
    while True:
        try:
            res = tg_call("getUpdates", {"offset": offset, "timeout": 25}, timeout=35.0)
            for upd in res.get("result", []):
                offset = upd["update_id"] + 1
                if "message" in upd:
                    handle_message(upd["message"])
                elif "callback_query" in upd:
                    handle_callback(upd["callback_query"])
        except KeyboardInterrupt:
            print("[bot] Stopped.", flush=True)
            break
        except Exception as e:
            print(f"[bot] Polling error: {e}", flush=True)
            time.sleep(3.0)


if __name__ == "__main__":
    run_polling()
