#!/usr/bin/env python3
"""
FaceSwap Studio — Telegram Bot (built with aiogram 3 + aiogram_dialog)

Architecture follows `aiogram_dialog` patterns:
  - StatesGroup (`MainSG`) with multi-window `Dialog`
  - Reactive getters feeding `Format` templates and `Select`/`Radio` widgets
  - Dedicated `MessageInput` window for one-by-one image/video batch uploads
  - Guided 2-step wizard to save new reusable source faces
  - Live numbered progress monitor (`1. Image done 100% (5.2s) ...`) + auto-send outputs
  - Connects to running `app.py` via `gradio_client` (zero duplicate ONNX models in RAM)
"""

import asyncio
import json
import os
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ContentType, ParseMode
from aiogram.filters import Command, CommandStart
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import (
    BotCommand,
    BotCommandScopeAllPrivateChats,
    BotCommandScopeChat,
    BotCommandScopeDefault,
    CallbackQuery,
    FSInputFile,
    Message,
    ReplyKeyboardRemove,
)
from aiogram_dialog import Dialog, DialogManager, ShowMode, StartMode, Window, setup_dialogs
from aiogram_dialog.widgets.input import MessageInput
from aiogram_dialog.widgets.kbd import Back, Button, Group, Radio, Row, ScrollingGroup, Select, SwitchTo
from aiogram_dialog.widgets.text import Const, Format, Multi
from gradio_client import Client, handle_file

import db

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


# ---------------- States & Session ---------------- #

class MainSG(StatesGroup):
    home = State()
    faces = State()
    save_face_name = State()
    save_face_photo = State()
    upload = State()
    live_log = State()
    settings = State()


@dataclass
class UserSession:
    selected_face: Optional[str] = None
    model_name: str = SWAPPER_CHOICES[0]
    enhancer_name: str = ENHANCER_CHOICES[0]
    swap_all: bool = False
    use_occlusion: bool = True
    staged: List[Dict[str, str]] = field(default_factory=list)  # [{path, kind, name}]
    pending_face_name: Optional[str] = None
    active_job_ids: List[str] = field(default_factory=list)
    sent_job_ids: set = field(default_factory=set)


_sessions: Dict[int, UserSession] = {}
_client_lock = threading.Lock()
_gradio_client: Optional[Client] = None


def list_saved_faces() -> List[str]:
    if not os.path.isdir(SAVED_FACES_DIR):
        return []
    return [
        os.path.splitext(fn)[0]
        for fn in sorted(os.listdir(SAVED_FACES_DIR))
        if fn.lower().endswith(".png")
    ]


def persist_session(user_id: int, sess: UserSession) -> None:
    try:
        db.save_user_prefs(
            user_id=user_id,
            selected_face=sess.selected_face,
            model_name=sess.model_name,
            enhancer_name=sess.enhancer_name,
            swap_all=sess.swap_all,
            use_occlusion=sess.use_occlusion,
        )
    except Exception as e:
        print(f"[db] save_user_prefs error: {e}", flush=True)


def get_session(user_id: int) -> UserSession:
    sess = _sessions.get(user_id)
    if sess is None:
        faces = list_saved_faces()
        prefs = None
        try:
            prefs = db.load_user_prefs(user_id)
        except Exception as e:
            print(f"[db] load_user_prefs error: {e}", flush=True)
        if prefs:
            saved_face = prefs["selected_face"]
            if saved_face not in faces:
                saved_face = faces[0] if faces else None
            sess = UserSession(
                selected_face=saved_face,
                model_name=prefs["model_name"] if prefs["model_name"] in SWAPPER_CHOICES else SWAPPER_CHOICES[0],
                enhancer_name=prefs["enhancer_name"] if prefs["enhancer_name"] in ENHANCER_CHOICES else ENHANCER_CHOICES[0],
                swap_all=bool(prefs["swap_all"]),
                use_occlusion=bool(prefs["use_occlusion"]),
            )
        else:
            sess = UserSession(selected_face=faces[0] if faces else None)
        _sessions[user_id] = sess
    return sess


def is_authorized(user_id: int) -> bool:
    return (not ALLOWED_USERS) or (user_id in ALLOWED_USERS)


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


def read_queue_jobs() -> List[Dict[str, Any]]:
    if not os.path.exists(QUEUE_FILE):
        return []
    try:
        with open(QUEUE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def format_staged_text(sess: UserSession) -> str:
    if not sess.staged:
        return "কোনো ফাইল যোগ করা হয়নি।\nএকে একে ছবি বা ভিডিও পাঠান।"
    lines = []
    for i, item in enumerate(sess.staged, start=1):
        kind_lbl = "Video" if item["kind"] == "video" else "Image"
        lines.append(f"{i}. {kind_lbl} — {item['name']}")
    return "\n".join(lines)


def format_job_log(job_ids: Optional[List[str]] = None) -> str:
    all_jobs = read_queue_jobs()
    if job_ids:
        id_set = set(job_ids)
        jobs = [j for j in all_jobs if j.get("id") in id_set]
    else:
        jobs = all_jobs[-15:]
    if not jobs:
        return "এখনো কোনো জব শুরু হয়নি।"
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


# ---------------- Getters ---------------- #

async def home_getter(dialog_manager: DialogManager, **kwargs) -> Dict[str, Any]:
    sess = get_session(dialog_manager.event.from_user.id)
    return {
        "source": sess.selected_face or "None",
        "model": sess.model_name,
        "enhancer": sess.enhancer_name,
        "staged_count": len(sess.staged),
        "has_staged": len(sess.staged) > 0,
    }


async def faces_getter(dialog_manager: DialogManager, **kwargs) -> Dict[str, Any]:
    sess = get_session(dialog_manager.event.from_user.id)
    faces = list_saved_faces()
    items = [(f"{'✅ ' if n == sess.selected_face else ''}{n}", n) for n in faces]
    return {
        "faces": items,
        "has_faces": len(items) > 0,
        "selected": sess.selected_face or "None",
    }


async def upload_getter(dialog_manager: DialogManager, **kwargs) -> Dict[str, Any]:
    sess = get_session(dialog_manager.event.from_user.id)
    return {
        "source": sess.selected_face or "None",
        "staged_count": len(sess.staged),
        "staged_text": format_staged_text(sess),
        "has_staged": len(sess.staged) > 0,
    }


async def live_log_getter(dialog_manager: DialogManager, **kwargs) -> Dict[str, Any]:
    sess = get_session(dialog_manager.event.from_user.id)
    return {"log_text": format_job_log(sess.active_job_ids or None)}


async def settings_getter(dialog_manager: DialogManager, **kwargs) -> Dict[str, Any]:
    sess = get_session(dialog_manager.event.from_user.id)
    return {
        "models": [(m, m) for m in SWAPPER_CHOICES],
        "enhancers": [(e, e) for e in ENHANCER_CHOICES],
        "swap_all_lbl": "ON ✅" if sess.swap_all else "OFF",
        "occ_lbl": "ON ✅" if sess.use_occlusion else "OFF",
    }


# ---------------- Background Monitor ---------------- #

async def _monitor_batch(
    bot: Bot,
    chat_id: int,
    user_id: int,
    job_ids: List[str],
    is_batch: bool = True,
    bg_manager: Optional[Any] = None,
) -> None:
    sess = get_session(user_id)
    if is_batch:
        status_msg = await bot.send_message(
            chat_id,
            f"⏳ <b>Batch শুরু হয়েছে</b>\n\n<pre>{format_job_log(job_ids)}</pre>",
        )
    else:
        status_msg = await bot.send_message(chat_id, "⏳ Face swap চলছে... 0% (0.0s)")
    id_set = set(job_ids)
    last_text = ""

    while True:
        await asyncio.sleep(1.5)
        jobs = [j for j in read_queue_jobs() if j.get("id") in id_set]
        if not jobs:
            continue

        if is_batch:
            text = f"📊 <b>Batch Live Progress</b>\n\n<pre>{format_job_log(job_ids)}</pre>"
        else:
            j0 = jobs[0]
            kind_lbl = "Video" if j0.get("kind") == "video" else "Image"
            st = j0.get("status", "pending")
            pct = int(j0.get("pct", 0))
            started = j0.get("started_at")
            sec = f"{max(0.0, time.time() - started):.1f}s" if (st == "running" and started) else (j0.get("elapsed") or "0.0s")
            if st == "running":
                text = f"⏳ {kind_lbl} swapping... {pct}% ({sec})"
            elif st == "pending":
                text = f"⏳ {kind_lbl} starting... 0% (0.0s)"
            elif st == "done":
                text = f"✅ {kind_lbl} done ({sec})"
            else:
                text = f"❌ Failed: {j0.get('progress', 'Error')}"

        if text != last_text:
            try:
                await status_msg.edit_text(text)
            except Exception:
                pass
            last_text = text

        for j in jobs:
            jid = j.get("id")
            if j.get("status") == "done" and jid not in sess.sent_job_ids:
                sess.sent_job_ids.add(jid)
                out_path = j.get("output_path", "")
                if out_path and os.path.exists(out_path):
                    cap = f"✅ {j.get('elapsed', '')}" if not is_batch else f"✅ {j.get('filename')} ({j.get('elapsed', '')})"
                    try:
                        if j.get("kind") == "video":
                            await bot.send_video(chat_id, FSInputFile(out_path), caption=cap)
                        else:
                            await bot.send_photo(chat_id, FSInputFile(out_path), caption=cap)
                    except Exception:
                        await bot.send_message(chat_id, f"Saved on server: <code>{out_path}</code>")

        if all(j.get("status") in ("done", "failed", "cancelled") for j in jobs):
            if is_batch:
                try:
                    await status_msg.edit_text(
                        f"✅ <b>Batch সম্পন্ন!</b>\n\n<pre>{format_job_log(job_ids)}</pre>"
                    )
                except Exception:
                    pass
            elif all(j.get("status") == "done" for j in jobs):
                try:
                    await status_msg.delete()
                except Exception:
                    pass
            if bg_manager is not None:
                try:
                    await bg_manager.start(MainSG.home, mode=StartMode.RESET_STACK, show_mode=ShowMode.SEND)
                except Exception:
                    pass
            break


# ---------------- Handlers ---------------- #

async def on_face_selected(callback: CallbackQuery, widget: Select, manager: DialogManager, item_id: str) -> None:
    sess = get_session(callback.from_user.id)
    sess.selected_face = item_id
    persist_session(callback.from_user.id, sess)
    await callback.answer(f"Selected: {item_id}")
    await manager.switch_to(MainSG.home)


async def on_save_face_name(message: Message, widget: MessageInput, manager: DialogManager) -> None:
    name = (message.text or "").strip()
    if not name:
        await message.answer("দয়া করে একটি নাম লিখুন (যেমন: <code>rahim</code>)।")
        return
    sess = get_session(message.from_user.id)
    sess.pending_face_name = name
    manager.show_mode = ShowMode.SEND
    await manager.switch_to(MainSG.save_face_photo)


async def on_save_face_photo(message: Message, widget: MessageInput, manager: DialogManager) -> None:
    if not message.photo:
        await message.answer("একটি পরিষ্কার মুখের ছবি পাঠান।")
        return
    sess = get_session(message.from_user.id)
    name = sess.pending_face_name or f"face_{uuid.uuid4().hex[:4]}"
    local_path = os.path.join(BOT_UPLOAD_DIR, f"save_{uuid.uuid4().hex[:6]}.jpg")
    await message.bot.download(message.photo[-1], destination=local_path)
    try:
        res = await asyncio.to_thread(
            lambda: get_gradio_client().predict(name=name, img=handle_file(local_path), api_name="/_save_and_sync")
        )
        msg = res[-1] if isinstance(res, (list, tuple)) else "Saved!"
        sess.selected_face = name
        sess.pending_face_name = None
        persist_session(message.from_user.id, sess)
        await message.answer(f"✅ {msg}")
    except Exception as e:
        reset_gradio_client()
        await message.answer(f"❌ Save failed: {e}")
    manager.show_mode = ShowMode.SEND
    await manager.switch_to(MainSG.faces)


async def _extract_and_download_media(message: Message, index: int = 1) -> Optional[Dict[str, str]]:
    if message.photo:
        kind = "image"
        orig = f"photo_{index}.jpg"
        file_obj = message.photo[-1]
    elif message.video:
        kind = "video"
        orig = message.video.file_name or f"video_{index}.mp4"
        file_obj = message.video
    elif message.document:
        mime = message.document.mime_type or ""
        if mime.startswith("image/"):
            kind = "image"
        elif mime.startswith("video/"):
            kind = "video"
        else:
            return None
        orig = message.document.file_name or f"file_{index}"
        file_obj = message.document
    else:
        return None

    ext = os.path.splitext(orig)[1].lower() or (".mp4" if kind == "video" else ".jpg")
    safe_base = os.path.splitext(os.path.basename(orig))[0][:32] or "media"
    local_path = os.path.join(BOT_UPLOAD_DIR, f"{uuid.uuid4().hex[:6]}_{safe_base}{ext}")
    await message.bot.download(file_obj, destination=local_path)
    return {"path": local_path, "kind": kind, "name": os.path.basename(local_path)}


async def _submit_and_monitor(
    bot: Bot,
    chat_id: int,
    user_id: int,
    items: List[Dict[str, str]],
    is_batch: bool = True,
    bg_manager: Optional[Any] = None,
) -> List[str]:
    sess = get_session(user_id)
    before_ids = {j.get("id") for j in read_queue_jobs()}
    handles = [handle_file(item["path"]) for item in items]

    # Pass the bot's selected source face image explicitly so the backend never
    # falls back to the Web UI's default face.
    src_handle = None
    if sess.selected_face:
        src_png = os.path.join(SAVED_FACES_DIR, f"{sess.selected_face}.png")
        if os.path.exists(src_png):
            src_handle = handle_file(src_png)

    await asyncio.to_thread(
        lambda: get_gradio_client().predict(
            upload_source_rgb=src_handle,
            target_files=handles,
            model_name=sess.model_name,
            enhancer_name=sess.enhancer_name,
            swap_all=sess.swap_all,
            score_thresh=0.45,
            mask_blur=0.3,
            enhancer_blend=0.65,
            use_occlusion=sess.use_occlusion,
            api_name="/add_batch_to_queue",
        )
    )
    after_jobs = read_queue_jobs()
    new_ids = [j["id"] for j in after_jobs if j.get("id") not in before_ids]
    sess.active_job_ids = new_ids
    if new_ids:
        asyncio.create_task(_monitor_batch(bot, chat_id, user_id, new_ids, is_batch=is_batch, bg_manager=bg_manager))
    return new_ids


async def on_instant_media(message: Message, widget: MessageInput, manager: DialogManager) -> None:
    """Auto-detect image/video and start face swap immediately without extra clicks."""
    sess = get_session(message.from_user.id)
    if not sess.selected_face:
        await message.answer("আগে একটি Source ফেস সিলেক্ট করুন।")
        await manager.switch_to(MainSG.faces)
        return

    item = await _extract_and_download_media(message, index=1)
    if not item:
        await message.answer("শুধু ছবি বা ভিডিও পাঠান।")
        manager.show_mode = ShowMode.NO_UPDATE
        return

    manager.show_mode = ShowMode.NO_UPDATE
    try:
        await _submit_and_monitor(
            message.bot, message.chat.id, message.from_user.id, [item],
            is_batch=False, bg_manager=manager.bg(),
        )
    except Exception as e:
        reset_gradio_client()
        await message.answer(f"❌ Start failed: {e}")


async def on_upload_media(message: Message, widget: MessageInput, manager: DialogManager) -> None:
    """In Batch Queue mode, append images/videos one by one to the staged list."""
    sess = get_session(message.from_user.id)
    item = await _extract_and_download_media(message, index=len(sess.staged) + 1)
    if not item:
        await message.answer("শুধু ছবি বা ভিডিও ফাইল পাঠান।")
        return
    sess.staged.append(item)
    manager.show_mode = ShowMode.EDIT
    await manager.switch_to(MainSG.upload)


async def on_clear_staged(callback: CallbackQuery, button: Button, manager: DialogManager) -> None:
    sess = get_session(callback.from_user.id)
    sess.staged.clear()
    await callback.answer("তালিকা খালি করা হয়েছে")


async def on_start_batch(callback: CallbackQuery, button: Button, manager: DialogManager) -> None:
    user_id = callback.from_user.id
    chat_id = callback.message.chat.id
    sess = get_session(user_id)

    if not sess.selected_face:
        await callback.answer("আগে Source ফেস সিলেক্ট করুন", show_alert=True)
        await manager.switch_to(MainSG.faces)
        return
    if not sess.staged:
        await callback.answer("আগে অন্তত ১টি ছবি/ভিডিও পাঠান", show_alert=True)
        await manager.switch_to(MainSG.upload)
        return

    items = list(sess.staged)
    try:
        await callback.answer("Starting batch...")
        await _submit_and_monitor(callback.bot, chat_id, user_id, items)
    except Exception as e:
        reset_gradio_client()
        await callback.message.answer(f"❌ Start failed: {e}")
        return

    sess.staged.clear()
    await manager.switch_to(MainSG.live_log)


async def on_stop_current(callback: CallbackQuery, button: Button, manager: DialogManager) -> None:
    try:
        await asyncio.to_thread(lambda: get_gradio_client().predict(api_name="/stop_current_job"))
        await callback.answer("Stop signal sent")
    except Exception as e:
        reset_gradio_client()
        await callback.answer(f"Stop error: {e}", show_alert=True)


async def on_refresh_log(callback: CallbackQuery, button: Button, manager: DialogManager) -> None:
    await callback.answer("Refreshed")


async def on_model_changed(callback: CallbackQuery, widget: Radio, manager: DialogManager, item_id: str) -> None:
    sess = get_session(callback.from_user.id)
    sess.model_name = item_id
    persist_session(callback.from_user.id, sess)
    await callback.answer(f"Model: {item_id}")


async def on_enhancer_changed(callback: CallbackQuery, widget: Radio, manager: DialogManager, item_id: str) -> None:
    sess = get_session(callback.from_user.id)
    sess.enhancer_name = item_id
    persist_session(callback.from_user.id, sess)
    await callback.answer(f"Enhancer: {item_id}")


async def on_toggle_swap_all(callback: CallbackQuery, button: Button, manager: DialogManager) -> None:
    sess = get_session(callback.from_user.id)
    sess.swap_all = not sess.swap_all
    persist_session(callback.from_user.id, sess)
    await callback.answer(f"Swap All: {'ON' if sess.swap_all else 'OFF'}")


async def on_toggle_occlusion(callback: CallbackQuery, button: Button, manager: DialogManager) -> None:
    sess = get_session(callback.from_user.id)
    sess.use_occlusion = not sess.use_occlusion
    persist_session(callback.from_user.id, sess)
    await callback.answer(f"Occlusion: {'ON' if sess.use_occlusion else 'OFF'}")


# ---------------- Dialog Definition ---------------- #

main_dialog = Dialog(
    Window(
        Multi(
            Const("🎭 <b>FaceSwap Studio</b>\n"),
            Format("👤 <b>Source:</b> <code>{source}</code>"),
            Format("📦 <b>Staged:</b> {staged_count} file(s)"),
            Format("🧠 <b>Model:</b> <code>{model}</code> + <code>{enhancer}</code>"),
        ),
        Row(
            SwitchTo(Const("👤 Source Face"), id="go_faces", state=MainSG.faces),
            SwitchTo(Const("📦 Batch Queue"), id="go_upload", state=MainSG.upload),
        ),
        Row(
            Button(Const("🚀 Start Batch"), id="start_home", on_click=on_start_batch, when="has_staged"),
            SwitchTo(Const("📊 Live Log"), id="go_log", state=MainSG.live_log),
        ),
        SwitchTo(Const("⚙️ Settings"), id="go_settings", state=MainSG.settings),
        MessageInput(on_instant_media, content_types=[ContentType.PHOTO, ContentType.VIDEO, ContentType.DOCUMENT]),
        getter=home_getter,
        state=MainSG.home,
    ),
    Window(
        Multi(
            Const("👤 <b>Saved Source ফেস সিলেক্ট করুন</b>\n"),
            Format("বর্তমান: <code>{selected}</code>"),
        ),
        ScrollingGroup(
            Select(
                Format("{item[0]}"),
                id="face_sel",
                item_id_getter=lambda x: x[1],
                items="faces",
                on_click=on_face_selected,
            ),
            id="faces_scroll",
            width=2,
            height=4,
            when="has_faces",
        ),
        Const("কোনো Saved Face নেই। নিচে থেকে নতুন যোগ করুন।", when=lambda d, w, m: not d["has_faces"]),
        SwitchTo(Const("➕ Save New Face"), id="go_save_face", state=MainSG.save_face_name),
        SwitchTo(Const("⬅️ Back"), id="faces_back", state=MainSG.home),
        getter=faces_getter,
        state=MainSG.faces,
    ),
    Window(
        Const("📝 নতুন Source ফেসের <b>নাম</b> লিখুন (যেমন: <code>rahim</code>):"),
        MessageInput(on_save_face_name, content_types=[ContentType.TEXT]),
        SwitchTo(Const("⬅️ Cancel"), id="save_name_cancel", state=MainSG.faces),
        state=MainSG.save_face_name,
    ),
    Window(
        Const("📸 এখন ওই ব্যক্তির একটি পরিষ্কার <b>ছবি</b> পাঠান:"),
        MessageInput(on_save_face_photo, content_types=[ContentType.PHOTO]),
        SwitchTo(Const("⬅️ Cancel"), id="save_photo_cancel", state=MainSG.faces),
        state=MainSG.save_face_photo,
    ),
    Window(
        Multi(
            Const("📤 <b>Target ছবি বা ভিডিও পাঠান (একে একে)</b>"),
            Format("👤 Source: <code>{source}</code> | মোট: <b>{staged_count}</b>টি\n"),
            Format("<pre>{staged_text}</pre>"),
        ),
        MessageInput(on_upload_media, content_types=[ContentType.PHOTO, ContentType.VIDEO, ContentType.DOCUMENT]),
        Row(
            Button(Const("🚀 Start Batch"), id="start_upload", on_click=on_start_batch, when="has_staged"),
            Button(Const("🗑 Clear List"), id="clear_upload", on_click=on_clear_staged, when="has_staged"),
        ),
        SwitchTo(Const("⬅️ Back"), id="upload_back", state=MainSG.home),
        getter=upload_getter,
        state=MainSG.upload,
    ),
    Window(
        Multi(
            Const("📊 <b>Live Processing Log</b>\n"),
            Format("<pre>{log_text}</pre>"),
        ),
        Row(
            Button(Const("🔄 Refresh"), id="refresh_log", on_click=on_refresh_log),
            Button(Const("⏹ Stop Current"), id="stop_log", on_click=on_stop_current),
        ),
        SwitchTo(Const("⬅️ Home"), id="log_home", state=MainSG.home),
        getter=live_log_getter,
        state=MainSG.live_log,
    ),
    Window(
        Const("⚙️ <b>Settings</b>\n\nমডেল ও এনহ্যান্সার বেছে নিন:"),
        Group(
            Radio(
                Format("🔘 {item[0]}"),
                Format("⚪ {item[0]}"),
                id="radio_model",
                item_id_getter=lambda x: x[1],
                items="models",
                on_click=on_model_changed,
            ),
            width=1,
        ),
        Group(
            Radio(
                Format("✨ {item[0]}"),
                Format("▫️ {item[0]}"),
                id="radio_enhancer",
                item_id_getter=lambda x: x[1],
                items="enhancers",
                on_click=on_enhancer_changed,
            ),
            width=1,
        ),
        Row(
            Button(Format("Swap All: {swap_all_lbl}"), id="tog_all", on_click=on_toggle_swap_all),
            Button(Format("XSeg Mask: {occ_lbl}"), id="tog_occ", on_click=on_toggle_occlusion),
        ),
        SwitchTo(Const("⬅️ Back"), id="settings_back", state=MainSG.home),
        getter=settings_getter,
        state=MainSG.settings,
    ),
)


# ---------------- Entrypoint ---------------- #

router = Router()


@router.message(CommandStart())
@router.message(Command("menu"))
async def cmd_start(message: Message, dialog_manager: DialogManager) -> None:
    if not is_authorized(message.from_user.id):
        await message.answer("⛔ Unauthorized user.")
        return
    # Remove any stale ReplyKeyboard cached from an older bot using this token
    rm = await message.answer("🎭 FaceSwap Studio loading...", reply_markup=ReplyKeyboardRemove())
    try:
        await rm.delete()
    except Exception:
        pass
    await dialog_manager.start(MainSG.home, mode=StartMode.RESET_STACK)


@router.message(Command("faces"))
async def cmd_faces(message: Message, dialog_manager: DialogManager) -> None:
    if not is_authorized(message.from_user.id):
        return
    await dialog_manager.start(MainSG.faces, mode=StartMode.RESET_STACK)


@router.message(Command("upload"))
async def cmd_upload(message: Message, dialog_manager: DialogManager) -> None:
    if not is_authorized(message.from_user.id):
        return
    await dialog_manager.start(MainSG.upload, mode=StartMode.RESET_STACK)


@router.message(Command("settings"))
async def cmd_settings(message: Message, dialog_manager: DialogManager) -> None:
    if not is_authorized(message.from_user.id):
        return
    await dialog_manager.start(MainSG.settings, mode=StartMode.RESET_STACK)


@router.message(Command("status"))
async def cmd_status(message: Message, dialog_manager: DialogManager) -> None:
    if not is_authorized(message.from_user.id):
        return
    await dialog_manager.start(MainSG.live_log, mode=StartMode.RESET_STACK)


async def _reset_bot_commands(bot: Bot) -> None:
    cmds = [
        BotCommand(command="start", description="Open FaceSwap Studio"),
        BotCommand(command="faces", description="Select or save source face"),
        BotCommand(command="batch", description="Open Batch Queue mode"),
        BotCommand(command="status", description="Live batch progress log"),
        BotCommand(command="settings", description="Model & enhancer settings"),
    ]
    # Wipe cached old bot commands across all scopes
    for scope in (BotCommandScopeDefault(), BotCommandScopeAllPrivateChats()):
        try:
            await bot.delete_my_commands(scope=scope)
            await bot.set_my_commands(cmds, scope=scope)
        except Exception as e:
            print(f"[bot] commands scope warning ({scope}): {e}", flush=True)
    for uid in ALLOWED_USERS:
        try:
            scope = BotCommandScopeChat(chat_id=uid)
            await bot.delete_my_commands(scope=scope)
            await bot.set_my_commands(cmds, scope=scope)
        except Exception as e:
            print(f"[bot] chat commands warning ({uid}): {e}", flush=True)


@router.message(Command("batch"))
async def cmd_batch(message: Message, dialog_manager: DialogManager) -> None:
    if not is_authorized(message.from_user.id):
        return
    await dialog_manager.start(MainSG.upload, mode=StartMode.RESET_STACK)


fallback_router = Router()


@fallback_router.message(F.photo | F.video | F.document)
async def fallback_instant_media(message: Message, dialog_manager: DialogManager) -> None:
    """Only runs when no dialog window is capturing media (e.g. before /start)."""
    if not is_authorized(message.from_user.id):
        return
    sess = get_session(message.from_user.id)
    if not sess.selected_face:
        await message.answer("আগে /faces থেকে একটি Source ফেস সিলেক্ট করুন।")
        return
    item = await _extract_and_download_media(message, index=1)
    if not item:
        await message.answer("শুধু ছবি বা ভিডিও পাঠান।")
        return
    try:
        await _submit_and_monitor(message.bot, message.chat.id, message.from_user.id, [item], is_batch=False)
    except Exception as e:
        reset_gradio_client()
        await message.answer(f"❌ Start failed: {e}")


async def main() -> None:
    if not BOT_TOKEN:
        raise SystemExit("ERROR: Set TELEGRAM_BOT_TOKEN in .env or environment before running bot.py")

    db.init_db()
    bot = Bot(token=BOT_TOKEN, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    await _reset_bot_commands(bot)

    dp = Dispatcher(storage=MemoryStorage())
    dp.include_router(router)           # commands always work
    dp.include_router(main_dialog)      # active dialog captures media FIRST (save face / batch upload / home)
    dp.include_router(fallback_router)  # only runs when outside any dialog
    setup_dialogs(dp)

    print(f"[bot] aiogram_dialog polling started | backend={API_URL} | allowed={ALLOWED_USERS or 'ALL'}", flush=True)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
