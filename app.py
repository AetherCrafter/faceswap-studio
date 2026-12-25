import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import cv2
import gradio as gr
import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

OUTPUT_ROOT = "/root/output"
APP_DATA_DIR = "/root/.gemini/antigravity-cli/scratch/inswapper-ui"
SAVED_FACES_DIR = os.path.join(APP_DATA_DIR, "saved_faces")
QUEUE_UPLOADS_DIR = os.path.join(APP_DATA_DIR, "queue_uploads")
QUEUE_FILE = os.path.join(APP_DATA_DIR, "queue.json")
for _d in (OUTPUT_ROOT, SAVED_FACES_DIR, QUEUE_UPLOADS_DIR):
    os.makedirs(_d, exist_ok=True)

MODEL_DIR = "/root/.gemini/antigravity-cli/scratch/facefusion/.assets/models"
YOLOFACE_PATH = os.path.join(MODEL_DIR, "yoloface_8n.onnx")
ARCFACE_PATH = os.path.join(MODEL_DIR, "arcface_w600k_r50.onnx")
INSWAPPER_PATH = os.path.join(MODEL_DIR, "inswapper_128_fp16.onnx")
HYPERSWAP_PATH = os.path.join(MODEL_DIR, "hyperswap_1a_256.onnx")
GPEN_256_PATH = os.path.join(MODEL_DIR, "gpen_bfr_256.onnx")
GPEN_512_PATH = os.path.join(MODEL_DIR, "gpen_bfr_512.onnx")
XSEG_PATH = os.path.join(MODEL_DIR, "xseg_1.onnx")
FAN2D_PATH = os.path.join(MODEL_DIR, "2dfan4.onnx")

SWAPPER_CHOICES = ["hyperswap_1a_256", "inswapper_128_fp16"]
ENHANCER_CHOICES = ["gpen_bfr_512", "gpen_bfr_256", "none"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}

# Exact FaceFusion warp templates (facefusion/face_helper.py)
ARCFACE_112_V2 = (
    np.array(
        [
            [0.34191607, 0.46157411],
            [0.65653393, 0.45983393],
            [0.50022500, 0.64050536],
            [0.37097589, 0.82469196],
            [0.63151696, 0.82325089],
        ],
        dtype=np.float32,
    )
    * 112.0
)

ARCFACE_128 = np.array(
    [
        [0.36167656, 0.40387734],
        [0.63696719, 0.40235469],
        [0.50019687, 0.56044219],
        [0.38710391, 0.72160547],
        [0.61507734, 0.72034453],
    ],
    dtype=np.float32,
)

FFHQ_512 = (
    np.array(
        [
            [0.37691676, 0.46864664],
            [0.62285697, 0.46912813],
            [0.50123859, 0.61331904],
            [0.39308822, 0.72541100],
            [0.61150205, 0.72490465],
        ],
        dtype=np.float32,
    )
    * 512.0
)


def _make_session(path: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.environ.get("FF_THREADS", "4"))
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3
    return ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])


print("[init] Loading clean FaceFusion-exact ONNX pipeline...")
t0 = time.time()
yolo_sess = _make_session(YOLOFACE_PATH)
arc_sess = _make_session(ARCFACE_PATH)
fan2d_sess = _make_session(FAN2D_PATH)
xseg_sess = _make_session(XSEG_PATH)
_swappers: Dict[str, ort.InferenceSession] = {
    "hyperswap_1a_256": _make_session(HYPERSWAP_PATH),
    "inswapper_128_fp16": _make_session(INSWAPPER_PATH),
}
_enhancers: Dict[str, ort.InferenceSession] = {
    "gpen_bfr_512": _make_session(GPEN_512_PATH),
    "gpen_bfr_256": _make_session(GPEN_256_PATH),
}
_m = onnx.load(INSWAPPER_PATH)
EMAP = numpy_helper.to_array(_m.graph.initializer[-1]).astype(np.float32)
del _m
print(f"[init] All 8 models ready in {time.time() - t0:.2f}s")

_infer_lock = threading.Lock()


def get_output_dir(model_name: str, enhancer_name: str) -> str:
    tag = f"{model_name}+{enhancer_name}" if enhancer_name != "none" else model_name
    d = os.path.join(OUTPUT_ROOT, tag)
    os.makedirs(d, exist_ok=True)
    return d


def detect_faces(
    bgr: np.ndarray, score_thresh: float = 0.5, iou_thresh: float = 0.4
) -> List[Tuple[np.ndarray, np.ndarray, float]]:
    h, w = bgr.shape[:2]
    size = 640
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(bgr, (nw, nh))
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[:nh, :nw] = resized

    inp = np.transpose(canvas.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
    out = yolo_sess.run(None, {"input": inp})[0][0].T
    scores = out[:, 4]
    keep = scores >= score_thresh
    if not np.any(keep):
        return []

    out = out[keep]
    scores = scores[keep]
    cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
    x1 = (cx - bw / 2.0) / scale
    y1 = (cy - bh / 2.0) / scale
    x2 = (cx + bw / 2.0) / scale
    y2 = (cy + bh / 2.0) / scale

    boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
    idxs = cv2.dnn.NMSBoxes(boxes_xywh, scores.tolist(), score_thresh, iou_thresh)
    if len(idxs) == 0:
        return []

    results = []
    for i in np.array(idxs).flatten():
        bbox = np.array([x1[i], y1[i], x2[i], y2[i]], dtype=np.float32)
        kps = out[i, 5:20].reshape(5, 3)[:, :2] / scale
        results.append((bbox, kps.astype(np.float32), float(scores[i])))

    results.sort(key=lambda r: (r[0][2] - r[0][0]) * (r[0][3] - r[0][1]), reverse=True)
    return results


def refine_kps_2dfan4(bgr: np.ndarray, bbox: np.ndarray, coarse_kps: np.ndarray) -> np.ndarray:
    try:
        model_size = 256
        span = max(float(max(bbox[2] - bbox[0], bbox[3] - bbox[1])), 1.0)
        scale = 195.0 / span
        tx = (model_size - (bbox[0] + bbox[2]) * scale) * 0.5
        ty = (model_size - (bbox[1] + bbox[3]) * scale) * 0.5
        mat = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)
        crop = cv2.warpAffine(bgr, mat, (model_size, model_size), borderMode=cv2.BORDER_REPLICATE)
        inp = np.transpose(crop.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        lm68, hm = fan2d_sess.run(None, {"input": inp})
        score = float(np.interp(np.amax(hm, axis=(2, 3)).mean(), [0.0, 0.9], [0.0, 1.0]))
        if score < 0.5:
            return coarse_kps
        pts = lm68[0, :, :2] / 64.0 * 256.0
        inv = cv2.invertAffineTransform(mat)
        pts = cv2.transform(pts.reshape(1, -1, 2).astype(np.float32), inv).reshape(-1, 2)
        return np.array(
            [pts[36:42].mean(axis=0), pts[42:48].mean(axis=0), pts[30], pts[48], pts[54]],
            dtype=np.float32,
        )
    except Exception:
        return coarse_kps


def warp_face(bgr: np.ndarray, kps: np.ndarray, template: np.ndarray, out_size: int) -> Tuple[np.ndarray, np.ndarray]:
    mat, _ = cv2.estimateAffinePartial2D(kps, template, method=cv2.RANSAC, ransacReprojThreshold=100)
    crop = cv2.warpAffine(bgr, mat, (out_size, out_size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    return crop, mat


def create_static_box_mask(crop_size: int, face_mask_blur: float = 0.3) -> np.ndarray:
    blur_amount = int(crop_size * 0.5 * face_mask_blur)
    blur_area = max(blur_amount // 2, 1)
    box_mask = np.ones((crop_size, crop_size), dtype=np.float32)
    box_mask[:blur_area, :] = 0
    box_mask[-blur_area:, :] = 0
    box_mask[:, :blur_area] = 0
    box_mask[:, -blur_area:] = 0
    if blur_amount > 0:
        box_mask = cv2.GaussianBlur(box_mask, (0, 0), blur_amount * 0.25)
    return np.clip(box_mask, 0.0, 1.0)


def create_occlusion_mask(crop_bgr: np.ndarray, out_size: int) -> np.ndarray:
    inp = np.expand_dims(cv2.resize(crop_bgr, (256, 256)).astype(np.float32) / 255.0, axis=0)
    occ = xseg_sess.run(None, {"input": inp})[0][0, :, :, 0]
    occ = cv2.resize(np.clip(occ, 0.0, 1.0).astype(np.float32), (out_size, out_size))
    occ = (cv2.GaussianBlur(occ.clip(0.0, 1.0), (0, 0), 5).clip(0.5, 1.0) - 0.5) * 2.0
    return np.clip(occ, 0.0, 1.0)


def paste_back(
    target_bgr: np.ndarray, crop_bgr: np.ndarray, crop_mask: np.ndarray, affine_matrix: np.ndarray
) -> np.ndarray:
    h, w = target_bgr.shape[:2]
    inv = cv2.invertAffineTransform(affine_matrix)
    warped_crop = cv2.warpAffine(crop_bgr, inv, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    warped_mask = cv2.warpAffine(crop_mask, inv, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    warped_mask = np.clip(warped_mask, 0.0, 1.0)[..., None]
    out = warped_crop.astype(np.float32) * warped_mask + target_bgr.astype(np.float32) * (1.0 - warped_mask)
    return np.clip(out, 0, 255).astype(np.uint8)


def get_source_embedding(source_bgr: np.ndarray, model_name: str) -> np.ndarray:
    faces = detect_faces(source_bgr, score_thresh=0.35)
    if not faces:
        raise ValueError("Source ছবিতে কোনো মুখ পাওয়া যায়নি।")
    bb, kp, _ = faces[0]
    kp = refine_kps_2dfan4(source_bgr, bb, kp)
    crop, _ = warp_face(source_bgr, kp, ARCFACE_112_V2, 112)
    inp = (crop[:, :, ::-1].astype(np.float32) / 127.5) - 1.0
    inp = np.transpose(inp, (2, 0, 1))[None, ...]
    emb = arc_sess.run(None, {"input": inp})[0]
    emb_norm = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    if model_name == "hyperswap_1a_256":
        return emb_norm.astype(np.float32)
    latent = np.dot(emb_norm, EMAP)
    latent = latent / np.linalg.norm(latent, axis=1, keepdims=True)
    return latent.astype(np.float32)


def run_swapper(model_name: str, crop_bgr: np.ndarray, emb: np.ndarray) -> np.ndarray:
    sess = _swappers[model_name]
    if model_name == "hyperswap_1a_256":
        inp = (crop_bgr[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5
        inp = np.transpose(inp, (2, 0, 1))[None, ...]
        out = sess.run(None, {"source": emb, "target": inp})[0][0]
        out = np.clip((out.transpose(1, 2, 0) * 0.5) + 0.5, 0.0, 1.0)
        return (out[:, :, ::-1] * 255.0).round().astype(np.uint8)
    inp = np.transpose(crop_bgr[:, :, ::-1].astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
    out = sess.run(None, {"target": inp, "source": emb})[0][0]
    out = np.clip(out.transpose(1, 2, 0), 0.0, 1.0)
    return (out[:, :, ::-1] * 255.0).round().astype(np.uint8)


def run_enhancer(crop_bgr: np.ndarray, enhancer_name: str) -> np.ndarray:
    inp = (crop_bgr[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5
    inp = np.transpose(inp, (2, 0, 1))[None, ...]
    out = _enhancers[enhancer_name].run(None, {"input": inp})[0][0]
    out = np.clip(out, -1.0, 1.0)
    out = ((out + 1.0) * 0.5).transpose(1, 2, 0)
    return (out[:, :, ::-1] * 255.0).round().astype(np.uint8)


def swap_face_in_frame(
    target_bgr: np.ndarray,
    emb: np.ndarray,
    model_name: str = "hyperswap_1a_256",
    enhancer_name: str = "gpen_bfr_512",
    swap_all: bool = False,
    score_thresh: float = 0.45,
    mask_blur: float = 0.30,
    enhancer_blend: float = 0.65,
    use_occlusion: bool = True,
    temporal_state: Optional[dict] = None,
) -> Tuple[np.ndarray, int]:
    faces = detect_faces(target_bgr, score_thresh=score_thresh)
    if temporal_state is not None and not swap_all:
        if faces:
            bb, kp, sc = faces[0]
            kp = refine_kps_2dfan4(target_bgr, bb, kp)
            if temporal_state.get("kps") is not None:
                kp = 0.7 * kp + 0.3 * temporal_state["kps"]
            temporal_state["kps"] = kp
            temporal_state["miss"] = 0
            chosen = [(bb, kp, sc)]
        elif temporal_state.get("kps") is not None and temporal_state.get("miss", 0) < 2:
            temporal_state["miss"] = temporal_state.get("miss", 0) + 1
            chosen = [(None, temporal_state["kps"], 0.0)]
        else:
            temporal_state["kps"] = None
            return target_bgr, 0
    else:
        if not faces:
            return target_bgr, 0
        raw = faces if swap_all else faces[:1]
        chosen = [(bb, refine_kps_2dfan4(target_bgr, bb, kp), sc) for bb, kp, sc in raw]

    result = target_bgr.copy()
    for _, kps, _ in chosen:
        s_size = 256 if model_name == "hyperswap_1a_256" else 128
        s_tmpl = ARCFACE_128 * s_size
        crop_s, mat_s = warp_face(result, kps, s_tmpl, s_size)
        mask_s = create_static_box_mask(s_size, mask_blur)
        if use_occlusion:
            mask_s = np.minimum(mask_s, create_occlusion_mask(crop_s, s_size))
        swapped = run_swapper(model_name, crop_s, emb)
        result = paste_back(result, swapped, mask_s, mat_s)

        if enhancer_name != "none" and enhancer_blend > 0.0:
            if enhancer_name == "gpen_bfr_512":
                e_size, e_tmpl = 512, FFHQ_512
            else:
                e_size, e_tmpl = 256, ARCFACE_128 * 256.0
            crop_e, mat_e = warp_face(result, kps, e_tmpl, e_size)
            mask_e = create_static_box_mask(e_size, mask_blur)
            if use_occlusion:
                mask_e = np.minimum(mask_e, create_occlusion_mask(crop_e, e_size))
            enhanced = run_enhancer(crop_e, enhancer_name)
            pasted = paste_back(result, enhanced, mask_e, mat_e)
            result = cv2.addWeighted(pasted, enhancer_blend, result, 1.0 - enhancer_blend, 0.0)

    return result, len(chosen)


# ---------------- Saved Source Faces ---------------- #

def _safe_name(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", (name or "").strip()).strip("_")
    return s[:40] or f"face_{int(time.time())}"


def list_saved_faces() -> List[str]:
    names = []
    for f in sorted(os.listdir(SAVED_FACES_DIR)):
        if f.endswith(".png"):
            names.append(f[:-4])
    return names


def save_source_face(face_name: str, source_rgb: Optional[np.ndarray]):
    if source_rgb is None:
        return gr.update(choices=list_saved_faces()), "আগে একটি Source ছবি আপলোড করুন।"
    name = _safe_name(face_name)
    src_bgr = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2BGR)
    # Validate & pre-cache embeddings for both swappers!
    try:
        with _infer_lock:
            emb_hs = get_source_embedding(src_bgr, "hyperswap_1a_256")
            emb_in = get_source_embedding(src_bgr, "inswapper_128_fp16")
    except Exception as e:
        return gr.update(choices=list_saved_faces()), f"Error: {e}"
    img_path = os.path.join(SAVED_FACES_DIR, f"{name}.png")
    cv2.imwrite(img_path, src_bgr)
    np.save(os.path.join(SAVED_FACES_DIR, f"{name}_hyperswap_1a_256.npy"), emb_hs)
    np.save(os.path.join(SAVED_FACES_DIR, f"{name}_inswapper_128_fp16.npy"), emb_in)
    return gr.update(choices=list_saved_faces(), value=name), f"সেভ হয়েছে: '{name}' (বারবার আপলোড ছাড়াই ব্যবহার করতে পারবেন!)"


def delete_saved_face(name: str):
    if not name:
        return gr.update(choices=list_saved_faces()), "কোনো Saved Face সিলেক্ট করা হয়নি।"
    for suffix in (".png", "_hyperswap_1a_256.npy", "_inswapper_128_fp16.npy"):
        p = os.path.join(SAVED_FACES_DIR, name + suffix)
        if os.path.exists(p):
            os.remove(p)
    choices = list_saved_faces()
    return gr.update(choices=choices, value=choices[0] if choices else None), f"মুছে ফেলা হয়েছে: '{name}'"


def load_saved_embedding(name: str, model_name: str) -> np.ndarray:
    npy_path = os.path.join(SAVED_FACES_DIR, f"{name}_{model_name}.npy")
    if os.path.exists(npy_path):
        return np.load(npy_path).astype(np.float32)
    img_path = os.path.join(SAVED_FACES_DIR, f"{name}.png")
    if not os.path.exists(img_path):
        raise ValueError(f"Saved face '{name}' পাওয়া যায়নি।")
    bgr = cv2.imread(img_path)
    emb = get_source_embedding(bgr, model_name)
    np.save(npy_path, emb)
    return emb


# ---------------- Persistent Batch Queue ---------------- #

_queue_lock = threading.Lock()
_stop_current_flag = threading.Event()
_queue_wakeup = threading.Event()
_jobs: List[Dict[str, Any]] = []


def _load_queue() -> None:
    global _jobs
    if os.path.exists(QUEUE_FILE):
        try:
            with open(QUEUE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                for j in data:
                    if j.get("status") == "running":
                        j["status"] = "pending"
                        j["progress"] = "Re-queued after restart"
                _jobs = data
        except Exception:
            _jobs = []


def _save_queue() -> None:
    tmp = QUEUE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_jobs, f, ensure_ascii=False, indent=2)
    os.replace(tmp, QUEUE_FILE)


def _format_queue_table() -> List[List[str]]:
    with _queue_lock:
        rows = []
        for j in reversed(_jobs[-50:]):
            rows.append([
                j["id"],
                j["filename"],
                j["kind"],
                j["source_label"],
                f"{j['model_name']}+{j['enhancer_name']}",
                j["status"],
                j.get("progress", ""),
                j.get("elapsed", ""),
                j.get("output_path", ""),
            ])
        return rows


def _format_live_log() -> str:
    with _queue_lock:
        if not _jobs:
            return "এখনো কোনো জব শুরু হয়নি।"
        now = time.time()
        lines: List[str] = []
        for idx, j in enumerate(_jobs[-30:], start=1):
            kind_lbl = "Video" if j.get("kind") == "video" else "Image"
            status = j.get("status", "pending")
            name = j.get("filename", "")
            pct = int(j.get("pct", 0))
            if status == "running":
                started = j.get("started_at")
                sec = f"{max(0.0, now - started):.1f}s" if started else (j.get("elapsed") or "0.0s")
                lines.append(f"{idx}. {kind_lbl} processing {pct}% ({sec}) — {name}")
            elif status == "done":
                sec = j.get("elapsed") or "0.0s"
                lines.append(f"{idx}. {kind_lbl} done 100% ({sec}) — {name} ✅")
            elif status == "pending":
                lines.append(f"{idx}. {kind_lbl} waiting 0% (0.0s) — {name}")
            elif status == "cancelled":
                lines.append(f"{idx}. {kind_lbl} cancelled {pct}% — {name} ⏹")
            else:
                err = j.get("progress", "Error")
                lines.append(f"{idx}. {kind_lbl} failed ({err}) — {name} ❌")
        return "\n".join(lines)


def _run_job_worker(job: Dict[str, Any]) -> None:
    t0 = time.time()
    with _queue_lock:
        job["started_at"] = t0
        job["pct"] = 5
        job["progress"] = "5%"
        job["elapsed"] = "0.0s"
    job_id = job["id"]
    model_name = job["model_name"]
    enhancer_name = job["enhancer_name"]
    out_dir = get_output_dir(model_name, enhancer_name)
    ts = time.strftime("%Y%m%d_%H%M%S") + f"_{int((time.time() % 1) * 1000):03d}"

    with _infer_lock:
        if job.get("saved_face"):
            emb = load_saved_embedding(job["saved_face"], model_name)
        else:
            src_bgr = cv2.imread(job["source_path"])
            if src_bgr is None:
                raise ValueError("Source ছবি পড়া যায়নি।")
            emb = get_source_embedding(src_bgr, model_name)

        if job["kind"] == "image":
            with _queue_lock:
                job["pct"] = 25
                job["progress"] = "25%"
                job["elapsed"] = f"{time.time() - t0:.1f}s"
            tgt_bgr = cv2.imread(job["target_path"])
            if tgt_bgr is None:
                raise ValueError("Target ছবি পড়া যায়নি।")
            with _queue_lock:
                job["pct"] = 55
                job["progress"] = "55%"
                job["elapsed"] = f"{time.time() - t0:.1f}s"
            out_bgr, count = swap_face_in_frame(
                tgt_bgr, emb, model_name, enhancer_name,
                job["swap_all"], job["score_thresh"], job["mask_blur"],
                job["enhancer_blend"], job["use_occlusion"],
            )
            if count == 0:
                raise ValueError("Target ছবিতে কোনো মুখ ডিটেক্ট হয়নি।")
            with _queue_lock:
                job["pct"] = 90
                job["progress"] = "90%"
                job["elapsed"] = f"{time.time() - t0:.1f}s"
            out_path = os.path.join(out_dir, f"batch_{job_id}_{ts}.png")
            cv2.imwrite(out_path, out_bgr)
            with _queue_lock:
                job["status"] = "done"
                job["pct"] = 100
                job["progress"] = f"100% ({count} face)"
                job["elapsed"] = f"{time.time() - t0:.1f}s"
                job["output_path"] = out_path
                _save_queue()
            return

        # Video job
        cap = cv2.VideoCapture(job["target_path"])
        if not cap.isOpened():
            raise ValueError("ভিডিও ফাইল ওপেন করা যায়নি।")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        tmp_dir = tempfile.mkdtemp(prefix="batch_swap_")
        raw_mp4 = os.path.join(tmp_dir, "raw.mp4")
        final_mp4 = os.path.join(out_dir, f"batch_{job_id}_{ts}.mp4")
        writer = cv2.VideoWriter(raw_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        idx = 0
        swapped = 0
        temporal_state: dict = {}
        try:
            while True:
                if _stop_current_flag.is_set():
                    raise InterruptedError("Cancelled by user")
                ok, frame = cap.read()
                if not ok:
                    break
                out_frame, c = swap_face_in_frame(
                    frame, emb, model_name, enhancer_name,
                    job["swap_all"], job["score_thresh"], job["mask_blur"],
                    job["enhancer_blend"], job["use_occlusion"],
                    temporal_state=temporal_state,
                )
                if c > 0:
                    swapped += 1
                writer.write(out_frame)
                idx += 1
                if idx == 1 or idx % 2 == 0:
                    pct = min(94, int(94 * idx / total)) if total else min(94, idx)
                    with _queue_lock:
                        job["pct"] = pct
                        job["progress"] = f"{pct}% ({idx}/{total})" if total else f"Frame {idx}"
                        job["elapsed"] = f"{time.time() - t0:.1f}s"
        finally:
            cap.release()
            writer.release()

        with _queue_lock:
            job["pct"] = 96
            job["progress"] = "96% (encoding)"
            job["elapsed"] = f"{time.time() - t0:.1f}s"
        cmd = [
            "ffmpeg", "-y", "-i", raw_mp4, "-i", job["target_path"],
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-map", "0:v:0", "-map", "1:a?", "-c:a", "aac", "-shortest", final_mp4,
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if res.returncode != 0:
            shutil.copy2(raw_mp4, final_mp4)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        with _queue_lock:
            job["status"] = "done"
            job["pct"] = 100
            job["progress"] = f"100% ({swapped}/{idx}f)"
            job["elapsed"] = f"{time.time() - t0:.1f}s"
            job["output_path"] = final_mp4
            _save_queue()


def _queue_worker_loop() -> None:
    while True:
        job = None
        with _queue_lock:
            for j in _jobs:
                if j["status"] == "pending":
                    j["status"] = "running"
                    j["progress"] = "Starting..."
                    job = j
                    _save_queue()
                    break
        if job is None:
            _queue_wakeup.wait(timeout=2.0)
            _queue_wakeup.clear()
            continue
        _stop_current_flag.clear()
        try:
            _run_job_worker(job)
        except InterruptedError:
            with _queue_lock:
                job["status"] = "cancelled"
                job["progress"] = "Stopped"
                _save_queue()
        except Exception as e:
            with _queue_lock:
                job["status"] = "failed"
                job["progress"] = str(e)[:120]
                _save_queue()


_load_queue()
_worker = threading.Thread(target=_queue_worker_loop, daemon=True, name="batch-queue-worker")
_worker.start()


def _extract_filepaths(files: Optional[List[Any]]) -> List[str]:
    if not files:
        return []
    out: List[str] = []
    for fobj in files:
        fpath = fobj if isinstance(fobj, str) else getattr(fobj, "name", str(fobj))
        if fpath and os.path.exists(fpath):
            out.append(fpath)
    return out


def _list_done_outputs() -> List[Tuple[str, str]]:
    with _queue_lock:
        items: List[Tuple[str, str]] = []
        for j in reversed(_jobs):
            if j.get("status") == "done" and j.get("kind") == "image":
                p = j.get("output_path", "")
                if p and os.path.exists(p):
                    items.append((p, f"{j['id']} | {j['filename']}"))
                    if len(items) >= 24:
                        break
        return items


def _format_staged_list(paths: List[str]) -> str:
    if not paths:
        return "কোনো ফাইল যোগ করা হয়নি। একটি একটি করে ছবি বা ভিডিও আপলোড করুন।"
    lines = []
    for i, p in enumerate(paths, start=1):
        ext = os.path.splitext(p)[1].lower()
        kind = "Video" if ext in VIDEO_EXTS else "Image"
        lines.append(f"{i}. {kind} — {os.path.basename(p)}")
    return "\n".join(lines)


def _append_staged_targets(files: Optional[List[Any]], staged: Optional[List[str]]) -> Tuple[List[str], str, Any]:
    current = list(staged or [])
    new_paths = _extract_filepaths(files)
    if not new_paths:
        return current, _format_staged_list(current), gr.update()
    seen = set(current)
    for p in new_paths:
        if p not in seen:
            current.append(p)
            seen.add(p)
    print(f"[staged_targets] total={len(current)} added={len(new_paths)}", flush=True)
    return current, _format_staged_list(current), None


def _clear_staged_targets() -> Tuple[List[str], str, Any]:
    return [], _format_staged_list([]), None


def add_batch_to_queue(
    saved_face: Optional[str],
    upload_source_rgb: Optional[np.ndarray],
    target_files: Optional[List[Any]],
    cached_targets: Optional[List[str]],
    model_name: str,
    enhancer_name: str,
    swap_all: bool,
    score_thresh: float,
    mask_blur: float,
    enhancer_blend: float,
    use_occlusion: bool,
):
    resolved_targets = list(cached_targets or [])
    for p in _extract_filepaths(target_files):
        if p not in resolved_targets:
            resolved_targets.append(p)
    print(
        f"[add_batch_to_queue] saved_face={saved_face!r} has_upload_src={upload_source_rgb is not None} "
        f"resolved_count={len(resolved_targets)}",
        flush=True,
    )
    if not resolved_targets:
        return (
            _format_live_log(),
            _format_queue_table(),
            "Step 2-এ অন্তত ১টি Target ছবি বা ভিডিও আপলোড করুন।",
            gr.update(),
            cached_targets or [],
            _format_staged_list(cached_targets or []),
        )

    source_label = ""
    source_path = ""
    use_saved = None
    if upload_source_rgb is not None:
        # One-off shared source image saved once for the whole batch!
        src_id = uuid.uuid4().hex[:8]
        source_path = os.path.join(QUEUE_UPLOADS_DIR, f"src_{src_id}.png")
        cv2.imwrite(source_path, cv2.cvtColor(upload_source_rgb, cv2.COLOR_RGB2BGR))
        source_label = f"upload:{src_id}"
    elif saved_face:
        use_saved = saved_face
        source_label = saved_face
    else:
        return (
            _format_live_log(),
            _format_queue_table(),
            "Step 1-এ একটি Source ফেস সিলেক্ট করুন।",
            gr.update(),
            cached_targets or [],
            _format_staged_list(cached_targets or []),
        )

    added = 0
    with _queue_lock:
        for fpath in resolved_targets:
            ext = os.path.splitext(fpath)[1].lower()
            if ext in IMAGE_EXTS:
                kind = "image"
            elif ext in VIDEO_EXTS:
                kind = "video"
            else:
                continue
            jid = uuid.uuid4().hex[:6]
            orig_name = os.path.basename(fpath)
            dst = os.path.join(QUEUE_UPLOADS_DIR, f"{jid}_{orig_name}")
            shutil.copy2(fpath, dst)
            _jobs.append({
                "id": jid,
                "filename": orig_name,
                "kind": kind,
                "target_path": dst,
                "saved_face": use_saved,
                "source_path": source_path,
                "source_label": source_label,
                "model_name": model_name,
                "enhancer_name": enhancer_name,
                "swap_all": bool(swap_all),
                "score_thresh": float(score_thresh),
                "mask_blur": float(mask_blur),
                "enhancer_blend": float(enhancer_blend),
                "use_occlusion": bool(use_occlusion),
                "status": "pending",
                "pct": 0,
                "progress": "0%",
                "elapsed": "0.0s",
                "output_path": "",
            })
            added += 1
        _save_queue()

    if added == 0:
        return (
            _format_live_log(),
            _format_queue_table(),
            "কোনো ভ্যালিড ছবি বা ভিডিও পাওয়া যায়নি।",
            gr.update(),
            cached_targets or [],
            _format_staged_list(cached_targets or []),
        )
    _queue_wakeup.set()
    return (
        _format_live_log(),
        _format_queue_table(),
        f"✓ {added}টি ফাইল শুরু হয়েছে (Source: {source_label})",
        None,
        [],
        _format_staged_list([]),
    )


def retry_failed_jobs():
    count = 0
    with _queue_lock:
        for j in _jobs:
            if j["status"] in ("failed", "cancelled"):
                j["status"] = "pending"
                j["progress"] = "Re-queued"
                count += 1
        _save_queue()
    if count:
        _queue_wakeup.set()
    return _format_queue_table(), f"{count}টি জব আবার Queue-তে দেওয়া হয়েছে।"


def stop_current_job():
    _stop_current_flag.set()
    return _format_queue_table(), "বর্তমান জব থামানোর সিগন্যাল পাঠানো হয়েছে।"


def cancel_all_pending():
    count = 0
    with _queue_lock:
        for j in _jobs:
            if j["status"] == "pending":
                j["status"] = "cancelled"
                j["progress"] = "Cancelled"
                count += 1
        _save_queue()
    return _format_queue_table(), f"{count}টি পেন্ডিং জব বাতিল করা হয়েছে।"


def clear_finished_jobs():
    global _jobs
    with _queue_lock:
        _jobs = [j for j in _jobs if j["status"] in ("pending", "running")]
        _save_queue()
    return _format_queue_table(), "সম্পন্ন/বাতিল জবগুলো তালিকা থেকে পরিষ্কার করা হয়েছে।"


# ---------------- Single Image & Video Tabs ---------------- #

def process_image(
    source_rgb: Optional[np.ndarray],
    target_rgb: Optional[np.ndarray],
    model_name: str,
    enhancer_name: str,
    swap_all: bool,
    score_thresh: float,
    mask_blur: float,
    enhancer_blend: float,
    use_occlusion: bool,
):
    if source_rgb is None or target_rgb is None:
        return None, "Source এবং Target দুটি ছবিই আপলোড করুন।"
    t0 = time.time()
    src_bgr = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2BGR)
    tgt_bgr = cv2.cvtColor(target_rgb, cv2.COLOR_RGB2BGR)
    try:
        with _infer_lock:
            emb = get_source_embedding(src_bgr, model_name)
            out_bgr, count = swap_face_in_frame(
                tgt_bgr, emb, model_name, enhancer_name, swap_all,
                score_thresh, mask_blur, enhancer_blend, use_occlusion,
            )
    except Exception as e:
        return None, f"Error: {e}"
    if count == 0:
        return target_rgb, "Target ছবিতে কোনো মুখ ডিটেক্ট হয়নি।"
    out_dir = get_output_dir(model_name, enhancer_name)
    ts = time.strftime("%Y%m%d_%H%M%S") + f"_{int((time.time() % 1) * 1000):03d}"
    save_path = os.path.join(out_dir, f"image_{ts}.png")
    cv2.imwrite(save_path, out_bgr)
    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB), f"সফল! [{model_name}+{enhancer_name}] ({time.time() - t0:.2f}s)। সেভ: {save_path}"


def process_video(
    source_rgb: Optional[np.ndarray],
    video_path: Optional[str],
    model_name: str,
    enhancer_name: str,
    swap_all: bool,
    score_thresh: float,
    mask_blur: float,
    enhancer_blend: float,
    use_occlusion: bool,
    progress=gr.Progress(),
):
    if source_rgb is None or not video_path:
        return None, "Source ছবি এবং Target ভিডিও দুটিই আপলোড করুন।"
    t0 = time.time()
    src_bgr = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2BGR)
    with _infer_lock:
        try:
            emb = get_source_embedding(src_bgr, model_name)
        except Exception as e:
            return None, f"Error: {e}"

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None, "ভিডিও ফাইল ওপেন করা যায়নি।"

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        tmp_dir = tempfile.mkdtemp(prefix="faceswap_")
        raw_mp4 = os.path.join(tmp_dir, "raw.mp4")
        out_dir = get_output_dir(model_name, enhancer_name)
        ts = time.strftime("%Y%m%d_%H%M%S") + f"_{int((time.time() % 1) * 1000):03d}"
        final_mp4 = os.path.join(out_dir, f"video_{ts}.mp4")

        writer = cv2.VideoWriter(raw_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        idx = 0
        swapped_frames = 0
        temporal_state: dict = {}
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                out_frame, c = swap_face_in_frame(
                    frame, emb, model_name, enhancer_name, swap_all,
                    score_thresh, mask_blur, enhancer_blend, use_occlusion,
                    temporal_state=temporal_state,
                )
                if c > 0:
                    swapped_frames += 1
                writer.write(out_frame)
                idx += 1
                if total > 0 and idx % 2 == 0:
                    progress(idx / total, desc=f"Frame {idx}/{total}")
        finally:
            cap.release()
            writer.release()

        cmd = [
            "ffmpeg", "-y", "-i", raw_mp4, "-i", video_path,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-map", "0:v:0", "-map", "1:a?", "-c:a", "aac", "-shortest", final_mp4,
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if res.returncode != 0:
            shutil.copy2(raw_mp4, final_mp4)
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return final_mp4, f"সফল! [{model_name}+{enhancer_name}] {idx} ফ্রেমের {swapped_frames} ফ্রেম সোয়াপ ({time.time() - t0:.1f}s)। সেভ: {final_mp4}"


def list_saved_face_gallery() -> List[Tuple[str, str]]:
    items = []
    for name in list_saved_faces():
        p = os.path.join(SAVED_FACES_DIR, f"{name}.png")
        if os.path.exists(p):
            items.append((p, name))
    return items


def _pick_gallery_face(evt: gr.SelectData) -> Tuple[Optional[str], str]:
    items = list_saved_face_gallery()
    if evt.index is not None and 0 <= evt.index < len(items):
        name = items[evt.index][1]
        return name, f"Selected face: {name}"
    return None, "No face selected"


_CLEAN_CSS = """
.gradio-container {
    max-width: 960px !important;
    margin: auto !important;
    padding: 10px 12px !important;
    overflow-x: hidden !important;
}
footer { display: none !important; }
#live-log-box textarea {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace !important;
    font-size: 13px !important;
    line-height: 1.65 !important;
}
#staged-list-box textarea {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace !important;
    font-size: 13px !important;
    line-height: 1.55 !important;
}
@media (max-width: 768px) {
    .gradio-container { padding: 6px 8px !important; }
    button { min-height: 44px !important; font-size: 15px !important; }
    h2 { font-size: 1.25rem !important; margin: 4px 0 !important; }
    h3 { font-size: 1.02rem !important; margin: 8px 0 4px !important; }
    #live-log-box textarea, #staged-list-box textarea {
        font-size: 12.5px !important;
    }
    .grid-wrap { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }
}
"""

with gr.Blocks(title="FaceSwap Studio", theme=gr.themes.Soft(), css=_CLEAN_CSS) as demo:
    gr.Markdown("## FaceSwap Studio")
    selected_batch_face = gr.State(list_saved_faces()[0] if list_saved_faces() else None)
    selected_manage_face = gr.State(list_saved_faces()[0] if list_saved_faces() else None)
    uploaded_batch_targets = gr.State([])

    with gr.Tabs():
        # ---------- 1. BATCH QUEUE (Mobile-Friendly Step-by-Step) ----------
        with gr.Tab("Batch Queue"):
            gr.Markdown("### 1. Saved Source ফেস সিলেক্ট করুন")
            batch_face_gallery = gr.Gallery(
                value=list_saved_face_gallery(),
                columns=4,
                height=150,
                object_fit="cover",
                label="Saved Faces (ট্যাপ করে সিলেক্ট করুন)",
                allow_preview=False,
            )
            batch_selected_lbl = gr.Textbox(
                value=f"Selected: {list_saved_faces()[0]}" if list_saved_faces() else "No saved face yet",
                label="নির্বাচিত Source",
                interactive=False,
            )
            with gr.Accordion("অন্য নতুন Source ফেস (ঐচ্ছিক)", open=False):
                batch_src_upload = gr.Image(
                    type="numpy",
                    height=180,
                    label="One-time Source Face",
                )

            gr.Markdown("### 2. একে একে ছবি বা ভিডিও আপলোড করুন")
            batch_targets = gr.File(
                file_count="multiple",
                file_types=["image", "video"],
                height=150,
                label="ছবি/ভিডিও যোগ করুন (একাধিকবার আপলোড করলে তালিকায় যুক্ত হবে)",
            )
            staged_list_box = gr.Textbox(
                value=_format_staged_list([]),
                label="আপলোড করা তালিকা (Start চাপলে সবগুলো একে একে চলবে)",
                lines=4,
                max_lines=10,
                interactive=False,
                elem_id="staged-list-box",
            )
            with gr.Row():
                clear_staged_btn = gr.Button("Clear List", size="sm")
                add_queue_btn = gr.Button("🚀 Start", variant="primary", size="lg", scale=3)
            queue_msg = gr.Textbox(show_label=False, placeholder="Ready", interactive=False)

            gr.Markdown("### 3. Live Log")
            live_log_box = gr.Textbox(
                value=_format_live_log(),
                show_label=False,
                lines=6,
                max_lines=16,
                interactive=False,
                elem_id="live-log-box",
            )
            with gr.Row():
                refresh_btn = gr.Button("Refresh", size="sm")
                retry_btn = gr.Button("Retry", size="sm")
                stop_btn = gr.Button("Stop", size="sm")
                cancel_pending_btn = gr.Button("Cancel Pending", size="sm")
                clear_done_btn = gr.Button("Clear Done", size="sm")

            gr.Markdown("### Results")
            output_gallery = gr.Gallery(
                value=_list_done_outputs(),
                columns=3,
                height=300,
                object_fit="contain",
                label="Completed Outputs (ট্যাপ করে বড় দেখুন / ডাউনলোড করুন)",
            )

            with gr.Accordion("Detailed Queue Table", open=False):
                queue_table = gr.Dataframe(
                    headers=["ID", "File", "Type", "Source", "Model", "Status", "Progress", "Time", "Saved Path"],
                    value=_format_queue_table(),
                    interactive=False,
                    wrap=False,
                )

        # ---------- 2. QUICK IMAGE ----------
        with gr.Tab("Image"):
            with gr.Row():
                img_src = gr.Image(type="numpy", height=320, label="Source Face")
                img_tgt = gr.Image(type="numpy", height=320, label="Target Image")
                img_out = gr.Image(type="numpy", height=320, label="Result")
            img_btn = gr.Button("Swap Image", variant="primary", size="lg")
            img_status = gr.Textbox(show_label=False, placeholder="Ready", interactive=False)

        # ---------- 3. QUICK VIDEO ----------
        with gr.Tab("Video"):
            with gr.Row():
                vid_src = gr.Image(type="numpy", height=320, label="Source Face")
                vid_tgt = gr.Video(height=320, label="Target Video")
                vid_out = gr.Video(height=320, label="Result Video")
            vid_btn = gr.Button("Swap Video", variant="primary", size="lg")
            vid_status = gr.Textbox(show_label=False, placeholder="Ready", interactive=False)

        # ---------- 4. SAVED FACES ----------
        with gr.Tab("Saved Faces"):
            with gr.Row():
                with gr.Column(scale=1):
                    save_src_img = gr.Image(type="numpy", height=260, label="Upload Face to Save")
                    save_face_name = gr.Textbox(label="Name", placeholder="e.g. face1")
                    save_face_btn = gr.Button("Save Face", variant="primary")
                with gr.Column(scale=2):
                    manage_face_gallery = gr.Gallery(
                        value=list_saved_face_gallery(),
                        columns=4,
                        height=300,
                        object_fit="cover",
                        label="Saved Faces (click to select)",
                        allow_preview=False,
                    )
                    manage_selected_lbl = gr.Textbox(
                        value=f"Selected: {list_saved_faces()[0]}" if list_saved_faces() else "No saved faces yet",
                        show_label=False,
                        interactive=False,
                    )
                    del_face_btn = gr.Button("Delete Selected Face", variant="stop")
                    face_msg = gr.Textbox(show_label=False, placeholder="Upload once, click photo to reuse", interactive=False)

    # ---------- COLLAPSED SETTINGS ----------
    with gr.Accordion("Settings (Optional)", open=False):
        with gr.Row():
            model_name = gr.Dropdown(choices=SWAPPER_CHOICES, value="hyperswap_1a_256", label="Swap Model")
            enhancer_name = gr.Dropdown(choices=ENHANCER_CHOICES, value="gpen_bfr_512", label="Face Enhancer")
            enhancer_blend = gr.Slider(0.0, 1.0, value=0.65, step=0.05, label="Enhancer Blend")
        with gr.Row():
            use_occlusion = gr.Checkbox(label="Occlusion Mask (XSeg)", value=True)
            swap_all = gr.Checkbox(label="Swap all faces", value=False)
            score_thresh = gr.Slider(0.1, 0.9, value=0.45, step=0.05, label="Detection Score")
            mask_blur = gr.Slider(0.1, 0.8, value=0.30, step=0.05, label="Mask Blur")
        gr.Markdown("Outputs auto-save to `/root/output/{model}+{enhancer}/`")

    common_inputs = [
        model_name, enhancer_name, swap_all, score_thresh, mask_blur, enhancer_blend, use_occlusion
    ]

    # ---------- EVENTS ----------
    def _save_and_sync(name, img):
        _, msg = save_source_face(name, img)
        items = list_saved_face_gallery()
        picked = items[-1][1] if items else None
        lbl = f"Selected: {picked}" if picked else "No saved faces yet"
        return items, items, picked, picked, lbl, lbl, msg

    def _delete_and_sync(name):
        _, msg = delete_saved_face(name)
        items = list_saved_face_gallery()
        picked = items[0][1] if items else None
        lbl = f"Selected: {picked}" if picked else "No saved faces yet"
        return items, items, picked, picked, lbl, lbl, msg

    batch_face_gallery.select(_pick_gallery_face, outputs=[selected_batch_face, batch_selected_lbl])
    manage_face_gallery.select(_pick_gallery_face, outputs=[selected_manage_face, manage_selected_lbl])

    save_face_btn.click(
        _save_and_sync,
        inputs=[save_face_name, save_src_img],
        outputs=[batch_face_gallery, manage_face_gallery, selected_batch_face, selected_manage_face, batch_selected_lbl, manage_selected_lbl, face_msg],
    )
    del_face_btn.click(
        _delete_and_sync,
        inputs=[selected_manage_face],
        outputs=[batch_face_gallery, manage_face_gallery, selected_batch_face, selected_manage_face, batch_selected_lbl, manage_selected_lbl, face_msg],
    )

    def _refresh_queue_and_results():
        return _format_live_log(), _format_queue_table(), _list_done_outputs()

    batch_targets.upload(
        _append_staged_targets,
        inputs=[batch_targets, uploaded_batch_targets],
        outputs=[uploaded_batch_targets, staged_list_box, batch_targets],
    )
    clear_staged_btn.click(
        _clear_staged_targets,
        outputs=[uploaded_batch_targets, staged_list_box, batch_targets],
    )

    add_queue_btn.click(
        add_batch_to_queue,
        inputs=[selected_batch_face, batch_src_upload, batch_targets, uploaded_batch_targets] + common_inputs,
        outputs=[live_log_box, queue_table, queue_msg, batch_targets, uploaded_batch_targets, staged_list_box],
    )
    refresh_btn.click(_refresh_queue_and_results, outputs=[live_log_box, queue_table, output_gallery])
    retry_btn.click(retry_failed_jobs, outputs=[queue_table, queue_msg])
    stop_btn.click(stop_current_job, outputs=[queue_table, queue_msg])
    cancel_pending_btn.click(cancel_all_pending, outputs=[queue_table, queue_msg])
    clear_done_btn.click(clear_finished_jobs, outputs=[queue_table, queue_msg])

    timer = gr.Timer(2.0)
    timer.tick(_refresh_queue_and_results, outputs=[live_log_box, queue_table, output_gallery])

    img_btn.click(process_image, inputs=[img_src, img_tgt] + common_inputs, outputs=[img_out, img_status])
    vid_btn.click(process_video, inputs=[vid_src, vid_tgt] + common_inputs, outputs=[vid_out, vid_status])


if __name__ == "__main__":
    ui_user = os.environ.get("FF_UI_USER")
    ui_pass = os.environ.get("FF_UI_PASS")
    auth = (ui_user, ui_pass) if ui_user and ui_pass else None
    demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        auth=auth,
        auth_message="Authorized access only",
        allowed_paths=[OUTPUT_ROOT, SAVED_FACES_DIR],
    )
