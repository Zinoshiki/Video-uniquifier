#!/usr/bin/env python3
"""
api_server.py — FastAPI local server for Video & Photo Uniquifier web UI.
Serves the modern frontend and manages a job queue for background bulk processing.
"""

import sys
import uuid
import queue
import shutil
import threading
import tkinter as tk
from tkinter import filedialog
from pathlib import Path
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

# Insert parent path to ensure local imports work
sys.path.insert(0, str(Path(__file__).parent))

# Import existing backend modules without modifying them
try:
    from video_uniquifier import (
        MAX_ATTEMPTS, MAX_PLAN_ATTEMPTS, MAX_WORKERS, HAS_PIL, HAS_PDQ, PDQ_MIN_DISTANCE,
        probe, make_variant, apply_apple_pipeline, _plan_variant, _pdq_preview_frames,
        Gatekeeper, has_tool_signatures, _hamming, IPHONE_PROFILE,
    )
    import random as _random
except ImportError as e:
    print(f"❌ Error importing video_uniquifier: {e}")
    sys.exit(1)

try:
    from shared import DEPS_STATUS, ALL_CITY_DATA, check_metadata_ui, _filter_cities
except ImportError as e:
    print(f"Error importing shared backend helpers: {e}")
    sys.exit(1)

# Import the new photo uniquifier backend
try:
    from photo_uniquifier import photo_batch, check_photo_metadata
except ImportError as e:
    print(f"❌ Error importing photo_uniquifier: {e}")
    photo_batch = None
    check_photo_metadata = None

# ═════════════════════════════════════════════════════════════════════════════
#  QUEUE & STATE MANAGEMENT
# ═════════════════════════════════════════════════════════════════════════════

JOB_QUEUE: queue.Queue = queue.Queue()
JOBS: Dict[str, Dict[str, Any]] = {}
CURRENT_RUNNING_JOB_ID = None

# Clean and recreate temporary upload folder
TEMP_DIR = Path(__file__).parent / "temp_uploads"
if TEMP_DIR.exists():
    try:
        shutil.rmtree(TEMP_DIR)
    except Exception:
        pass
TEMP_DIR.mkdir(parents=True, exist_ok=True)

# Initialize FastAPI App
app = FastAPI(title="Video & Photo Uniquifier API")

# Add CORS support
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ═════════════════════════════════════════════════════════════════════════════
#  PYDANTIC SCHEMAS
# ═════════════════════════════════════════════════════════════════════════════

class QueueAddRequest(BaseModel):
    input_files: List[str]
    count: int
    out_dir: str
    prefix: str
    selected_cities: List[str]
    enable_speed: bool
    enable_flip: bool = False
    type: str = "video"  # "video" or "photo"

class CheckMetadataRequest(BaseModel):
    file_path: str

# ═════════════════════════════════════════════════════════════════════════════
#  TKINTER HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def open_folder_dialog() -> str:
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    folder = filedialog.askdirectory(title="Choisir le dossier de sortie")
    root.destroy()
    return folder

def open_files_dialog() -> List[str]:
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    files = filedialog.askopenfilenames(
        title="Choisir les fichiers sources",
        filetypes=[("Tous les fichiers compatibles", "*.mp4 *.mov *.avi *.mkv *.jpg *.jpeg *.png *.heic"), ("Fichiers vidéo", "*.mp4 *.mov *.avi *.mkv"), ("Fichiers image", "*.jpg *.jpeg *.png *.heic"), ("Tous les fichiers", "*.*")]
    )
    root.destroy()
    return list(files) if files else []

# ═════════════════════════════════════════════════════════════════════════════
#  SINGLE JOB PROCESSING WORKER
# ═════════════════════════════════════════════════════════════════════════════

def run_single_job(job_id: str):
    job = JOBS[job_id]
    job_type = job.get("type", "video")
    
    src = Path(job["input_file"])
    out_dir = Path(job["out_dir"])
    count = job["count"]
    prefix = job["prefix"]
    selected_cities = job["selected_cities"]
    enable_flip = job["enable_flip"]
    
    cities = _filter_cities(selected_cities)
    count = max(1, int(count))

    def log(msg):
        job["logs"].append(msg)

    if not src.exists():
        raise FileNotFoundError(f"Fichier source introuvable : {src}")

    # 🎥 VIDEO PROCESSING
    if job_type == "video":
        enable_speed = job["enable_speed"]
        pad = len(str(count))
        
        log(f"🚀 Début du traitement vidéo pour : {src.name}")
        log(f"  • Dossier cible : {out_dir.resolve()}")
        log(f"  • Préfixe : {prefix}")
        log(f"  • Variantes demandées : {count}")
        log(f"  • Modèle simulé : {IPHONE_PROFILE['model']} (iOS {IPHONE_PROFILE['ios_version']})")

        try:
            src_info = probe(src)
        except Exception as e:
            raise RuntimeError(f"Erreur ffprobe sur la source : {e}")

        out_dir.mkdir(parents=True, exist_ok=True)

        gk = Gatekeeper(source_path=src)
        ok_count = 0
        failed_slots = []
        tool_found = False
        done_lock = threading.Lock()
        done_count = [0]

        def _do_slot(slot):
            if job["status"] == "cancelled":
                return False, False
                
            dst_fin = out_dir / f"{prefix}_{slot:0{pad}d}.mov"
            rng = _random.Random()
            encodes = 0

            for attempt in range(1, MAX_PLAN_ATTEMPTS + 1):
                if job["status"] == "cancelled":
                    return False, False
                    
                # 1) Cheap planning + PDQ check
                params = _plan_variant(rng, src_info, enable_speed, enable_flip)
                prev   = _pdq_preview_frames(src, params, src_info)
                ok, _  = gk.reserve_pdq(prev, slot)
                if not ok:
                    continue

                # 2) Encode variant
                encodes += 1
                dst_tmp = out_dir / f".tmp_{job_id}_{slot:05d}_a{attempt}.mov"
                try:
                    make_variant(src, dst_tmp, enable_speed, src_info, params=params)
                except Exception:
                    gk.release_pdq(slot)
                    dst_tmp.unlink(missing_ok=True)
                    if encodes >= MAX_ATTEMPTS: break
                    continue

                passed, _ = gk.check_binary(dst_tmp, slot)
                if not passed:
                    gk.release_pdq(slot)
                    dst_tmp.unlink(missing_ok=True)
                    if encodes >= MAX_ATTEMPTS: break
                    continue

                try:
                    apply_apple_pipeline(
                        dst_tmp,
                        src_info["duration"], src_info["fps"], cities,
                    )
                except Exception:
                    gk.release_pdq(slot)
                    dst_tmp.unlink(missing_ok=True)
                    if encodes >= MAX_ATTEMPTS: break
                    continue

                tf = has_tool_signatures(dst_tmp)
                dst_tmp.rename(dst_fin)
                return True, tf

            return False, False

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(_do_slot, slot): slot for slot in range(1, count + 1)}

            for future in as_completed(futures):
                slot = futures[future]
                accepted, tf = future.result()

                with done_lock:
                    done_count[0] += 1
                    job["progress"] = done_count[0] / count
                    
                    if job["status"] == "cancelled":
                        for s in range(1, count + 1):
                            gk.release_pdq(s)
                        log("⚠️ Tâche vidéo annulée.")
                        raise RuntimeError("Tâche annulée par l'utilisateur.")

                    if accepted:
                        ok_count += 1
                        log(f"  ✅ Variante {done_count[0]}/{count} créée")
                        if tf:
                            tool_found = True
                    else:
                        failed_slots.append(slot)
                        log(f"  ❌ Variante {done_count[0]}/{count} refusée après {MAX_ATTEMPTS} tentatives")

        ok_icon = "✅" if ok_count == count else "⚠️ "

        rep = gk.pdq_report()
        if rep["enabled"]:
            thr = rep["threshold"]
            if rep["min_pair"] is not None:
                mp = rep["min_pair"]
                ic = "✅" if mp >= thr else "⚠️"
                phash_line = (f"{ic} PDQ — variantes distinctes (Hamming min = {mp}, requis ≥ {thr})")
            else:
                phash_line = f"✅ PDQ — actif (seuil {thr})"
            if rep["min_vs_source"] is not None:
                phash_line += f"  ·  vs source min = {rep['min_vs_source']}"
        elif HAS_PIL and len(gk._dhashes) >= 2:
            hashes = [dh for _, dh in gk._dhashes]
            min_d = min(
                _hamming(hashes[i], hashes[j])
                for i in range(len(hashes))
                for j in range(i + 1, min(i + 20, len(hashes)))
            )
            phash_line = f"⚠️ dHash fallback — Hamming min = {min_d} (installez pdqhash)"
        else:
            phash_line = "⚪ Hash perceptuel — désactivé"

        sig_line = ("⚠️ Signatures d'outils détectées !" if tool_found
                    else "✅ Aucune signature d'outils détectée")

        log(f" {ok_icon} {ok_count} / {count} variantes acceptées")
        log(f"   • {phash_line}")
        log(f"   • {sig_line}")
        
        if failed_slots:
            log(f"   • Emplacements échoués : {failed_slots}")
            
        summary_report = [
            "═" * 56,
            f" TÂCHE TERMINÉE : {ok_count} / {count} variantes vidéo générées !",
            f" Modèle : {IPHONE_PROFILE['model']} · iOS {IPHONE_PROFILE['ios_version']} · HEVC hvc1",
            f" Destination : {out_dir.resolve()}",
            "═" * 56,
        ]
        job["report"] = "\n".join(summary_report)

    # 📸 PHOTO PROCESSING
    elif job_type == "photo":
        log(f"🚀 Début du traitement photo pour : {src.name}")
        log(f"  • Dossier cible : {out_dir.resolve()}")
        log(f"  • Préfixe : {prefix}")
        log(f"  • Variantes demandées : {count}")
        log(f"  • Modèle simulé : iPhone 17 (iOS 26.5)")

        if not photo_batch:
            raise RuntimeError("Le module photo_uniquifier.py est introuvable ou n'a pas pu être chargé.")

        def progress_callback(done, total):
            job["progress"] = done / total

        def log_callback(msg):
            job["logs"].append(f"  {msg}")

        def cancel_callback():
            return job["status"] == "cancelled"

        # Execute photo batch (handles multithreading and gatekeeping internally)
        result = photo_batch(
            src_str=str(src),
            out_dir=str(out_dir),
            count=count,
            prefix=prefix,
            cities=cities,
            enable_flip=enable_flip,
            start_index=1,
            progress_cb=progress_callback,
            log_cb=log_callback,
            should_cancel=cancel_callback
        )

        if job["status"] == "cancelled":
            log("⚠️ Tâche photo annulée.")
            raise RuntimeError("Tâche annulée par l'utilisateur.")

        pdq = result.get("pdq", {})
        phash_line = "⚪ Hash perceptuel — désactivé"
        if pdq.get("enabled"):
            thr = pdq["threshold"]
            if pdq["min_pair"] is not None:
                mp = pdq["min_pair"]
                ic = "✅" if mp >= thr else "⚠️"
                phash_line = f"{ic} PDQ — variantes distinctes (Hamming min = {mp}, requis ≥ {thr})"
            else:
                phash_line = f"✅ PDQ — actif (seuil {thr})"
            if pdq["min_vs_source"] is not None:
                phash_line += f"  ·  vs source min = {pdq['min_vs_source']}"

        summary_report = [
            "═" * 56,
            f" TÂCHE TERMINÉE : {result['accepted']} / {result['total']} photos générées avec succès !",
            f" Modèle : iPhone 17 · iOS 26.5 · JPEG 24MP",
            f" Unicité : {phash_line}",
            f" Destination : {out_dir.resolve()}",
            "═" * 56,
        ]
        job["report"] = "\n".join(summary_report)

# ═════════════════════════════════════════════════════════════════════════════
#  QUEUE WORKER THREAD LOOP
# ═════════════════════════════════════════════════════════════════════════════

def queue_worker_loop():
    global CURRENT_RUNNING_JOB_ID
    while True:
        job_id = JOB_QUEUE.get()
        job = JOBS.get(job_id)
        
        # Skip job if it was removed or cancelled while in queue
        if not job or job["status"] == "cancelled":
            JOB_QUEUE.task_done()
            continue
            
        CURRENT_RUNNING_JOB_ID = job_id
        job["status"] = "running"
        job["progress"] = 0.0
        
        try:
            run_single_job(job_id)
            if job["status"] == "running":
                job["status"] = "completed"
        except Exception as e:
            if job["status"] != "cancelled":
                job["status"] = "failed"
                job["error"] = str(e)
                job["logs"].append(f"❌ ERREUR TÂCHE : {e}")
        finally:
            CURRENT_RUNNING_JOB_ID = None
            JOB_QUEUE.task_done()

# Start background queue thread
worker_thread = threading.Thread(target=queue_worker_loop, daemon=True)
worker_thread.start()

# ═════════════════════════════════════════════════════════════════════════════
#  API ROUTES
# ═════════════════════════════════════════════════════════════════════════════

@app.get("/api/config")
def get_config():
    """Returns the system check info, city lists and defaults."""
    cities = [c["name"] for c in ALL_CITY_DATA]
    return {
        "dependencies_status": DEPS_STATUS,
        "cities": cities,
        "default_out_dir": str(Path("variants").resolve())
    }

@app.post("/api/browse-folder")
def browse_folder():
    """Opens a native system directory picker."""
    folder = open_folder_dialog()
    return {"folder": folder}

@app.post("/api/browse-files")
def browse_files():
    """Opens a native system file picker (multiple select)."""
    files = open_files_dialog()
    return {"files": files}

@app.post("/api/upload")
async def upload_files(files: List[UploadFile] = File(...)):
    """Handles browser drag-and-drop file uploads into a temp folder."""
    saved_paths = []
    for file in files:
        suffix = Path(file.filename).suffix
        safe_name = f"{uuid.uuid4().hex}{suffix}"
        target_path = TEMP_DIR / safe_name
        
        with target_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        saved_paths.append(str(target_path.resolve()))
        
    return {"paths": saved_paths}

@app.post("/api/queue/add")
def add_to_queue(req: QueueAddRequest):
    """Adds files to the background processing queue. Creates a job per file."""
    added_jobs = []
    for file_path in req.input_files:
        job_id = str(uuid.uuid4().hex)
        filename = Path(file_path).name
        
        # If multiple files are added in bulk, suffix the prefix with the stem of the file to keep them distinct
        if len(req.input_files) > 1:
            file_stem = Path(file_path).stem
            safe_prefix = f"{req.prefix}_{file_stem}"
        else:
            safe_prefix = req.prefix
            
        job_info = {
            "id": job_id,
            "type": req.type,
            "input_file": file_path,
            "filename": filename,
            "count": req.count,
            "out_dir": req.out_dir,
            "prefix": safe_prefix,
            "selected_cities": req.selected_cities,
            "enable_speed": req.enable_speed,
            "enable_flip": req.enable_flip,
            "status": "queued",
            "progress": 0.0,
            "logs": [f"📥 Tâche ({req.type}) ajoutée à la file d'attente."],
            "report": "",
            "error": ""
        }
        
        JOBS[job_id] = job_info
        JOB_QUEUE.put(job_id)
        added_jobs.append(job_info)
        
    return {"jobs": added_jobs}

@app.get("/api/queue/jobs")
def get_jobs_list():
    """Returns the list of all jobs in the queue with their current status."""
    return list(JOBS.values())

@app.post("/api/queue/job/{job_id}/cancel")
def cancel_job(job_id: str):
    """Cancels or removes a job from the queue."""
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Tâche introuvable.")
    
    job = JOBS[job_id]
    if job["status"] == "queued":
        job["status"] = "cancelled"
        job["logs"].append("❌ Tâche annulée dans la file d'attente.")
    elif job["status"] == "running":
        job["status"] = "cancelled"
        job["logs"].append("⚠️ Annulation en cours...")
    return {"status": "ok"}

@app.post("/api/queue/clear")
def clear_completed_jobs():
    """Removes completed and failed jobs from the status dashboard."""
    global JOBS
    JOBS = {jid: j for jid, j in JOBS.items() if j["status"] in ("queued", "running")}
    return {"status": "ok"}

@app.post("/api/check-metadata")
def check_metadata(req: CheckMetadataRequest):
    """Inspects a video or photo and returns EXIF/Quicktime/Authenticity report."""
    p = Path(req.file_path)
    if not p.exists():
        raise HTTPException(status_code=404, detail="Fichier à inspecter introuvable.")
    
    try:
        suffix = p.suffix.lower()
        if suffix in (".mp4", ".mov", ".avi", ".mkv"):
            report = check_metadata_ui(str(p))
        else:
            if not check_photo_metadata:
                raise RuntimeError("Le module photo_uniquifier.py n'est pas chargé.")
            report = check_photo_metadata(str(p))
        return {"report": report}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Mount Frontend static files at root
# Note: This is defined last so it doesn't mask /api/* routes
frontend_dir = Path(__file__).parent / "frontend"
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
else:
    @app.get("/")
    def no_frontend():
        return HTMLResponse("<h1>Folder 'frontend' not found! Please create it.</h1>")

# ═════════════════════════════════════════════════════════════════════════════
#  MAIN ENTRY
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    # Start the local web server (video + photo UI) on port 7861
    uvicorn.run(app, host="127.0.0.1", port=7861)
