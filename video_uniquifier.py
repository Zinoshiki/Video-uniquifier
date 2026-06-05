#!/usr/bin/env python3
"""
video_uniquifier.py — Full-spectrum fingerprint destroyer + Apple iPhone pipeline.

Every output .mov file is:
  • Visually / aurally unique  (micro-trim, zoom, pan, gamma, sat, hue, grain, EQ…)
  • Binary unique              (CRF, GOP, H.265 profile variation)
  • Metadata-clean             (zero ffmpeg / lavf / tool signatures)
  • Apple-authentic            (HEVC hvc1, mebx orientation track, mebx sensor
                                track with realistic gyro/accel at 100 Hz,
                                static mdta tags, ftyp→wide→mdat→moov atom order)
  • Per-variant randomised     (iPhone model, iOS, GPS city pool, random date,
                                unique QuickTimeUUID, consistent EXIF exposure)

Requirements
  Python  >= 3.9
  ffmpeg  >= 5.0  compiled with libx265   https://www.gyan.dev/ffmpeg/builds/
  exiftool >= 12                           https://exiftool.org/
  (optional) pip install tqdm Pillow

Usage
  python video_uniquifier.py reel.mp4 -n 200 -o variants -p account
  python video_uniquifier.py reel.mp4 -n 200 --speed --cities cities.json
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ── optional deps ─────────────────────────────────────────────────────────────
try:
    from tqdm import tqdm as _tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

try:
    from PIL import Image as _PILImage
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

# PDQ (Meta's production image perceptual hash — 256-bit DCT). Used as the
# real uniqueness gate instead of a toy 64-bit dHash. For video we sample
# several frames and treat the per-frame PDQ set as a TMK+PDQF approximation.
try:
    import numpy as _np
    import pdqhash as _pdqhash
    HAS_PDQ = True
except ImportError:
    HAS_PDQ = False

# ═════════════════════════════════════════════════════════════════════════════
#  CONSTANTS
# ═════════════════════════════════════════════════════════════════════════════

PHASH_MIN_DISTANCE = 4
MAX_ATTEMPTS       = 6     # encode+validate retries per slot before giving up
                          # (authoritative PDQ is computed on the final file)
MAX_PLAN_ATTEMPTS  = MAX_ATTEMPTS   # back-compat alias for api_server.py's loop
MAX_WORKERS        = min(4, max(1, (os.cpu_count() or 4) // 2))

# PDQ uniqueness policy (calibrated against Meta's published spec).
#   Meta high-confidence match  : Hamming <= 30
#   Meta tightened (farm-detect): Hamming <= 24 or 20
# We require variants to sit ABOVE the match threshold from each other so the
# "same image on K accounts" clustering signal never fires. PDQ retains only
# LOW-frequency DCT, so grain/sharpness barely move it — crop/zoom/gamma do.
PDQ_MIN_DISTANCE   = 31          # strictly above Meta's 30-bit match cutoff
PDQ_SAMPLE_FRAMES  = 4           # frames sampled per video (TMK+PDQF proxy)

# Strings that betray non-Apple encoding tools
_TOOL_SIGNATURES = ("lavf", "libavformat", "libav", "exiftool", "mp4box", "gpac", "handbrake")

# ── GPU encoder auto-detection (runs once at import) ──────────────────────────

def _detect_hevc_encoder() -> str:
    """Return the fastest available HEVC encoder on this machine."""
    enc_list = subprocess.run(["ffmpeg", "-encoders"], capture_output=True, text=True).stdout
    for enc, test_args in [
        ("hevc_nvenc", ["-c:v", "hevc_nvenc", "-preset", "p4"]),
        ("hevc_amf",   ["-c:v", "hevc_amf",   "-quality", "balanced"]),
    ]:
        if enc not in enc_list:
            continue
        try:
            probe = subprocess.run(
                ["ffmpeg", "-f", "lavfi", "-i", "nullsrc=s=128x128:d=0.1",
                 *test_args, "-f", "null", "-"],
                capture_output=True, timeout=8,
            )
            if probe.returncode == 0:
                return enc
        except Exception:
            continue
    return "libx265"

_HEVC_ENCODER = _detect_hevc_encoder()

# Locked device profile — calibrated against a real iPhone 17 reference file.
# Real iPhones encode the lens info as STRINGS only at the video-track level
# (NOT as numeric EXIF in moov/meta). ISO/exposure/aperture_value/etc. that
# we used to inject DO NOT exist in real iPhone .mov files — injecting them
# would actually make the file LESS authentic, not more.
IPHONE_PROFILE = {
    "model":            "iPhone 17",
    "ios_version":      "26.5",
    "lens":             "iPhone 17 back camera 5.96mm f/1.6",
    "lens_irisfnumber": "F1.60",   # exact string format real iPhone writes
    "focal_35mm":       27,         # written as string "27" not int
}

# ═════════════════════════════════════════════════════════════════════════════
#  PROGRESS BAR
# ═════════════════════════════════════════════════════════════════════════════

class _SimpleBar:
    _W = 36
    def __init__(self, total):
        self.total = total; self.current = 0
    def _draw(self, note=""):
        pct = self.current / max(1, self.total)
        filled = int(self._W * pct)
        bar = "█" * filled + "░" * (self._W - filled)
        sys.stdout.write(f"\r  [{bar}] {self.current}/{self.total}  {note:<44}")
        sys.stdout.flush()
    def update(self, note=""): self.current += 1; self._draw(note)
    def write(self, msg): sys.stdout.write(f"\n  {msg}"); sys.stdout.flush()
    def close(self): sys.stdout.write("\n"); sys.stdout.flush()

def _make_bar(total):
    if HAS_TQDM:
        return _tqdm(total=total, unit="variant", ncols=90,
                     bar_format="  {l_bar}{bar}| {n}/{total} [{elapsed}<{remaining}, {rate_fmt}]")
    return _SimpleBar(total)

def _bar_update(bar, note=""):
    if HAS_TQDM: bar.set_postfix_str(note, refresh=True); bar.update(1)
    else: bar.update(note)

def _bar_write(bar, msg):
    if HAS_TQDM: bar.write(f"  {msg}")
    else: bar.write(msg)

# ═════════════════════════════════════════════════════════════════════════════
#  DEPENDENCY CHECK
# ═════════════════════════════════════════════════════════════════════════════

def check_deps():
    missing = []
    for exe in ("ffmpeg", "ffprobe", "exiftool"):
        if shutil.which(exe) is None:
            missing.append(exe)
    if missing:
        for m in missing:
            if m in ("ffmpeg", "ffprobe"):
                print(f"  ERROR: '{m}' not found → https://www.gyan.dev/ffmpeg/builds/")
            elif m == "exiftool":
                print(f"  ERROR: 'exiftool' not found → https://exiftool.org/")
        sys.exit(1)

    # Verify libx265 is compiled in
    result = subprocess.run(["ffmpeg", "-encoders"], capture_output=True, text=True)
    if "libx265" not in result.stdout:
        sys.exit("  ERROR: ffmpeg was not compiled with libx265.\n"
                 "  Download the 'full' build from https://www.gyan.dev/ffmpeg/builds/")

    hints = []
    if not HAS_TQDM: hints.append("tqdm")
    if not HAS_PIL:  hints.append("Pillow")
    if not HAS_PDQ:  hints.append("pdqhash numpy")
    if hints:
        print(f"  TIP: pip install {' '.join(hints)}  (progress bar / PDQ uniqueness)")
    if not HAS_PDQ:
        print("  WARN: pdqhash not installed — falling back to weak 64-bit dHash.\n"
              "        Install pdqhash for Meta-grade PDQ uniqueness validation.")

# ═════════════════════════════════════════════════════════════════════════════
#  PROBE
# ═════════════════════════════════════════════════════════════════════════════

def probe(path: Path) -> dict:
    raw = subprocess.run(
        ["ffprobe","-v","error","-show_streams","-show_format","-of","json",str(path)],
        capture_output=True, text=True, check=True).stdout
    data    = json.loads(raw)
    streams = data["streams"]
    fmt     = data.get("format", {})
    video   = next((s for s in streams if s["codec_type"] == "video"), None)
    if not video:
        raise ValueError(f"No video stream in {path}")
    vbr = int(video.get("bit_rate") or fmt.get("bit_rate") or 0)
    dur = float(fmt.get("duration") or video.get("duration") or 0)
    fps_raw = video.get("r_frame_rate","30/1")
    try:
        n,d = fps_raw.split("/"); fps = int(round(int(n)/max(int(d),1)))
    except Exception: fps = 30
    return {"width":int(video["width"]),"height":int(video["height"]),
            "has_audio":any(s["codec_type"]=="audio" for s in streams),
            "vbr_bps":vbr,"duration":dur,"fps":fps}

# ═════════════════════════════════════════════════════════════════════════════
#  FILE HASHES
# ═════════════════════════════════════════════════════════════════════════════

def file_hashes(path: Path) -> dict:
    sha = hashlib.sha256(); md5 = hashlib.md5()
    with open(path,"rb") as fh:
        for chunk in iter(lambda: fh.read(1<<20), b""):
            sha.update(chunk); md5.update(chunk)
    return {"sha256":sha.hexdigest(),"md5":md5.hexdigest()}

# ═════════════════════════════════════════════════════════════════════════════
#  PERCEPTUAL HASH  (dHash — Pillow only)
# ═════════════════════════════════════════════════════════════════════════════

def _extract_first_frame(path: Path):
    raw = subprocess.run(
        ["ffmpeg","-i",str(path),"-vframes","1","-f","image2pipe","-vcodec","png","pipe:1"],
        capture_output=True).stdout
    if not raw: raise RuntimeError("No frame output")
    return _PILImage.open(io.BytesIO(raw))

def _dhash(image, size=8) -> int:
    gray = image.convert("L").resize((size+1,size))
    px = list(gray.getdata())
    return int("".join("1" if px[r*(size+1)+c]>px[r*(size+1)+c+1] else "0"
                       for r in range(size) for c in range(size)),2)

def _hamming(h1:int,h2:int)->int: return bin(h1^h2).count("1")

# ═════════════════════════════════════════════════════════════════════════════
#  PDQ PERCEPTUAL HASH  (Meta production hash — pdqhash + multi-frame for video)
# ═════════════════════════════════════════════════════════════════════════════

def _extract_frames_pil(path: Path, n: int):
    """Extract n evenly-spaced frames as PIL images in a single ffmpeg call.
    Pre-scales to 512px (PDQ tent-downscales to 64 internally anyway)."""
    dur = 0.0
    try:
        dur = float(subprocess.run(
            ["ffprobe","-v","error","-show_entries","format=duration",
             "-of","default=nw=1:nk=1", str(path)],
            capture_output=True, text=True).stdout.strip() or 0.0)
    except Exception:
        dur = 0.0
    fps_expr = f"{n}/{dur:.4f}" if dur > 0 else "1"
    tmpdir = Path(tempfile.mkdtemp(prefix="pdqf_"))
    try:
        subprocess.run(
            ["ffmpeg","-i",str(path),
             "-vf", f"fps={fps_expr},scale=512:512:force_original_aspect_ratio=decrease",
             "-frames:v", str(n), "-y", str(tmpdir / "f_%02d.png")],
            capture_output=True)
        frames = []
        for p in sorted(tmpdir.glob("f_*.png")):
            try:
                frames.append(_PILImage.open(io.BytesIO(p.read_bytes())).convert("RGB"))
            except Exception:
                pass
        return frames
    finally:
        for p in tmpdir.glob("*"):
            p.unlink(missing_ok=True)
        try: tmpdir.rmdir()
        except Exception: pass

def _compute_pdq_frames(path: Path, n: int = PDQ_SAMPLE_FRAMES):
    """Return a list of (hash_bits ndarray uint8[256], quality) per sampled frame.
    Empty list if PDQ unavailable or extraction failed."""
    if not HAS_PDQ:
        return []
    out = []
    for img in _extract_frames_pil(path, n):
        try:
            bits, quality = _pdqhash.compute(_np.array(img))
            out.append((_np.asarray(bits, dtype=_np.uint8), float(quality)))
        except Exception:
            pass
    return out

def _pdq_distance(a, b) -> int:
    """Hamming distance between two PDQ bit-arrays (0/1 ndarray length 256)."""
    return int(_np.count_nonzero(a != b))

def _pdq_min_distance(frames_a, frames_b) -> int:
    """Conservative video-level PDQ distance: the MINIMUM Hamming distance over
    frame-aligned PDQ hashes. If any aligned frame pair is closer than the
    threshold, the two videos risk clustering, so we gate on the worst case."""
    if not frames_a or not frames_b:
        return 256
    k = min(len(frames_a), len(frames_b))
    return min(_pdq_distance(frames_a[i][0], frames_b[i][0]) for i in range(k))

def _pdq_preview_frames(src, params=None, src_info=None, n: int = PDQ_SAMPLE_FRAMES):
    """Back-compat stub for api_server.py's preview-flow. The preview-PDQ
    fast-path was removed (preview↔final drift caused clustering risk); the
    authoritative gate is now Gatekeeper.validate() on the final encoded file
    (reached via the check_binary shim). Returns None so reserve_pdq becomes a
    no-op pass-through."""
    return None

# ═════════════════════════════════════════════════════════════════════════════
#  TOOL-SIGNATURE CHECKER
# ═════════════════════════════════════════════════════════════════════════════

def _all_tag_values(path: Path) -> list:
    raw = subprocess.run(
        ["ffprobe","-v","error","-show_format","-show_streams","-of","json",str(path)],
        capture_output=True,text=True,check=True).stdout
    data = json.loads(raw)
    vals = []
    for tag_dict in [data.get("format",{}).get("tags",{})] + \
                    [s.get("tags",{}) for s in data.get("streams",[])]:
        vals.extend(str(v).lower() for v in tag_dict.values())
    return vals

def has_tool_signatures(path: Path) -> bool:
    return any(kw in v for v in _all_tag_values(path) for kw in _TOOL_SIGNATURES)

def strip_tool_signatures(path: Path) -> None:
    """Remux-copy with full metadata wipe + bitexact to remove all tool tags."""
    tmp = path.with_suffix(".striptmp" + path.suffix)
    cmd = ["ffmpeg","-i",str(path),"-c","copy",
           "-map_metadata","-1","-map_chapters","-1",
           "-fflags","+bitexact","-y",str(tmp)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"strip pass failed: {result.stderr[-600:]}")
    tmp.replace(path)

# ═════════════════════════════════════════════════════════════════════════════
#  GATEKEEPER
# ═════════════════════════════════════════════════════════════════════════════

class Gatekeeper:
    """Validates uniqueness and cleanliness of each variant before acceptance.

    Uniqueness is enforced on three independent layers:
      • SHA-256 / MD5  — exact binary duplicate guard
      • PDQ (256-bit)  — Meta's *production* perceptual hash; variants must be
                         > PDQ_MIN_DISTANCE Hamming bits apart so the platform's
                         "same image on K accounts" clustering never fires.
                         Multi-frame sampling approximates Meta's TMK+PDQF video
                         hash. Falls back to a 64-bit dHash if pdqhash is absent.
    Optionally measures (informationally) each variant's PDQ distance from the
    source — large distance vs source needs visible edits, so it is logged, not
    gated.
    """
    def __init__(self, source_path: Optional[Path] = None):
        self._sha256s: set = set()
        self._md5s:    set = set()
        self._dhashes: list = []          # fallback layer
        self._pdq_lists: list = []        # [(slot, [(bits,quality),...])]
        self._lock = threading.Lock()
        self._min_pair_pdq = 256          # smallest inter-variant PDQ seen
        self._src_pdq = []
        if source_path is not None and HAS_PDQ:
            try:
                self._src_pdq = _compute_pdq_frames(Path(source_path))
            except Exception:
                self._src_pdq = []

    def validate(self, path: Path, slot: int) -> tuple:
        if not path.exists() or path.stat().st_size == 0:
            return False, "file missing or empty"

        h = file_hashes(path)

        # Perceptual hashing outside the lock (subprocess-heavy / slow).
        pdq_frames = _compute_pdq_frames(path) if HAS_PDQ else []
        dh = None
        if not pdq_frames and HAS_PIL:
            try:
                frame = _extract_first_frame(path); dh = _dhash(frame)
            except Exception: pass

        # Strip signatures outside lock (runs subprocesses — slow)
        if has_tool_signatures(path):
            strip_tool_signatures(path)
            if has_tool_signatures(path):
                return False, "tool signatures persist after strip"
            h = file_hashes(path)

        with self._lock:
            if h["sha256"] in self._sha256s: return False, "SHA-256 collision"
            if h["md5"]    in self._md5s:    return False, "MD5 collision"

            if pdq_frames:
                for prev_slot, prev_frames in self._pdq_lists:
                    dist = _pdq_min_distance(pdq_frames, prev_frames)
                    if dist < PDQ_MIN_DISTANCE:
                        return False, (f"PDQ too close to slot {prev_slot} "
                                       f"(Hamming={dist} < {PDQ_MIN_DISTANCE})")
            elif HAS_PIL and dh is not None:
                for prev_slot, prev_dh in self._dhashes:
                    if _hamming(dh, prev_dh) < PHASH_MIN_DISTANCE:
                        return False, f"pHash too similar to slot {prev_slot}"

            # Accept — record fingerprints
            self._sha256s.add(h["sha256"]); self._md5s.add(h["md5"])
            if pdq_frames:
                for _, pf in self._pdq_lists:
                    d = _pdq_min_distance(pdq_frames, pf)
                    if d < self._min_pair_pdq:
                        self._min_pair_pdq = d
                self._pdq_lists.append((slot, pdq_frames))
            elif dh is not None:
                self._dhashes.append((slot, dh))
        return True, "ok"

    # ── Back-compat shims (api_server.py preview-flow) routed to the CORRECT
    #    exact-final-PDQ gate. reserve_pdq is a no-op pass; the authoritative
    #    check happens in check_binary == validate (exact PDQ on the encoded
    #    file + SHA/MD5 + signatures). This keeps the older orchestrator code
    #    working while avoiding the preview-PDQ drift that caused clustering. ──
    def reserve_pdq(self, pdq_frames, slot: int) -> tuple:
        return True, "deferred"

    def release_pdq(self, slot: int) -> None:
        return None

    def check_binary(self, path: Path, slot: int) -> tuple:
        return self.validate(path, slot)

    def pdq_report(self) -> dict:
        """Summary of PDQ margins for the safety report."""
        with self._lock:
            n = len(self._pdq_lists)
            src_dists = []
            if self._src_pdq:
                src_dists = [_pdq_min_distance(pf, self._src_pdq)
                             for _, pf in self._pdq_lists]
            return {
                "enabled": HAS_PDQ and n > 0,
                "count": n,
                "min_pair": self._min_pair_pdq if n >= 2 else None,
                "min_vs_source": min(src_dists) if src_dists else None,
                "threshold": PDQ_MIN_DISTANCE,
            }

# ═════════════════════════════════════════════════════════════════════════════
#  ISO BMFF ATOM BUILDERS  (Apple QuickTime spec)
# ═════════════════════════════════════════════════════════════════════════════

def _atom(fourcc: str, payload: bytes) -> bytes:
    return struct.pack(">I", 8+len(payload)) + fourcc.encode("ascii") + payload

def _fullbox(fourcc: str, version: int, flags: int, payload: bytes) -> bytes:
    hdr = struct.pack(">B", version) + struct.pack(">I", flags & 0xFFFFFF)[1:]
    return _atom(fourcc, hdr + payload)

def _enc_i8(v):  return struct.pack(">b", v)
def _enc_i16(v): return struct.pack(">h", v)
def _enc_f32(v): return struct.pack(">f", v)
def _enc_f64(v): return struct.pack(">d", v)
def _enc_rect_f32(x,y,w,h): return struct.pack(">ffff", x,y,w,h)

DTYP_UTF8     = 1
DTYP_FLOAT32  = 23
DTYP_FLOAT64  = 24
DTYP_INT8     = 65
DTYP_INT16    = 66
DTYP_INT32    = 67
DTYP_RECT_F32 = 72
DTYP_UINT8    = 75
DTYP_UINT16   = 76
DTYP_UINT32   = 77

# ═════════════════════════════════════════════════════════════════════════════
#  MEBX KEY DECLARATIONS
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class _MKey:
    local_id: int
    namespace: str
    key: str
    data_type: int
    locale: bytes = b"\x00\x00\x00\x00"

@dataclass
class _MSample:
    duration: int
    entries: List[Tuple[int,bytes]]
    def to_bytes(self) -> bytes:
        out = b""
        for lid, payload in self.entries:
            out += struct.pack(">II", 8+len(payload), lid) + payload
        return out

def _standard_keys() -> List[_MKey]:
    return [
        _MKey(1,"mdta","com.apple.quicktime.video-orientation",      DTYP_INT16),
        _MKey(2,"mdta","com.apple.quicktime.live-photo.auto",         DTYP_INT8),
        _MKey(3,"mdta","com.apple.quicktime.detected-face",           DTYP_UTF8),
        _MKey(4,"mdta","com.apple.quicktime.detected-face.bounds",    DTYP_RECT_F32),
        _MKey(5,"mdta","com.apple.quicktime.full-frame-rate-playback-intent", DTYP_INT8),
    ]

def _sensor_keys() -> List[_MKey]:
    return [
        _MKey(1,"mdta","com.apple.quicktime.core-motion.accelerometer", DTYP_RECT_F32),
        _MKey(2,"mdta","com.apple.quicktime.core-motion.gyro",          DTYP_RECT_F32),
    ]

def _build_mebx_sample_entry(keys: List[_MKey]) -> bytes:
    header = b"\x00"*6 + struct.pack(">H",1)
    sub = b""
    for k in keys:
        fcc  = struct.pack(">I", k.local_id)
        keyd = _atom("keyd", k.namespace.encode("ascii") + k.key.encode("utf-8"))
        dtyp = _atom("dtyp", b"\x00\x00\x00\x00" + k.locale + struct.pack(">I",k.data_type))
        inner = keyd + dtyp
        sub  += struct.pack(">I",8+len(inner)) + fcc + inner
    btrt = _atom("btrt", struct.pack(">III",0,0,0))
    return _atom("mebx", header + sub + btrt)

# ═════════════════════════════════════════════════════════════════════════════
#  STANDARD MEBX SAMPLES  (orientation, ~1 Hz)
# ═════════════════════════════════════════════════════════════════════════════

def _build_standard_mebx_samples(duration_s: float, timescale: int,
                                  orientation: int = 1) -> Tuple[bytes,List[int]]:
    payload = b""; durs = []
    s0 = _MSample(timescale, [(1,_enc_i16(orientation)),(5,_enc_i8(0))])
    payload += s0.to_bytes(); durs.append(timescale)
    for _ in range(max(0, int(duration_s)-1)):
        s = _MSample(timescale, [(1,_enc_i16(orientation))])
        payload += s.to_bytes(); durs.append(timescale)
    return payload, durs

# ═════════════════════════════════════════════════════════════════════════════
#  SENSOR TRACK SAMPLES  (gyroscope + accelerometer, 100 Hz, physically plausible)
# ═════════════════════════════════════════════════════════════════════════════

def _build_sensor_samples(duration_s: float, timescale: int,
                           rng: random.Random) -> Tuple[bytes,List[int]]:
    """
    Generate realistic hand-held iPhone Pro gyro + accelerometer data at 100 Hz.

    The model:
      Accelerometer — gravity component (≈9.81 m/s² in -Y for landscape) plus
                      correlated low-frequency hand-shake noise (1–3 Hz).
      Gyroscope    — near-zero angular velocity with small correlated drift
                     representing natural wrist micro-movements.

    Noise is generated with a first-order IIR filter (exponential smoothing)
    which produces the 1/f-like spectrum found in real inertial sensors.
    The 4th float in each RECT_F32 sample is the vector magnitude,
    matching Apple's Core Motion metadata convention.
    """
    sample_hz   = 100
    unit_dur    = timescale // sample_hz           # 6 units at timescale=600
    n           = max(1, int(duration_s * sample_hz))

    def _smooth(base, std, n, alpha):
        vals, v = [], base
        for _ in range(n):
            v = alpha * v + (1-alpha) * rng.gauss(base, std)
            vals.append(v)
        return vals

    # Landscape hold: gravity mainly in -Y
    ax = _smooth( 0.00, 0.10, n, 0.97)
    ay = _smooth(-9.81, 0.15, n, 0.97)
    az = _smooth( 0.20, 0.08, n, 0.98)

    # Gyroscope: micro-rotation, all axes near zero
    gx = _smooth(0.0, 0.018, n, 0.94)
    gy = _smooth(0.0, 0.018, n, 0.94)
    gz = _smooth(0.0, 0.009, n, 0.96)

    payload = b""; durs = []
    for i in range(n):
        amag = math.sqrt(ax[i]**2 + ay[i]**2 + az[i]**2)
        gmag = math.sqrt(gx[i]**2 + gy[i]**2 + gz[i]**2)
        s = _MSample(unit_dur, [
            (1, _enc_rect_f32(ax[i], ay[i], az[i], amag)),
            (2, _enc_rect_f32(gx[i], gy[i], gz[i], gmag)),
        ])
        payload += s.to_bytes()
        durs.append(unit_dur)
    return payload, durs

# ═════════════════════════════════════════════════════════════════════════════
#  STATIC METADATA  (exiftool — writes to moov/meta with mdta handler)
# ═════════════════════════════════════════════════════════════════════════════

def _random_creation_date(rng: random.Random) -> datetime:
    """Random date within the past 90 days, between 08:00 and 20:00, ms ≠ 000."""
    days_ago = rng.randint(1, 90)
    hour     = rng.randint(8, 20)
    minute   = rng.randint(0, 59)
    second   = rng.randint(0, 59)
    ms       = rng.randint(10, 999)   # never .000 (suspicious)
    base = datetime.now(timezone.utc) - timedelta(days=days_ago)
    return base.replace(hour=hour, minute=minute, second=second,
                        microsecond=ms * 1000).astimezone()

def _pick_iphone_profile(rng: random.Random) -> dict:
    return IPHONE_PROFILE.copy()

def _pick_city_gps(cities: list, rng: random.Random):
    """Pick a city + ±80 m jitter. Returns (ISO6709 string, accuracy string).
    Calibrated to EXACT real iPhone format (verified against iPhone 17 ref):
      - Latitude:  ±DD.dddd  (2 integer digits, zero-padded)
      - Longitude: ±DDD.dddd (3 integer digits, zero-padded)
      - Altitude:  ±A[A...].aaa (signed, 3 decimals, no integer padding)
      - Accuracy:  string with 6 decimals (e.g., "9.291446")
    """
    if not cities: return None, None
    city = rng.choice(cities)
    lat  = city["lat"] + rng.uniform(-0.00072, 0.00072)
    lon  = city["lon"] + rng.uniform(-0.00072, 0.00072)
    alt  = city.get("alt", 50) + rng.uniform(-3.0, 3.0)
    acc_h = f"{rng.uniform(4.0, 15.0):.6f}"
    sign_lat = "+" if lat >= 0 else "-"
    sign_lon = "+" if lon >= 0 else "-"
    iso6709 = (f"{sign_lat}{abs(lat):07.4f}"      # ±DD.dddd  (7 chars)
               f"{sign_lon}{abs(lon):08.4f}"      # ±DDD.dddd (8 chars)
               f"{alt:+.3f}/")                    # ±A.aaa with sign
    return iso6709, acc_h

def _write_static_metadata(path: Path, profile: dict, creation_dt: datetime,
                            gps: Optional[str], acc_h) -> None:
    """Write ONLY track/mvhd/tkhd/mdhd timestamps via exiftool. ALL QuickTime
    Keys (Make, Model, Software, GPS, FFR, CreationDate) are binary-injected
    in apply_apple_pipeline so we control their EXACT order and data types
    (matching real iPhone reference byte-for-byte)."""
    utc_date = creation_dt.astimezone(timezone.utc).strftime("%Y:%m:%d %H:%M:%S")
    args = [
        f"-QuickTime:CreateDate={utc_date}",
        f"-QuickTime:ModifyDate={utc_date}",
        f"-TrackCreateDate={utc_date}",
        f"-TrackModifyDate={utc_date}",
        f"-MediaCreateDate={utc_date}",
        f"-MediaModifyDate={utc_date}",
    ]
    cmd = ["exiftool", "-overwrite_original",
           "-api", "LargeFileSupport=1",
           *args, str(path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"exiftool failed: {result.stderr[-600:]}")

    # Belt-and-suspenders: strip any XMP block (carries XMPToolkit signature).
    subprocess.run(
        ["exiftool", "-overwrite_original", "-api", "LargeFileSupport=1",
         "-XMP:all=", str(path)],
        capture_output=True, text=True,
    )

# ═════════════════════════════════════════════════════════════════════════════
#  ISO BMFF ATOM PARSER  (for mebx injection and atom reordering)
# ═════════════════════════════════════════════════════════════════════════════

def _parse_atoms(path: Path) -> List[Tuple[str,int,int]]:
    atoms = []; size_total = path.stat().st_size
    with open(path,"rb") as f:
        off = 0
        while off < size_total:
            f.seek(off); hdr = f.read(8)
            if len(hdr) < 8: break
            sz  = struct.unpack(">I",hdr[:4])[0]
            fcc = hdr[4:8].decode("ascii",errors="replace")
            if sz == 1:
                ext = f.read(8)
                if len(ext) < 8: break
                sz = struct.unpack(">Q",ext)[0]
            elif sz == 0:
                sz = size_total - off
            atoms.append((fcc, off, sz)); off += sz
    return atoms

def _read_atom_data(path: Path, off: int, sz: int) -> bytes:
    with open(path,"rb") as f: f.seek(off); return f.read(sz)

def _find_atom(atoms, fcc):
    for fc,o,s in atoms:
        if fc==fcc: return o,s
    return -1,0

_CONTAINERS = frozenset({"moov","trak","mdia","minf","stbl","edts",
                          "udta","meta","ilst","mvex","dinf"})

def _find_child(buf, start, end, fcc):
    # Use off+8<=end (not off<end-8) so an 8-byte header-only atom sitting
    # exactly at the boundary (e.g. an empty ilst) is still found.
    off = start
    while off + 8 <= end:
        sz = struct.unpack(">I",buf[off:off+4])[0]
        if buf[off+4:off+8].decode("ascii","replace") == fcc: return off
        if sz < 8: break
        off += sz
    return -1

def _find_descendant(buf, start, end, fcc):
    off = start
    while off + 8 <= end:
        sz = struct.unpack(">I",buf[off:off+4])[0]
        fc = buf[off+4:off+8].decode("ascii","replace")
        if fc == fcc: return off
        if fc in _CONTAINERS and sz>8:
            skip = 4 if fc=="meta" else 0
            r = _find_descendant(buf, off+8+skip, off+sz, fcc)
            if r>=0: return r
        if sz<8: break
        off += sz
    return -1

# ─── atom reordering: ftyp → wide → mdat → moov ───────────────────────────

def _walk_patch(buf, start, end, delta):
    off = start
    while off < end-8:
        sz  = struct.unpack(">I",buf[off:off+4])[0]
        fcc = bytes(buf[off+4:off+8]).decode("ascii","replace")
        ps  = off+8
        if sz==1: sz=struct.unpack(">Q",buf[off+8:off+16])[0]; ps=off+16
        elif sz==0: sz=end-off
        if sz<8: break
        if fcc=="stco":
            cnt = struct.unpack(">I",buf[ps+4:ps+8])[0]; ts=ps+8
            for i in range(cnt):
                p=ts+i*4; old=struct.unpack(">I",buf[p:p+4])[0]
                struct.pack_into(">I",buf,p,(old+delta)&0xFFFFFFFF)
        elif fcc=="co64":
            cnt = struct.unpack(">I",buf[ps+4:ps+8])[0]; ts=ps+8
            for i in range(cnt):
                p=ts+i*8; old=struct.unpack(">Q",buf[p:p+8])[0]
                struct.pack_into(">Q",buf,p,old+delta)
        elif fcc in _CONTAINERS:
            skip=4 if fcc=="meta" else 0
            _walk_patch(buf,ps+skip,off+sz,delta)
        off += sz

def _reorder_atoms(src: Path, dst: Path) -> None:
    """Rewrite container in Apple's canonical order: ftyp → wide → mdat → moov.
    Also normalizes ftyp to Apple-canonical form:
      major_brand='qt  ', minor_version=0x200, compatible_brands=['qt  ']
    (ffmpeg sometimes adds extra brands like 'isom', 'iso2' which iPhones never write).
    """
    atoms = _parse_atoms(src)
    ftyp_o,ftyp_s = _find_atom(atoms,"ftyp")
    mdat_o,mdat_s = _find_atom(atoms,"mdat")
    moov_o,moov_s = _find_atom(atoms,"moov")
    if ftyp_o<0 or mdat_o<0 or moov_o<0:
        raise RuntimeError(f"Missing atoms: {[a[0] for a in atoms]}")

    # Apple-canonical ftyp (20 bytes): major='qt  ', minor=0x00000000, compat=['qt  ']
    # Calibrated against real iPhone 17 file — minor_version is ZERO, not 0x200.
    ftyp_data = (struct.pack(">I", 20) + b"ftyp" + b"qt  " +
                 struct.pack(">I", 0) + b"qt  ")

    mdat_data = _read_atom_data(src,mdat_o,mdat_s)
    moov_data = bytearray(_read_atom_data(src,moov_o,moov_s))

    wide = struct.pack(">I",8) + b"wide"
    new_mdat_off = len(ftyp_data) + len(wide)
    delta = new_mdat_off - mdat_o

    if delta != 0:
        _walk_patch(moov_data, 8, len(moov_data), delta)

    with open(dst,"wb") as f:
        f.write(ftyp_data); f.write(wide)
        f.write(mdat_data); f.write(bytes(moov_data))

# ─── mebx track injection (pure Python — zero tool signatures) ──────────────

def _movie_header_info(moov: bytes) -> Tuple[int,int]:
    off = _find_child(moov,8,len(moov),"mvhd")
    if off<0: return 600,0
    v = moov[off+8]
    if v==0:
        ts=struct.unpack(">I",moov[off+20:off+24])[0]
        du=struct.unpack(">I",moov[off+24:off+28])[0]
    else:
        ts=struct.unpack(">I",moov[off+28:off+32])[0]
        du=struct.unpack(">Q",moov[off+32:off+40])[0]
    return ts,du

def _first_video_track_id(moov: bytes) -> int:
    off=8; end=len(moov)
    while off<end-8:
        sz=struct.unpack(">I",moov[off:off+4])[0]
        if moov[off+4:off+8].decode("ascii","replace")=="trak":
            h=_find_descendant(moov,off+8,off+sz,"hdlr")
            if h>=0 and moov[h+16:h+20]==b"vide":
                t=_find_descendant(moov,off+8,off+sz,"tkhd")
                if t>=0:
                    v=moov[t+8]
                    return struct.unpack(">I",moov[t+(20 if v==0 else 28):t+(24 if v==0 else 32)])[0]
        if sz<8: break
        off+=sz
    return 1

def _next_track_id(moov: bytes) -> int:
    off=_find_child(moov,8,len(moov),"mvhd")
    if off<0: return 100
    sz=struct.unpack(">I",moov[off:off+4])[0]
    return struct.unpack(">I",moov[off+sz-4:off+sz])[0]

def _compress_stts(durs):
    if not durs: return []
    entries=[]; cd=durs[0]; cc=1
    for d in durs[1:]:
        if d==cd: cc+=1
        else: entries.append((cc,cd)); cd=d; cc=1
    entries.append((cc,cd)); return entries

def _sample_sizes(payload, n):
    if n==0: return []
    if len(payload)%n==0: return [len(payload)//n]*n
    if n>=2:
        fs=19; os_=(len(payload)-fs)//(n-1)
        if fs+os_*(n-1)==len(payload): return [fs]+[os_]*(n-1)
    base=len(payload)//n; sizes=[base]*n; sizes[0]+=len(payload)-base*n
    return sizes

def _build_mebx_trak(track_id,media_ts,media_dur,movie_dur,
                     video_tid,keys,sample_durs,sample_szs,chunk_off):
    tkhd_payload = (
        b"\x00\x00\x00\x07"
        + struct.pack(">I",0)+struct.pack(">I",0)
        + struct.pack(">I",track_id)+b"\x00\x00\x00\x00"
        + struct.pack(">I",movie_dur)+b"\x00"*8
        + struct.pack(">hh",0,0)+struct.pack(">h",0)+b"\x00\x00"
        + struct.pack(">9I",0x00010000,0,0,0,0x00010000,0,0,0,0x40000000)
        + struct.pack(">II",0,0))
    tkhd = _atom("tkhd",tkhd_payload)
    # edts/elst — Apple always writes this for mebx tracks (1 entry, full duration)
    elst = _fullbox("elst", 0, 0, struct.pack(">I", 1) +
                    struct.pack(">III", movie_dur, 0, 0x00010000))
    edts = _atom("edts", elst)
    tref = _atom("tref",_atom("cdsc",struct.pack(">I",video_tid)))
    mdhd_payload = (b"\x00\x00\x00\x00"
        + struct.pack(">I",0)+struct.pack(">I",0)
        + struct.pack(">I",media_ts)+struct.pack(">I",media_dur)
        + b"\x55\xc4"+b"\x00\x00")
    mdhd = _atom("mdhd",mdhd_payload)
    # Apple-format hdlr: mhlr/meta/appl, flags=0x01, Pascal "Core Media Metadata"
    hdlr = _build_apple_hdlr(b"meta", "Core Media Metadata", flags=1)
    # Apple uses gmhd (Generic Media Header) for mebx tracks, not nmhd
    gmin_inner = (b"\x00\x00\x00\x00"          # version + flags
                  + struct.pack(">H", 64)       # graphics_mode = ditherCopy (0x40)
                  + b"\x80\x00\x80\x00\x80\x00" # opcolor (32768 × 3)
                  + struct.pack(">H", 0)        # balance
                  + b"\x00\x00")                # reserved
    gmin = struct.pack(">I", 8 + len(gmin_inner)) + b"gmin" + gmin_inner
    gmhd = struct.pack(">I", 8 + len(gmin)) + b"gmhd" + gmin
    # Apple dhlr inside minf, between gmhd and dinf
    dhlr = _build_apple_hdlr(b"alis", "Core Media Data Handler",
                              flags=0, component_type=b"dhlr")
    url  = _fullbox("url ",0,1,b"")
    dref = _fullbox("dref",0,0,struct.pack(">I",1)+url)
    dinf = _atom("dinf",dref)
    stsd = _fullbox("stsd",0,0,struct.pack(">I",1)+_build_mebx_sample_entry(keys))
    stts_p=struct.pack(">I",len(_compress_stts(sample_durs)))
    for c,d in _compress_stts(sample_durs): stts_p+=struct.pack(">II",c,d)
    stts = _fullbox("stts",0,0,stts_p)
    stsc = _fullbox("stsc",0,0,struct.pack(">I",1)+struct.pack(">III",1,len(sample_durs),1))
    stsz_p = struct.pack(">II",0,len(sample_szs))
    for s in sample_szs: stsz_p+=struct.pack(">I",s)
    stsz = _fullbox("stsz",0,0,stsz_p)
    stco = _fullbox("stco",0,0,struct.pack(">I",1)+struct.pack(">I",chunk_off))
    stbl = _atom("stbl",stsd+stts+stsc+stsz+stco)
    minf = _atom("minf",gmhd+dhlr+dinf+stbl)
    mdia = _atom("mdia",mdhd+hdlr+minf)
    return _atom("trak",tkhd+tref+mdia)

def _add_trak_to_moov(moov, new_trak, new_next_tid):
    last=8; off=8; end=len(moov)
    while off<end-8:
        sz=struct.unpack(">I",moov[off:off+4])[0]
        if moov[off+4:off+8].decode("ascii","replace")=="trak": last=off+sz
        if sz<8: break
        off+=sz
    payload = bytearray(moov[8:last]+new_trak+moov[last:])
    mh=_find_child(bytes(payload),0,len(payload),"mvhd")
    if mh>=0:
        mhsz=struct.unpack(">I",payload[mh:mh+4])[0]
        struct.pack_into(">I",payload,mh+mhsz-4,new_next_tid)
    return _atom("moov",bytes(payload))

def _patch_trak_stco(moov, target_tid, chunk_off):
    buf=bytearray(moov); off=8; end=len(buf)
    while off<end-8:
        sz=struct.unpack(">I",buf[off:off+4])[0]
        if bytes(buf[off+4:off+8]).decode("ascii","replace")=="trak":
            th=_find_descendant(bytes(buf),off+8,off+sz,"tkhd")
            if th>=0:
                v=buf[th+8]
                tid=struct.unpack(">I",buf[th+(20 if v==0 else 28):th+(24 if v==0 else 32)])[0]
                if tid==target_tid:
                    sc=_find_descendant(bytes(buf),off+8,off+sz,"stco")
                    if sc>=0: struct.pack_into(">I",buf,sc+16,chunk_off)
                    break
        if sz<8: break
        off+=sz
    return bytes(buf)

def _inject_mebx_track(video_path: Path, payload: bytes, durs: List[int],
                        timescale: int, keys: List[_MKey]) -> None:
    """Inject a mebx track into an existing MOV/MP4 — pure Python, no tool tags."""
    atoms   = _parse_atoms(video_path)
    ftyp_o,ftyp_s = _find_atom(atoms,"ftyp")
    mdat_o,mdat_s = _find_atom(atoms,"mdat")
    moov_o,moov_s = _find_atom(atoms,"moov")
    if mdat_o<0 or moov_o<0: raise RuntimeError("mdat or moov not found")

    ftyp_data = _read_atom_data(video_path,ftyp_o,ftyp_s)
    mdat_data = _read_atom_data(video_path,mdat_o,mdat_s)
    moov_data = _read_atom_data(video_path,moov_o,moov_s)

    movie_ts,_  = _movie_header_info(moov_data)
    video_tid   = _first_video_track_id(moov_data)
    next_tid    = _next_track_id(moov_data)

    total_mebx_dur = sum(durs)
    movie_dur_mebx = int(total_mebx_dur * movie_ts / timescale)

    old_mdat_payload = mdat_data[8:]
    mebx_chunk_in_mdat = 8 + len(old_mdat_payload)
    new_mdat = _atom("mdat", old_mdat_payload + payload)

    # Output layout: ftyp | new_mdat | new_moov  (no wide or free gap atoms)
    # ffmpeg writes ftyp|wide(8)|mdat, so mdat_o = ftyp_s + 8 typically.
    # We must patch ALL existing stco/co64 by the shift before writing.
    new_mdat_start = len(ftyp_data)
    delta = new_mdat_start - mdat_o  # usually -8 (dropping the wide atom)

    szs      = _sample_sizes(payload, len(durs))
    trak     = _build_mebx_trak(next_tid, timescale, total_mebx_dur,
                                 movie_dur_mebx, video_tid, keys, durs, szs, 0)
    new_moov = bytearray(_add_trak_to_moov(moov_data, trak, next_tid+1))

    # Patch every stco/co64 in moov (video, audio, and the new mebx trak)
    if delta != 0:
        _walk_patch(new_moov, 8, len(new_moov), delta)

    # Override the new mebx trak stco to the correct absolute file offset
    mebx_abs_off = new_mdat_start + mebx_chunk_in_mdat
    new_moov = bytearray(_patch_trak_stco(bytes(new_moov), next_tid, mebx_abs_off))

    with open(video_path,"wb") as f:
        f.write(ftyp_data); f.write(new_mdat); f.write(bytes(new_moov))

# ═════════════════════════════════════════════════════════════════════════════
#  QUICKTIME KEY INJECTOR  (pure Python — for Apple keys exiftool can't write)
# ═════════════════════════════════════════════════════════════════════════════

def _inject_qt_typed_key(path: Path, namespace: str, key: str,
                          value_bytes: bytes, data_type: int) -> None:
    """
    Append one typed QuickTime Key to moov/meta/keys+ilst.
    Handles meta both as a direct child of moov and nested inside moov/udta.
    Detects whether meta is FullBox (ISO BMFF, 12-byte hdr) or regular Box
    (Apple QuickTime, 8-byte hdr) — exiftool with QuickTimeHandler=1 uses the
    latter. Call AFTER _reorder_atoms so moov is at end of file.

    data_type uses Apple's data atom type codes:
      1=UTF-8, 22=variable BE uint, 23=float32, 24=float64,
      65=int8, 66=int16, 67=int32, 75=uint8, 76=uint16, 77=uint32.
    """
    raw = path.read_bytes()
    top = _parse_atoms(path)
    moov_off, moov_sz = _find_atom(top, "moov")
    if moov_off < 0:
        raise RuntimeError("moov not found for QT key injection")

    prefix   = raw[:moov_off]
    moov_raw = bytearray(raw[moov_off:moov_off + moov_sz])

    # ── Locate meta ───────────────────────────────────────────────────────────
    # exiftool writes moov/meta (mdta handler); some players use moov/udta/meta.
    udta_rel     = -1
    udta_sz_orig = 0
    meta_rel     = _find_child(bytes(moov_raw), 8, len(moov_raw), "meta")
    if meta_rel < 0:
        udta_rel = _find_child(bytes(moov_raw), 8, len(moov_raw), "udta")
        if udta_rel >= 0:
            udta_sz_orig = struct.unpack(">I", moov_raw[udta_rel:udta_rel + 4])[0]
            meta_rel = _find_child(
                bytes(moov_raw), udta_rel + 8, udta_rel + udta_sz_orig, "meta"
            )
    if meta_rel < 0:
        raise RuntimeError("meta not found in moov or moov/udta")

    meta_sz_orig = struct.unpack(">I", moov_raw[meta_rel:meta_rel + 4])[0]
    meta_raw     = bytearray(moov_raw[meta_rel:meta_rel + meta_sz_orig])

    # ── Detect meta header style ──────────────────────────────────────────────
    # First child of meta is hdlr in both styles. Check where it appears:
    #   regular Box (Apple QT):  size(4)+"meta"(4) → child starts at 8 → "hdlr" at 12
    #   FullBox (ISO BMFF):      +version_flags(4) → child starts at 12 → "hdlr" at 16
    if meta_raw[12:16] == b"hdlr":
        META_HDR = 8
    elif meta_raw[16:20] == b"hdlr":
        META_HDR = 12
    else:
        raise RuntimeError(
            f"meta first child not hdlr — first 32 bytes: "
            f"{bytes(meta_raw[:32]).hex()}"
        )

    keys_rel = _find_child(bytes(meta_raw), META_HDR, meta_sz_orig, "keys")
    ilst_rel = _find_child(bytes(meta_raw), META_HDR, meta_sz_orig, "ilst")
    if keys_rel < 0 or ilst_rel < 0:
        raise RuntimeError(
            f"keys ({keys_rel}) or ilst ({ilst_rel}) missing in meta "
            f"(META_HDR={META_HDR})"
        )

    keys_sz_orig = struct.unpack(">I", meta_raw[keys_rel:keys_rel + 4])[0]
    ilst_sz_orig = struct.unpack(">I", meta_raw[ilst_rel:ilst_rel + 4])[0]
    keys_raw     = bytearray(meta_raw[keys_rel:keys_rel + keys_sz_orig])
    ilst_raw     = bytearray(meta_raw[ilst_rel:ilst_rel + ilst_sz_orig])

    # ── Append key entry ──────────────────────────────────────────────────────
    # keys FullBox: size(4)+"keys"(4)+vflags(4)+count(4) = 16-byte header
    entry_count = struct.unpack(">I", keys_raw[12:16])[0]
    new_key_idx = entry_count + 1
    ns_b        = namespace.encode("ascii")
    key_b       = key.encode("utf-8")
    keys_raw.extend(struct.pack(">I", 4 + len(ns_b) + len(key_b)) + ns_b + key_b)
    struct.pack_into(">I", keys_raw,  0, len(keys_raw))
    struct.pack_into(">I", keys_raw, 12, new_key_idx)

    # ── Append ilst entry ─────────────────────────────────────────────────────
    data_atom  = (struct.pack(">I",  16 + len(value_bytes)) + b"data" +
                  struct.pack(">II", data_type, 0) + value_bytes)
    ilst_raw.extend(struct.pack(">II", 8 + len(data_atom), new_key_idx) + data_atom)
    struct.pack_into(">I", ilst_raw, 0, len(ilst_raw))

    # ── Splice back into meta ─────────────────────────────────────────────────
    if keys_rel < ilst_rel:
        new_meta_inner = (
            bytes(meta_raw[META_HDR:keys_rel]) + bytes(keys_raw) +
            bytes(meta_raw[keys_rel + keys_sz_orig:ilst_rel]) + bytes(ilst_raw) +
            bytes(meta_raw[ilst_rel + ilst_sz_orig:])
        )
    else:
        new_meta_inner = (
            bytes(meta_raw[META_HDR:ilst_rel]) + bytes(ilst_raw) +
            bytes(meta_raw[ilst_rel + ilst_sz_orig:keys_rel]) + bytes(keys_raw) +
            bytes(meta_raw[keys_rel + keys_sz_orig:])
        )
    new_meta = bytearray(bytes(meta_raw[:META_HDR]) + new_meta_inner)
    struct.pack_into(">I", new_meta, 0, len(new_meta))

    # ── Splice meta back into moov (via udta if needed) ───────────────────────
    if udta_rel >= 0:
        before_meta = bytes(moov_raw[udta_rel + 8:meta_rel])
        after_meta  = bytes(moov_raw[meta_rel + meta_sz_orig:udta_rel + udta_sz_orig])
        new_udta    = bytearray(
            bytes(moov_raw[udta_rel:udta_rel + 8]) +
            before_meta + bytes(new_meta) + after_meta
        )
        struct.pack_into(">I", new_udta, 0, len(new_udta))
        new_moov = bytearray(
            bytes(moov_raw[:udta_rel]) + bytes(new_udta) +
            bytes(moov_raw[udta_rel + udta_sz_orig:])
        )
    else:
        new_moov = bytearray(
            bytes(moov_raw[:meta_rel]) + bytes(new_meta) +
            bytes(moov_raw[meta_rel + meta_sz_orig:])
        )
    struct.pack_into(">I", new_moov, 0, len(new_moov))

    path.write_bytes(prefix + bytes(new_moov))


def _inject_qt_string_key(path: Path, namespace: str, key: str, value: str) -> None:
    """Convenience wrapper — inject a UTF-8 string QuickTime Key."""
    _inject_qt_typed_key(path, namespace, key, value.encode("utf-8"), DTYP_UTF8)


def _ensure_global_meta(path: Path) -> None:
    """Ensure moov has a moov/meta/keys+ilst skeleton (Apple-style regular Box).
    Idempotent — does nothing if meta already exists. Used so we can binary-inject
    keys in the EXACT Apple order instead of relying on exiftool's write order."""
    raw = bytearray(path.read_bytes())
    atoms = _parse_atoms(path)
    moov_off, moov_sz = _find_atom(atoms, "moov")
    if moov_off < 0: return
    moov_buf = bytes(raw[moov_off:moov_off + moov_sz])
    if _find_child(moov_buf, 8, moov_sz, "meta") >= 0:
        return  # already exists

    hdlr = (struct.pack(">I", 34) + b"hdlr" +
            b"\x00\x00\x00\x00" + b"\x00\x00\x00\x00" + b"mdta" +
            b"\x00" * 12 + b"\x00\x00")
    keys = struct.pack(">I", 16) + b"keys" + b"\x00\x00\x00\x00" + struct.pack(">I", 0)
    ilst = struct.pack(">I", 8)  + b"ilst"
    inner = hdlr + keys + ilst
    new_meta = struct.pack(">I", 8 + len(inner)) + b"meta" + inner

    # Insert as LAST child of moov (where real iPhones place it)
    moov_end = moov_off + moov_sz
    raw[moov_end:moov_end] = new_meta
    struct.pack_into(">I", raw, moov_off, moov_sz + len(new_meta))
    path.write_bytes(bytes(raw))


def _ensure_video_track_meta(path: Path) -> None:
    """Ensure the first video trak has a moov/trak[video]/meta/keys+ilst skeleton.
    Real iPhones put lens info there (NOT at moov/meta level)."""
    raw = bytearray(path.read_bytes())
    atoms = _parse_atoms(path)
    moov_off, moov_sz = _find_atom(atoms, "moov")
    if moov_off < 0: return
    moov_buf = bytes(raw[moov_off:moov_off + moov_sz])

    # Find video trak
    trak_rel, trak_sz = -1, 0
    off = 8
    while off < moov_sz - 8:
        sz = struct.unpack(">I", moov_buf[off:off + 4])[0]
        if moov_buf[off + 4:off + 8] == b"trak":
            h = _find_descendant(moov_buf, off + 8, off + sz, "hdlr")
            if h >= 0 and moov_buf[h + 16:h + 20] == b"vide":
                trak_rel, trak_sz = off, sz
                break
        if sz < 8: break
        off += sz
    if trak_rel < 0: return

    if _find_descendant(moov_buf, trak_rel + 8, trak_rel + trak_sz, "meta") >= 0:
        return  # already has track meta

    # Build empty track meta (Apple-style regular Box, with mdta handler, empty keys, empty ilst)
    hdlr = (struct.pack(">I", 34) + b"hdlr" +
            b"\x00\x00\x00\x00" + b"\x00\x00\x00\x00" + b"mdta" +
            b"\x00" * 12 + b"\x00\x00")              # name = 2 null bytes (Apple convention)
    keys = struct.pack(">I", 16) + b"keys" + b"\x00\x00\x00\x00" + struct.pack(">I", 0)
    ilst = struct.pack(">I", 8)  + b"ilst"
    meta_inner = hdlr + keys + ilst
    new_meta = struct.pack(">I", 8 + len(meta_inner)) + b"meta" + meta_inner

    # Insert new meta as the LAST child of trak
    trak_end_abs = moov_off + trak_rel + trak_sz
    raw[trak_end_abs:trak_end_abs] = new_meta
    delta = len(new_meta)
    # Patch trak size and moov size
    struct.pack_into(">I", raw, moov_off + trak_rel, trak_sz + delta)
    struct.pack_into(">I", raw, moov_off, moov_sz + delta)
    path.write_bytes(bytes(raw))


def _inject_track_qt_typed_key(path: Path, namespace: str, key: str,
                                value_bytes: bytes, data_type: int) -> None:
    """Same as _inject_qt_typed_key but targets moov/trak[video]/meta/keys+ilst.
    Real iPhones store lens / aperture / focal-length strings here, not at
    moov/meta level."""
    raw = bytearray(path.read_bytes())
    atoms = _parse_atoms(path)
    moov_off, moov_sz = _find_atom(atoms, "moov")
    if moov_off < 0:
        raise RuntimeError("moov not found for track key injection")
    moov_buf = bytes(raw[moov_off:moov_off + moov_sz])

    # Find video trak
    trak_rel, trak_sz = -1, 0
    off = 8
    while off < moov_sz - 8:
        sz = struct.unpack(">I", moov_buf[off:off + 4])[0]
        if moov_buf[off + 4:off + 8] == b"trak":
            h = _find_descendant(moov_buf, off + 8, off + sz, "hdlr")
            if h >= 0 and moov_buf[h + 16:h + 20] == b"vide":
                trak_rel, trak_sz = off, sz
                break
        if sz < 8: break
        off += sz
    if trak_rel < 0:
        raise RuntimeError("no video trak for key injection")

    meta_rel = _find_descendant(moov_buf, trak_rel + 8, trak_rel + trak_sz, "meta")
    if meta_rel < 0:
        raise RuntimeError("trak has no meta — call _ensure_video_track_meta first")
    meta_sz = struct.unpack(">I", moov_buf[meta_rel:meta_rel + 4])[0]
    meta_buf = bytearray(moov_buf[meta_rel:meta_rel + meta_sz])

    if meta_buf[12:16] == b"hdlr":
        META_HDR = 8
    elif meta_buf[16:20] == b"hdlr":
        META_HDR = 12
    else:
        raise RuntimeError("trak/meta first child is not hdlr")

    keys_rel = _find_child(bytes(meta_buf), META_HDR, meta_sz, "keys")
    ilst_rel = _find_child(bytes(meta_buf), META_HDR, meta_sz, "ilst")
    if keys_rel < 0 or ilst_rel < 0:
        raise RuntimeError("trak/meta missing keys or ilst")

    keys_sz = struct.unpack(">I", meta_buf[keys_rel:keys_rel + 4])[0]
    ilst_sz = struct.unpack(">I", meta_buf[ilst_rel:ilst_rel + 4])[0]
    keys_atom = bytearray(meta_buf[keys_rel:keys_rel + keys_sz])
    ilst_atom = bytearray(meta_buf[ilst_rel:ilst_rel + ilst_sz])

    entry_count = struct.unpack(">I", keys_atom[12:16])[0]
    new_idx     = entry_count + 1
    ns_b  = namespace.encode("ascii")
    key_b = key.encode("utf-8")
    keys_atom.extend(struct.pack(">I", 4 + len(ns_b) + len(key_b)) + ns_b + key_b)
    struct.pack_into(">I", keys_atom,  0, len(keys_atom))
    struct.pack_into(">I", keys_atom, 12, new_idx)

    data_atom = (struct.pack(">I", 16 + len(value_bytes)) + b"data" +
                 struct.pack(">II", data_type, 0) + value_bytes)
    ilst_atom.extend(struct.pack(">II", 8 + len(data_atom), new_idx) + data_atom)
    struct.pack_into(">I", ilst_atom, 0, len(ilst_atom))

    if keys_rel < ilst_rel:
        new_inner = (bytes(meta_buf[META_HDR:keys_rel]) + bytes(keys_atom) +
                     bytes(meta_buf[keys_rel + keys_sz:ilst_rel]) + bytes(ilst_atom) +
                     bytes(meta_buf[ilst_rel + ilst_sz:]))
    else:
        new_inner = (bytes(meta_buf[META_HDR:ilst_rel]) + bytes(ilst_atom) +
                     bytes(meta_buf[ilst_rel + ilst_sz:keys_rel]) + bytes(keys_atom) +
                     bytes(meta_buf[keys_rel + keys_sz:]))
    new_meta = bytearray(bytes(meta_buf[:META_HDR]) + new_inner)
    struct.pack_into(">I", new_meta, 0, len(new_meta))

    # Splice meta back into raw and update trak + moov sizes
    new_meta_b = bytes(new_meta)
    meta_abs = moov_off + meta_rel
    raw[meta_abs:meta_abs + meta_sz] = new_meta_b
    delta = len(new_meta_b) - meta_sz
    struct.pack_into(">I", raw, moov_off + trak_rel, trak_sz + delta)
    struct.pack_into(">I", raw, moov_off, moov_sz + delta)
    path.write_bytes(bytes(raw))


def _qt_key_present(path: Path, key: str) -> bool:
    """Quick post-injection check: is the key string present in the moov atom?"""
    try:
        atoms = _parse_atoms(path)
        moov_off, moov_sz = _find_atom(atoms, "moov")
        if moov_off < 0:
            return False
        with open(path, "rb") as f:
            f.seek(moov_off)
            moov = f.read(moov_sz)
        return key.encode("utf-8") in moov
    except Exception:
        return False


def _strip_video_sample_entry_child(path: Path, child_fcc: str) -> None:
    """Remove a child atom (e.g. 'pasp', 'fiel') from the video sample entry.
    Real iPhone 17 hvc1 contains only hvcC + dvvC + colr + amve (HDR) or
    hvcC + colr (SDR) — never pasp or fiel, which ffmpeg adds. Size-patches
    all enclosing containers."""
    raw = bytearray(path.read_bytes())
    atoms = _parse_atoms(path)
    moov_off, moov_sz = _find_atom(atoms, "moov")
    if moov_off < 0: return
    moov = bytes(raw[moov_off:moov_off + moov_sz])

    # Find video trak
    trak_rel, trak_sz = -1, 0
    off = 8
    while off + 8 <= moov_sz:
        sz = struct.unpack(">I", moov[off:off + 4])[0]
        if moov[off + 4:off + 8] == b"trak":
            h = _find_descendant(moov, off + 8, off + sz, "hdlr")
            if h >= 0 and moov[h + 16:h + 20] == b"vide":
                trak_rel, trak_sz = off, sz
                break
        if sz < 8: break
        off += sz
    if trak_rel < 0: return

    mdia_rel = _find_child(moov, trak_rel + 8, trak_rel + trak_sz, "mdia")
    if mdia_rel < 0: return
    mdia_sz = struct.unpack(">I", moov[mdia_rel:mdia_rel + 4])[0]
    minf_rel = _find_child(moov, mdia_rel + 8, mdia_rel + mdia_sz, "minf")
    if minf_rel < 0: return
    minf_sz = struct.unpack(">I", moov[minf_rel:minf_rel + 4])[0]
    stbl_rel = _find_child(moov, minf_rel + 8, minf_rel + minf_sz, "stbl")
    if stbl_rel < 0: return
    stbl_sz = struct.unpack(">I", moov[stbl_rel:stbl_rel + 4])[0]
    stsd_rel = _find_child(moov, stbl_rel + 8, stbl_rel + stbl_sz, "stsd")
    if stsd_rel < 0: return
    stsd_sz = struct.unpack(">I", moov[stsd_rel:stsd_rel + 4])[0]

    se_rel = stsd_rel + 16
    if se_rel + 8 > stsd_rel + stsd_sz: return
    se_sz = struct.unpack(">I", moov[se_rel:se_rel + 4])[0]
    se_type = moov[se_rel + 4:se_rel + 8]
    if se_type not in (b"hvc1", b"hev1", b"avc1", b"avc3"): return

    child_rel = _find_child(moov, se_rel + 86, se_rel + se_sz, child_fcc)
    if child_rel < 0: return  # nothing to strip
    child_sz = struct.unpack(">I", moov[child_rel:child_rel + 4])[0]

    child_abs = moov_off + child_rel
    del raw[child_abs:child_abs + child_sz]
    delta = -child_sz

    for atom_off, atom_sz in [(se_rel, se_sz), (stsd_rel, stsd_sz),
                               (stbl_rel, stbl_sz), (minf_rel, minf_sz),
                               (mdia_rel, mdia_sz), (trak_rel, trak_sz)]:
        struct.pack_into(">I", raw, moov_off + atom_off, atom_sz + delta)
    struct.pack_into(">I", raw, moov_off, moov_sz + delta)
    path.write_bytes(bytes(raw))


def _normalize_compressor_name(path: Path) -> None:
    """Replace the 32-byte CompressorName field in the video sample entry with
    Apple's canonical 'HEVC' Pascal string. ffmpeg may leave 'Lavc/x265' here —
    invisible to ffprobe but readable by anyone who inspects raw atoms."""
    raw = bytearray(path.read_bytes())
    atoms = _parse_atoms(path)
    moov_off, moov_sz = _find_atom(atoms, "moov")
    if moov_off < 0: return
    moov = bytes(raw[moov_off:moov_off + moov_sz])

    # Find video trak
    trak_rel, trak_sz = -1, 0
    off = 8
    while off < moov_sz - 8:
        sz = struct.unpack(">I", moov[off:off + 4])[0]
        if moov[off + 4:off + 8] == b"trak":
            h = _find_descendant(moov, off + 8, off + sz, "hdlr")
            if h >= 0 and moov[h + 16:h + 20] == b"vide":
                trak_rel, trak_sz = off, sz
                break
        if sz < 8: break
        off += sz
    if trak_rel < 0: return

    mdia_rel = _find_child(moov, trak_rel + 8, trak_rel + trak_sz, "mdia")
    if mdia_rel < 0: return
    mdia_sz = struct.unpack(">I", moov[mdia_rel:mdia_rel + 4])[0]
    minf_rel = _find_child(moov, mdia_rel + 8, mdia_rel + mdia_sz, "minf")
    if minf_rel < 0: return
    minf_sz = struct.unpack(">I", moov[minf_rel:minf_rel + 4])[0]
    stbl_rel = _find_child(moov, minf_rel + 8, minf_rel + minf_sz, "stbl")
    if stbl_rel < 0: return
    stbl_sz = struct.unpack(">I", moov[stbl_rel:stbl_rel + 4])[0]
    stsd_rel = _find_child(moov, stbl_rel + 8, stbl_rel + stbl_sz, "stsd")
    if stsd_rel < 0: return

    se_rel = stsd_rel + 16
    if moov[se_rel + 4:se_rel + 8] not in (b"hvc1", b"hev1", b"avc1", b"avc3"):
        return

    # VisualSampleEntry vendor field: 4 bytes at offset 20 within the sample
    # entry (16-byte SampleEntry base + 2 version + 2 revision). ffmpeg writes
    # 'FFMP' here; real iPhone leaves it all-zero. Zero it out.
    vendor_abs = moov_off + se_rel + 20
    raw[vendor_abs:vendor_abs + 4] = b"\x00\x00\x00\x00"

    # CompressorName: 32 bytes at offset 50 inside sample entry, Pascal-formatted.
    canonical = bytes([4]) + b"HEVC" + b"\x00" * 27   # length=4, "HEVC", zero-padded
    cn_abs = moov_off + se_rel + 50
    raw[cn_abs:cn_abs + 32] = canonical
    path.write_bytes(bytes(raw))


def _wipe_meta_hdlr_name(path: Path) -> None:
    """Reset the name field of moov/meta/hdlr to a single null byte. exiftool
    can leave 'Image::ExifTool' or similar here — real iPhones leave it empty."""
    raw = path.read_bytes()
    atoms = _parse_atoms(path)
    moov_off, moov_sz = _find_atom(atoms, "moov")
    if moov_off < 0: return
    prefix = raw[:moov_off]
    moov   = bytearray(raw[moov_off:moov_off + moov_sz])

    # Locate meta (direct child of moov, or inside udta)
    udta_rel, udta_sz = -1, 0
    meta_rel = _find_child(bytes(moov), 8, len(moov), "meta")
    if meta_rel < 0:
        udta_rel = _find_child(bytes(moov), 8, len(moov), "udta")
        if udta_rel < 0: return
        udta_sz = struct.unpack(">I", moov[udta_rel:udta_rel + 4])[0]
        meta_rel = _find_child(bytes(moov), udta_rel + 8, udta_rel + udta_sz, "meta")
        if meta_rel < 0: return
    meta_sz = struct.unpack(">I", moov[meta_rel:meta_rel + 4])[0]

    # Detect meta header style (FullBox vs regular Box) and find hdlr
    if moov[meta_rel + 12:meta_rel + 16] == b"hdlr":
        meta_hdr = 8
    elif moov[meta_rel + 16:meta_rel + 20] == b"hdlr":
        meta_hdr = 12
    else:
        return

    hdlr_rel = _find_child(bytes(moov), meta_rel + meta_hdr, meta_rel + meta_sz, "hdlr")
    if hdlr_rel < 0: return
    hdlr_sz_orig = struct.unpack(">I", moov[hdlr_rel:hdlr_rel + 4])[0]

    # hdlr fixed header: 8 atom + 4 vflags + 4 pre + 4 type + 12 reserved = 32 bytes
    # Real iPhone writes name as 2 null bytes → total hdlr size = 34.
    if hdlr_sz_orig <= 34:
        return  # already at canonical empty-name size

    new_hdlr_sz = 34     # 32 fixed bytes + 2 null bytes (Apple convention)
    delta = new_hdlr_sz - hdlr_sz_orig   # negative

    new_hdlr = bytes(moov[hdlr_rel:hdlr_rel + 32]) + b"\x00\x00"
    moov[hdlr_rel:hdlr_rel + hdlr_sz_orig] = new_hdlr
    struct.pack_into(">I", moov, hdlr_rel, new_hdlr_sz)
    struct.pack_into(">I", moov, meta_rel, meta_sz + delta)
    if udta_rel >= 0:
        struct.pack_into(">I", moov, udta_rel, udta_sz + delta)
    struct.pack_into(">I", moov, 0, len(moov))

    path.write_bytes(prefix + bytes(moov))


def _verify_track_timestamps_synced(path: Path) -> bool:
    """All tracks (video + audio) must share identical tkhd creation/modify
    timestamps — Apple's exports are always perfectly in sync."""
    raw = path.read_bytes()
    atoms = _parse_atoms(path)
    moov_off, moov_sz = _find_atom(atoms, "moov")
    if moov_off < 0: return False
    moov = raw[moov_off:moov_off + moov_sz]

    stamps = []
    off = 8
    while off < moov_sz - 8:
        sz = struct.unpack(">I", moov[off:off + 4])[0]
        if moov[off + 4:off + 8] == b"trak":
            tkhd_rel = _find_descendant(bytes(moov), off + 8, off + sz, "tkhd")
            if tkhd_rel >= 0:
                v = moov[tkhd_rel + 8]
                if v == 0:
                    ct, mt = struct.unpack(">II", moov[tkhd_rel + 12:tkhd_rel + 20])
                else:
                    ct, mt = struct.unpack(">QQ", moov[tkhd_rel + 12:tkhd_rel + 28])
                stamps.append((ct, mt))
        if sz < 8: break
        off += sz
    return all(s == stamps[0] for s in stamps) if stamps else False


def _add_tapt_to_video_track(path: Path) -> None:
    """Ensure the video trak has a tapt (Track Aperture Mode) atom RIGHT AFTER
    tkhd (Apple's canonical position). ffmpeg writes its own tapt at the END of
    the trak (after mdia) — wrong order — so we remove any existing tapt and
    re-insert a fresh one in the correct position with clef/prof/enof boxes."""
    raw = bytearray(path.read_bytes())
    atoms = _parse_atoms(path)
    moov_off, moov_sz = _find_atom(atoms, "moov")
    if moov_off < 0: return
    moov = bytes(raw[moov_off:moov_off + moov_sz])

    trak_rel, trak_sz = -1, 0
    off = 8
    while off + 8 <= moov_sz:
        sz = struct.unpack(">I", moov[off:off + 4])[0]
        if moov[off + 4:off + 8] == b"trak":
            h = _find_descendant(moov, off + 8, off + sz, "hdlr")
            if h >= 0 and moov[h + 16:h + 20] == b"vide":
                trak_rel, trak_sz = off, sz
                break
        if sz < 8: break
        off += sz
    if trak_rel < 0: return

    # Remove any existing (ffmpeg) tapt from this trak first.
    existing = _find_child(moov, trak_rel + 8, trak_rel + trak_sz, "tapt")
    if existing >= 0:
        ex_sz = struct.unpack(">I", moov[existing:existing + 4])[0]
        ex_abs = moov_off + existing
        del raw[ex_abs:ex_abs + ex_sz]
        struct.pack_into(">I", raw, moov_off + trak_rel, trak_sz - ex_sz)
        struct.pack_into(">I", raw, moov_off, moov_sz - ex_sz)
        # Re-read after mutation
        moov_sz -= ex_sz
        trak_sz -= ex_sz
        moov = bytes(raw[moov_off:moov_off + moov_sz])

    tkhd_rel = _find_child(moov, trak_rel + 8, trak_rel + trak_sz, "tkhd")
    if tkhd_rel < 0: return
    tkhd_sz = struct.unpack(">I", moov[tkhd_rel:tkhd_rel + 4])[0]

    # tkhd is a FullBox; width/height are the LAST two fields (fixed16.16).
    #   v0: width at 84, height at 88   |   v1: width at 96, height at 100
    tkhd_version = moov[tkhd_rel + 8]
    if tkhd_version == 0:
        w_off, h_off = tkhd_rel + 84, tkhd_rel + 88
    else:
        w_off, h_off = tkhd_rel + 96, tkhd_rel + 100
    width_fx  = struct.unpack(">I", moov[w_off:w_off + 4])[0]
    height_fx = struct.unpack(">I", moov[h_off:h_off + 4])[0]

    def _aperture_box(fcc, w_fx, h_fx):
        return (struct.pack(">I", 20) + fcc + b"\x00\x00\x00\x00" +
                struct.pack(">II", w_fx, h_fx))

    inner = (_aperture_box(b"clef", width_fx, height_fx) +
             _aperture_box(b"prof", width_fx, height_fx) +
             _aperture_box(b"enof", width_fx, height_fx))
    tapt  = struct.pack(">I", 8 + len(inner)) + b"tapt" + inner

    insert_abs = moov_off + tkhd_rel + tkhd_sz
    raw[insert_abs:insert_abs] = tapt
    delta = len(tapt)
    struct.pack_into(">I", raw, moov_off + trak_rel, trak_sz + delta)
    struct.pack_into(">I", raw, moov_off, moov_sz + delta)
    path.write_bytes(bytes(raw))


def _build_apple_hdlr(handler_type: bytes, name: str, flags: int = 0,
                       component_type: bytes = b"mhlr") -> bytes:
    """Build an Apple-style QuickTime hdlr atom.
    Layout: size(4) + 'hdlr'(4) + vflags(4) + component_type(4) + handler_type(4)
            + vendor 'appl'(4) + flags(4) + flags_mask(4) + Pascal name
    For mhlr/{vide,soun,meta} or dhlr/alis. flags=1 for meta tracks (Apple style)."""
    name_b = name.encode("utf-8")
    inner = (b"\x00\x00\x00\x00" +              # vflags
             component_type +                     # 'mhlr' or 'dhlr'
             handler_type +                       # 'vide'/'soun'/'meta'/'alis'
             b"appl" +                            # vendor
             struct.pack(">I", flags) +           # flags
             b"\x00\x00\x00\x00" +                # flags_mask
             struct.pack("B", len(name_b)) +      # Pascal length prefix
             name_b)
    return struct.pack(">I", 8 + len(inner)) + b"hdlr" + inner


def _patch_apple_hdlr_atoms(path: Path) -> None:
    """For each trak in moov:
    - Replace mdia/hdlr with Apple format (mhlr + appl + Pascal name)
    - Insert dhlr (dhlr + alis + appl + 'Core Media Data Handler') in minf if missing
    Real iPhones write 'Core Media Video' / 'Core Media Audio' / 'Core Media Metadata'
    with vendor 'appl' and component_type 'mhlr'. ffmpeg writes 'VideoHandler' /
    'SoundHandler' with zero vendor — detectable by anyone reading raw atoms.
    """
    # We process one trak at a time, re-reading the file between each because
    # patches change offsets. This is slower but bulletproof.
    # First identify the handler types in original file order.
    raw = path.read_bytes()
    atoms = _parse_atoms(path)
    moov_off, moov_sz = _find_atom(atoms, "moov")
    if moov_off < 0: return
    moov = raw[moov_off:moov_off + moov_sz]

    handler_types = []
    off = 8
    while off < moov_sz - 8:
        sz = struct.unpack(">I", moov[off:off + 4])[0]
        if moov[off + 4:off + 8] == b"trak":
            h = _find_descendant(moov, off + 8, off + sz, "hdlr")
            if h >= 0:
                handler_types.append(bytes(moov[h + 16:h + 20]))
            else:
                handler_types.append(None)
        if sz < 8: break
        off += sz

    NAME = {b"vide": ("Core Media Video",    0),
            b"soun": ("Core Media Audio",    0),
            b"meta": ("Core Media Metadata", 1)}

    for trak_idx, ht in enumerate(handler_types):
        if ht is None or ht not in NAME: continue
        name, flags = NAME[ht]
        _patch_one_trak_hdlr(path, trak_idx, ht, name, flags)


def _patch_one_trak_hdlr(path: Path, trak_idx: int, handler_type: bytes,
                          name: str, flags: int) -> None:
    """Patch a single trak's mdia/hdlr to Apple format and ensure dhlr exists
    inside its minf. Re-reads the file for safe offset arithmetic."""
    raw = bytearray(path.read_bytes())
    atoms = _parse_atoms(path)
    moov_off, moov_sz = _find_atom(atoms, "moov")
    if moov_off < 0: return
    moov = bytes(raw[moov_off:moov_off + moov_sz])

    # Find the trak_idx-th trak
    count, off = 0, 8
    trak_rel, trak_sz = -1, 0
    while off < moov_sz - 8:
        sz = struct.unpack(">I", moov[off:off + 4])[0]
        if moov[off + 4:off + 8] == b"trak":
            if count == trak_idx:
                trak_rel, trak_sz = off, sz
                break
            count += 1
        if sz < 8: break
        off += sz
    if trak_rel < 0: return

    mdia_rel = _find_child(moov, trak_rel + 8, trak_rel + trak_sz, "mdia")
    if mdia_rel < 0: return
    mdia_sz = struct.unpack(">I", moov[mdia_rel:mdia_rel + 4])[0]
    hdlr_rel = _find_child(moov, mdia_rel + 8, mdia_rel + mdia_sz, "hdlr")
    if hdlr_rel < 0: return
    hdlr_sz_old = struct.unpack(">I", moov[hdlr_rel:hdlr_rel + 4])[0]

    new_hdlr = _build_apple_hdlr(handler_type, name, flags=flags)

    # Skip if already in Apple format (saves re-write churn)
    if bytes(moov[hdlr_rel:hdlr_rel + hdlr_sz_old]) == new_hdlr:
        # Still might need to insert dhlr
        pass
    else:
        # Replace mdia/hdlr
        delta = len(new_hdlr) - hdlr_sz_old
        hdlr_abs = moov_off + hdlr_rel
        raw[hdlr_abs:hdlr_abs + hdlr_sz_old] = new_hdlr
        # Update ancestors: mdia, trak, moov
        struct.pack_into(">I", raw, moov_off + mdia_rel, mdia_sz + delta)
        struct.pack_into(">I", raw, moov_off + trak_rel, trak_sz + delta)
        struct.pack_into(">I", raw, moov_off, moov_sz + delta)
        path.write_bytes(bytes(raw))

    # Now insert dhlr inside minf if missing — re-read because offsets shifted
    _insert_dhlr_in_trak_minf(path, trak_idx)


def _insert_dhlr_in_trak_minf(path: Path, trak_idx: int) -> None:
    """Ensure minf of trak[index] has an Apple data handler:
    dhlr/alis/appl/'Core Media Data Handler'. ffmpeg writes a different one
    (dhlr/url /'DataHandler') so we REPLACE it; if none exists we INSERT it
    right after the media header (vmhd/smhd/gmhd)."""
    raw = bytearray(path.read_bytes())
    atoms = _parse_atoms(path)
    moov_off, moov_sz = _find_atom(atoms, "moov")
    if moov_off < 0: return
    moov = bytes(raw[moov_off:moov_off + moov_sz])

    count, off = 0, 8
    trak_rel, trak_sz = -1, 0
    while off < moov_sz - 8:
        sz = struct.unpack(">I", moov[off:off + 4])[0]
        if moov[off + 4:off + 8] == b"trak":
            if count == trak_idx:
                trak_rel, trak_sz = off, sz
                break
            count += 1
        if sz < 8: break
        off += sz
    if trak_rel < 0: return

    mdia_rel = _find_child(moov, trak_rel + 8, trak_rel + trak_sz, "mdia")
    if mdia_rel < 0: return
    mdia_sz = struct.unpack(">I", moov[mdia_rel:mdia_rel + 4])[0]
    minf_rel = _find_child(moov, mdia_rel + 8, mdia_rel + mdia_sz, "minf")
    if minf_rel < 0: return
    minf_sz = struct.unpack(">I", moov[minf_rel:minf_rel + 4])[0]

    apple_dhlr = _build_apple_hdlr(b"alis", "Core Media Data Handler",
                                    flags=0, component_type=b"dhlr")

    existing_hdlr = _find_child(moov, minf_rel + 8, minf_rel + minf_sz, "hdlr")
    if existing_hdlr >= 0:
        old_sz = struct.unpack(">I", moov[existing_hdlr:existing_hdlr + 4])[0]
        if bytes(moov[existing_hdlr:existing_hdlr + old_sz]) == apple_dhlr:
            return  # already correct
        # Replace ffmpeg's minf hdlr with Apple's
        hdlr_abs = moov_off + existing_hdlr
        raw[hdlr_abs:hdlr_abs + old_sz] = apple_dhlr
        delta = len(apple_dhlr) - old_sz
    else:
        # Insert after the first child (media header vmhd/smhd/gmhd/nmhd)
        first_child_rel = minf_rel + 8
        if first_child_rel + 8 > minf_rel + minf_sz: return
        first_child_sz = struct.unpack(">I", moov[first_child_rel:first_child_rel + 4])[0]
        insert_abs = moov_off + first_child_rel + first_child_sz
        raw[insert_abs:insert_abs] = apple_dhlr
        delta = len(apple_dhlr)

    struct.pack_into(">I", raw, moov_off + minf_rel, minf_sz + delta)
    struct.pack_into(">I", raw, moov_off + mdia_rel, mdia_sz + delta)
    struct.pack_into(">I", raw, moov_off + trak_rel, trak_sz + delta)
    struct.pack_into(">I", raw, moov_off, moov_sz + delta)
    path.write_bytes(bytes(raw))


def _normalize_track_headers(path: Path) -> None:
    """Make every track's tkhd/mdhd/media-header match real iPhone conventions:
      - tkhd flags = 0x00000F (enabled | in-movie | in-preview | in-poster)
      - tkhd volume = 0x0100 for audio, 0x0000 for video/metadata
      - mdhd language = 0x55C4 ('und')
      - video vmhd graphicsmode = 0x40 (ditherCopy), opcolor = 0x8000 each
    ffmpeg writes flags=0x07/0x03, language=0x7FFF, vmhd gmode=0/opcolor=0.
    Sizes are unchanged (in-place field edits), so no offset patching needed.
    """
    raw = bytearray(path.read_bytes())
    atoms = _parse_atoms(path)
    moov_off, moov_sz = _find_atom(atoms, "moov")
    if moov_off < 0: return
    moov = bytes(raw[moov_off:moov_off + moov_sz])

    off = 8
    while off + 8 <= moov_sz:
        sz = struct.unpack(">I", moov[off:off + 4])[0]
        if sz < 8: break
        if moov[off + 4:off + 8] == b"trak":
            h = _find_descendant(moov, off + 8, off + sz, "hdlr")
            htype = moov[h + 16:h + 20] if h >= 0 else b"?"

            # tkhd: flags + volume
            tk = _find_child(moov, off + 8, off + sz, "tkhd")
            if tk >= 0:
                raw[moov_off + tk + 9:moov_off + tk + 12] = b"\x00\x00\x0f"
                vol = 0x0100 if htype == b"soun" else 0x0000
                struct.pack_into(">h", raw, moov_off + tk + 44, vol)

            # mdhd: language → 'und' (0x55C4)
            md = _find_descendant(moov, off + 8, off + sz, "mdhd")
            if md >= 0:
                mdver = moov[md + 8]
                lang_off = md + (28 if mdver == 0 else 36)
                struct.pack_into(">H", raw, moov_off + lang_off, 0x55C4)

            # video vmhd: graphicsmode 0x40 + opcolor 0x8000 ×3
            if htype == b"vide":
                vm = _find_descendant(moov, off + 8, off + sz, "vmhd")
                if vm >= 0:
                    struct.pack_into(">H", raw, moov_off + vm + 12, 0x40)
                    struct.pack_into(">HHH", raw, moov_off + vm + 14,
                                     0x8000, 0x8000, 0x8000)
        off += sz

    path.write_bytes(bytes(raw))


def _patch_movie_timescale(path: Path, target_ts: int = 600) -> None:
    """Scale mvhd/tkhd/elst durations and set mvhd timescale to target_ts.
    Real iPhones use mvhd timescale 600; ffmpeg defaults to 1000 (or higher).
    Each scaled value is rounded to nearest integer."""
    raw = bytearray(path.read_bytes())
    atoms = _parse_atoms(path)
    moov_off, moov_sz = _find_atom(atoms, "moov")
    if moov_off < 0: return
    moov = bytes(raw[moov_off:moov_off + moov_sz])

    mvhd_rel = _find_child(moov, 8, moov_sz, "mvhd")
    if mvhd_rel < 0: return
    v = moov[mvhd_rel + 8]
    if v == 0:
        ts_old  = struct.unpack(">I", moov[mvhd_rel + 20:mvhd_rel + 24])[0]
        dur_old = struct.unpack(">I", moov[mvhd_rel + 24:mvhd_rel + 28])[0]
    else:
        ts_old  = struct.unpack(">I", moov[mvhd_rel + 28:mvhd_rel + 32])[0]
        dur_old = struct.unpack(">Q", moov[mvhd_rel + 32:mvhd_rel + 40])[0]
    if ts_old == target_ts: return

    scale = target_ts / ts_old
    new_dur = int(round(dur_old * scale))
    if v == 0:
        struct.pack_into(">I", raw, moov_off + mvhd_rel + 20, target_ts)
        struct.pack_into(">I", raw, moov_off + mvhd_rel + 24, new_dur)
    else:
        struct.pack_into(">I", raw, moov_off + mvhd_rel + 28, target_ts)
        struct.pack_into(">Q", raw, moov_off + mvhd_rel + 32, new_dur)

    # Patch each trak: tkhd.duration (movie timescale) + elst.segment_duration
    off = 8
    while off < moov_sz - 8:
        sz = struct.unpack(">I", moov[off:off + 4])[0]
        if moov[off + 4:off + 8] == b"trak":
            tkhd_rel = _find_child(moov, off + 8, off + sz, "tkhd")
            if tkhd_rel >= 0:
                tv = moov[tkhd_rel + 8]
                if tv == 0:
                    t_off = tkhd_rel + 28
                    td = struct.unpack(">I", moov[t_off:t_off + 4])[0]
                    struct.pack_into(">I", raw, moov_off + t_off, int(round(td * scale)))
                else:
                    t_off = tkhd_rel + 36
                    td = struct.unpack(">Q", moov[t_off:t_off + 8])[0]
                    struct.pack_into(">Q", raw, moov_off + t_off, int(round(td * scale)))
            edts_rel = _find_child(moov, off + 8, off + sz, "edts")
            if edts_rel >= 0:
                edts_sz = struct.unpack(">I", moov[edts_rel:edts_rel + 4])[0]
                elst_rel = _find_child(moov, edts_rel + 8, edts_rel + edts_sz, "elst")
                if elst_rel >= 0:
                    ev = moov[elst_rel + 8]
                    cnt = struct.unpack(">I", moov[elst_rel + 12:elst_rel + 16])[0]
                    es = 20 if ev == 1 else 12
                    for i in range(cnt):
                        eoff = elst_rel + 16 + i * es
                        if ev == 0:
                            sd = struct.unpack(">I", moov[eoff:eoff + 4])[0]
                            struct.pack_into(">I", raw, moov_off + eoff, int(round(sd * scale)))
                        else:
                            sd = struct.unpack(">Q", moov[eoff:eoff + 8])[0]
                            struct.pack_into(">Q", raw, moov_off + eoff, int(round(sd * scale)))
        if sz < 8: break
        off += sz
    path.write_bytes(bytes(raw))


def _add_elng_to_audio_track(path: Path) -> None:
    """Insert an elng (Extended Language Tag) atom inside the audio trak's mdia
    between mdhd and hdlr. Real iPhones always write this for audio tracks with
    extended language tag 'und' (undetermined). 16 bytes total. Idempotent."""
    raw = bytearray(path.read_bytes())
    atoms = _parse_atoms(path)
    moov_off, moov_sz = _find_atom(atoms, "moov")
    if moov_off < 0: return
    moov = bytes(raw[moov_off:moov_off + moov_sz])

    # Find audio trak (handler_type = "soun")
    trak_rel, trak_sz = -1, 0
    off = 8
    while off < moov_sz - 8:
        sz = struct.unpack(">I", moov[off:off + 4])[0]
        if moov[off + 4:off + 8] == b"trak":
            h = _find_descendant(moov, off + 8, off + sz, "hdlr")
            if h >= 0 and moov[h + 16:h + 20] == b"soun":
                trak_rel, trak_sz = off, sz
                break
        if sz < 8: break
        off += sz
    if trak_rel < 0: return

    mdia_rel = _find_child(moov, trak_rel + 8, trak_rel + trak_sz, "mdia")
    if mdia_rel < 0: return
    mdia_sz = struct.unpack(">I", moov[mdia_rel:mdia_rel + 4])[0]

    if _find_child(moov, mdia_rel + 8, mdia_rel + mdia_sz, "elng") >= 0:
        return  # already present

    mdhd_rel = _find_child(moov, mdia_rel + 8, mdia_rel + mdia_sz, "mdhd")
    if mdhd_rel < 0: return
    mdhd_sz = struct.unpack(">I", moov[mdhd_rel:mdhd_rel + 4])[0]

    # elng: size(4) + "elng" + version_flags(4) + ext_lang_tag (null-terminated)
    elng = struct.pack(">I", 16) + b"elng" + b"\x00\x00\x00\x00" + b"und\x00"

    insert_abs = moov_off + mdhd_rel + mdhd_sz
    raw[insert_abs:insert_abs] = elng
    delta = len(elng)
    struct.pack_into(">I", raw, moov_off + mdia_rel, mdia_sz + delta)
    struct.pack_into(">I", raw, moov_off + trak_rel, trak_sz + delta)
    struct.pack_into(">I", raw, moov_off, moov_sz + delta)
    path.write_bytes(bytes(raw))


def _reorder_stbl_children(path: Path) -> None:
    """Reorder the direct children of every stbl atom to match Apple's canonical
    order. ffmpeg emits a different order (e.g. ctts after sdtp, sgpd/sbgp after
    stco); Apple uses a fixed priority. Total stbl size is unchanged (atoms only
    move), so no parent-size patching and no stco offset changes are needed —
    mdat sits before moov and is untouched."""
    PRIORITY = ["stsd", "sgpd", "sbgp", "csgm", "stts", "ctts", "cslg",
                "stss", "stps", "sdtp", "stsc", "stsz", "stz2", "stco", "co64"]
    rank = {k: i for i, k in enumerate(PRIORITY)}

    raw = bytearray(path.read_bytes())
    atoms = _parse_atoms(path)
    moov_off, moov_sz = _find_atom(atoms, "moov")
    if moov_off < 0: return
    moov = bytes(raw[moov_off:moov_off + moov_sz])

    # Collect absolute offsets of every stbl in moov. stbl lives at
    # moov/trak/mdia/minf/stbl, so we only descend through those containers.
    _DESCEND = (b"trak", b"mdia", b"minf")
    stbl_regions = []  # (rel_off, size)
    def walk(start, end):
        o = start
        while o + 8 <= end:
            sz = struct.unpack(">I", moov[o:o + 4])[0]
            fcc = moov[o + 4:o + 8]
            if sz < 8: break
            if fcc == b"stbl":
                stbl_regions.append((o, sz))
            elif fcc in _DESCEND:
                walk(o + 8, o + sz)
            o += sz
    walk(8, moov_sz)

    for stbl_rel, stbl_sz in stbl_regions:
        children = []
        c = stbl_rel + 8
        end = stbl_rel + stbl_sz
        while c + 8 <= end:
            csz = struct.unpack(">I", moov[c:c + 4])[0]
            if csz < 8: break
            fcc = moov[c + 4:c + 8].decode("ascii", "replace")
            children.append((fcc, moov[c:c + csz]))
            c += csz
        # Stable sort by Apple priority (unknown atoms keep order at the end)
        ordered = sorted(enumerate(children),
                         key=lambda t: (rank.get(t[1][0], len(PRIORITY)), t[0]))
        new_payload = b"".join(data for _, (_, data) in ordered)
        if new_payload == bytes(moov[stbl_rel + 8:end]):
            continue  # already in order
        abs_start = moov_off + stbl_rel + 8
        raw[abs_start:moov_off + end] = new_payload

    path.write_bytes(bytes(raw))


def _add_free_atom(path: Path, size: int = 2352) -> None:
    """Append a 'free' padding atom at the end of the file. Real iPhones always
    include this (typically 2352 bytes) — it's reclaimed metadata space that
    Apple's encoder leaves behind. Idempotent."""
    atoms = _parse_atoms(path)
    if any(a[0] == "free" for a in atoms):
        return
    raw = path.read_bytes()
    free = struct.pack(">I", size) + b"free" + b"\x00" * (size - 8)
    path.write_bytes(raw + free)


# ═════════════════════════════════════════════════════════════════════════════
#  APPLE PIPELINE ORCHESTRATOR
# ═════════════════════════════════════════════════════════════════════════════

def apply_apple_pipeline(path: Path, duration: float,
                          fps: int, cities: list) -> None:
    """
    Apply all Apple metadata to a clean MOV file (in-place). Calibrated against
    two real iPhone 17 reference captures (one with GPS, one without) —
    produces the EXACT set of 7/5 global + 5 track-level QuickTime Keys with
    EXACT data types and EXACT Apple write order, plus structural atoms
    (ftyp, wide, tapt, pasp, free) byte-for-byte matching the references.

    Order:
      1.  mebx orientation track
      2.  mebx gyro/accel sensor track
      3.  exiftool: track/mvhd/tkhd/mdhd timestamps only
      4.  Reorder atoms (ftyp 'qt'/0x0/['qt'] → wide → mdat → moov)
      4b. Wipe any leftover exiftool hdlr name signature
      4c. Replace CompressorName 'Lavc/x265' with Apple's 'HEVC'
      4d. Inject pasp 1:1 atom
      4e. Verify track timestamps are in sync
      4f. Inject tapt (Track Aperture Mode) with clef/prof/enof in video trak
      5.  Inject 5 or 7 global keys in EXACT Apple order at moov/meta
      5b. Inject 5 track-level keys (lens info) at moov/trak[video]/meta
      5c. Append `free` padding atom (2352 bytes) at end of file
      6.  Final tool-signature check
    """
    rng  = random.Random()  # fully random — system entropy, no seed
    ts   = 600   # Apple standard timescale for mebx tracks

    # 1 ── Standard orientation track
    std_payload, std_durs = _build_standard_mebx_samples(duration, ts)
    _inject_mebx_track(path, std_payload, std_durs, ts, _standard_keys())

    # 2 ── Sensor track (gyro / accel at 100 Hz)
    sen_payload, sen_durs = _build_sensor_samples(duration, ts, rng)
    _inject_mebx_track(path, sen_payload, sen_durs, ts, _sensor_keys())

    # 3 ── Static metadata (Apple mdta keys + EXIF exposure)
    profile     = _pick_iphone_profile(rng)
    creation_dt = _random_creation_date(rng)
    gps, acc_h  = _pick_city_gps(cities, rng)
    _write_static_metadata(path, profile, creation_dt, gps, acc_h)

    # 4 ── Canonical atom order: ftyp → wide → mdat → moov  (ftyp normalized)
    tmp = path.with_suffix(".reordertmp.mov")
    _reorder_atoms(path, tmp)
    tmp.replace(path)

    # 4b ── Wipe exiftool's signature from moov/meta/hdlr name field
    _wipe_meta_hdlr_name(path)

    # 4c ── Replace CompressorName "Lavc/x265" with Apple's canonical "HEVC"
    _normalize_compressor_name(path)

    # 4d ── Strip pasp + fiel from the video sample entry — real iPhone hvc1
    #       contains only hvcC + (dvvC) + colr + (amve), never pasp or fiel.
    _strip_video_sample_entry_child(path, "pasp")
    _strip_video_sample_entry_child(path, "fiel")

    # 4e ── Verify all tracks share identical timestamps (audio ↔ video sync).
    #       exiftool's -TrackCreateDate / -MediaCreateDate write to every track,
    #       so this should always pass — we check anyway to catch silent failures.
    if not _verify_track_timestamps_synced(path):
        raise RuntimeError("video/audio track timestamps are not in sync")

    # 4f ── Track Aperture Mode (tapt) atom in video trak — Apple always writes this
    _add_tapt_to_video_track(path)

    # 4g ── Extended Language Tag (elng) atom in audio mdia — Apple always writes this
    _add_elng_to_audio_track(path)

    # 4h ── Patch every trak's mdia/hdlr to Apple format (mhlr + appl + Pascal name)
    #       AND insert dhlr (Core Media Data Handler) inside each minf.
    #       ffmpeg writes ISO-style "VideoHandler" / "SoundHandler" with zero vendor.
    _patch_apple_hdlr_atoms(path)

    # 4i ── Scale mvhd/tkhd/elst durations and set mvhd timescale to 600.
    #       Real iPhones use 600; ffmpeg defaults to 1000+ (detectable in mvhd).
    _patch_movie_timescale(path, 600)

    # 4j ── Reorder stbl children to Apple's canonical order (audio sgpd/sbgp
    #       after stsd; video ctts after stts; etc.). Size-neutral, stco-safe.
    _reorder_stbl_children(path)

    # 4k ── Normalize tkhd flags (0x0F) / volume, mdhd language ('und'/0x55C4),
    #       and video vmhd graphicsmode/opcolor to Apple values. Size-neutral.
    _normalize_track_headers(path)

    # 5 ── Inject all 5 or 7 global keys in Apple's EXACT order (calibrated
    #      against two reference iPhone 17 captures — one with GPS, one without).
    #
    #      Real iPhone order WITH GPS (7 keys):
    #        1. location.accuracy.horizontal           (string)
    #        2. full-frame-rate-playback-intent        (int21, 8 bytes = 1)
    #        3. location.ISO6709                       (string)
    #        4. make                                   (string "Apple")
    #        5. model                                  (string "iPhone 17")
    #        6. software                               (string "26.5")
    #        7. creationdate                           (string ISO 8601 ±HHMM)
    #
    #      Real iPhone order WITHOUT GPS (5 keys):
    #        1. full-frame-rate-playback-intent
    #        2. make / model / software / creationdate (same as above)
    _ensure_global_meta(path)
    iso8601_date = creation_dt.strftime("%Y-%m-%dT%H:%M:%S%z")  # Python %z → ±HHMM
    FFR = struct.pack(">q", 1)   # 8-byte int64BE = 1 (Apple's exact encoding)

    moov_keys = []
    if gps:
        moov_keys.append(
            ("com.apple.quicktime.location.accuracy.horizontal", acc_h.encode("utf-8"),         DTYP_UTF8))
    moov_keys.append(
        ("com.apple.quicktime.full-frame-rate-playback-intent",  FFR,                            21))
    if gps:
        moov_keys.append(
            ("com.apple.quicktime.location.ISO6709",             gps.encode("utf-8"),            DTYP_UTF8))
    moov_keys += [
        ("com.apple.quicktime.make",                             b"Apple",                       DTYP_UTF8),
        ("com.apple.quicktime.model",                            profile["model"].encode("utf-8"),       DTYP_UTF8),
        ("com.apple.quicktime.software",                         profile["ios_version"].encode("utf-8"), DTYP_UTF8),
        ("com.apple.quicktime.creationdate",                     iso8601_date.encode("utf-8"),   DTYP_UTF8),
    ]
    for qt_key, qt_value, qt_dtype in moov_keys:
        try:
            _inject_qt_typed_key(path, "mdta", qt_key, qt_value, qt_dtype)
        except Exception as e:
            sys.stderr.write(f"[qt-inject] {qt_key} FAILED: {e}\n")
            sys.stderr.flush()
            raise RuntimeError(f"Apple key injection failed for {qt_key}: {e}")
        if not _qt_key_present(path, qt_key):
            raise RuntimeError(f"Apple key not present after injection: {qt_key}")

    # 5b ── Track-level keys (lens / focal length / aperture / Apple maker notes)
    _ensure_video_track_meta(path)
    # apple-maker-note values stored as 4-byte signed BE int (calibrated from refs).
    track_keys = [
        ("com.apple.quicktime.camera.lens_model",                    profile["lens"].encode("utf-8"),             DTYP_UTF8),
        ("com.apple.quicktime.camera.focal_length.35mm_equivalent",  str(profile["focal_35mm"]).encode("utf-8"),  DTYP_UTF8),
        ("com.apple.quicktime.camera.lens_irisfnumber",              profile["lens_irisfnumber"].encode("utf-8"), DTYP_UTF8),
        ("com.apple.quicktime.apple-maker-note.74",                  struct.pack(">i",  2),                       21),
        ("com.apple.quicktime.apple-maker-note.97",                  struct.pack(">i", 26),                       21),
    ]
    for qt_key, qt_value, qt_dtype in track_keys:
        try:
            _inject_track_qt_typed_key(path, "mdta", qt_key, qt_value, qt_dtype)
        except Exception as e:
            sys.stderr.write(f"[track-inject] {qt_key} FAILED: {e}\n")
            sys.stderr.flush()
            raise RuntimeError(f"Track key injection failed for {qt_key}: {e}")

    # 5c ── Free padding atom at end of file (Apple writes this — 2352 bytes
    #       of reclaimed metadata space, always at end after moov)
    _add_free_atom(path)

    # 6 ── Final signature check (informational — no strip to preserve metadata)
    if has_tool_signatures(path):
        raise RuntimeError("Tool signatures detected after Apple pipeline — abort")

# ═════════════════════════════════════════════════════════════════════════════
#  CORE VARIANT MAKER  (HEVC + MOV)
# ═════════════════════════════════════════════════════════════════════════════

def _plan_variant(rng: random.Random, src_info: dict, enable_speed: bool,
                  enable_flip: bool = False) -> dict:
    """Pick all randomized parameters for one variant.

    PDQ (Meta's hash) scores on the LUMA channel only, so the uniqueness budget
    is concentrated where it actually moves PDQ:
      • geometry — crop/zoom/pan + micro-rotation + aspect-stretch + optional
                   horizontal flip (rotation shifts DCT energy across bands;
                   a flip lands in a COMPLETELY separate PDQ region → ~doubles
                   the reachable space almost for free on text-free content)
      • luma tone — gamma / brightness / contrast
    Chroma (saturation/hue) and grain/sharpness are kept for cheap binary +
    visual diversity but contribute little to PDQ. Ranges are tuned to the
    'slightly visible' tier — subtle reframing/tilt, invisible in normal viewing,
    only an A/B side-by-side reveals it.

    enable_flip: when True each variant randomly mirrors (50/50). Use only on
    content WITHOUT readable text/logos (mirrored text would be visible)."""
    dur = src_info["duration"]
    max_trim = max(50, min(500, int(dur * 0.08 * 1000)))
    p = {
        "trim_ms":  rng.randint(50, max_trim),
        "speed":    round(rng.uniform(0.93, 1.07), 5) if enable_speed else 1.0,
        # ── geometry (the real PDQ levers) — 'slightly visible' tier ──
        "hflip":    bool(enable_flip and rng.random() < 0.5),  # mirror → separate PDQ region
        "rot_deg":  round(rng.uniform(-3.5, 3.5), 4),    # micro-rotation (biggest lever)
        "zoom_w":   round(rng.uniform(0.93, 0.99), 5),   # zoom width  (× rotation-safe rect)
        "zoom_h":   round(rng.uniform(0.93, 0.99), 5),   # zoom height (independent → aspect)
        "pan_fx":   round(rng.random(), 5),              # pan x (0..1 of remaining margin)
        "pan_fy":   round(rng.random(), 5),              # pan y
        # ── luma tone (also moves PDQ) ──
        "gamma":    round(rng.uniform(0.90, 1.10), 5),
        "bright":   round(rng.uniform(-0.07, 0.07), 5),
        "contrast": round(rng.uniform(0.93, 1.07), 5),
        # ── chroma + texture (visual diversity; weak/zero PDQ effect) ──
        "sat":      round(rng.uniform(0.90, 1.10), 5),
        "hue":      round(rng.uniform(-7.0, 7.0), 3),
        "sharp":    round(rng.uniform(-0.25, 0.25), 3),
        "grain":    rng.randint(2, 7),
        # ── audio (inaudible fingerprint diversity) ──
        #   volume + a 3-band subtle EQ (reshapes the spectrum across low/mid/
        #   high) + a micro pitch-shift (~±5 cents, inaudible) that perturbs the
        #   spectral fingerprint. All duration-preserving (audio stays synced to
        #   video — the pitch shift is undone in tempo, see make_variant).
        "volume":   round(rng.uniform(0.93, 1.07), 4),
        "eq1_f":    rng.randint(120, 500),    "eq1_g": round(rng.uniform(-1.8, 1.8), 2),
        "eq2_f":    rng.randint(800, 3000),   "eq2_g": round(rng.uniform(-1.8, 1.8), 2),
        "eq3_f":    rng.randint(4000, 9000),  "eq3_g": round(rng.uniform(-1.8, 1.8), 2),
        "pitch":    round(rng.uniform(0.997, 1.003), 6),   # ±~5 cents, inaudible
        "audio_br": rng.choice(["128k", "160k", "192k"]),
        # ── binary structure ──
        "crf":      rng.randint(18, 20),
        "gop":      rng.randint(30, 120),
    }
    return p


def _rotated_safe_rect(w: float, h: float, deg: float):
    """Largest axis-aligned rectangle (wr, hr) that fits inside a w×h image
    rotated by `deg` degrees — i.e. the region guaranteed free of the black
    rotation corners. Standard 'rotatedRectWithMaxArea' formula. Returns the
    full (w, h) for deg≈0."""
    if abs(deg) < 1e-6:
        return w, h
    a = abs(deg) * math.pi / 180.0
    s, c = abs(math.sin(a)), abs(math.cos(a))
    width_is_longer = w >= h
    long_s, short_s = (w, h) if width_is_longer else (h, w)
    if short_s <= 2.0 * s * c * long_s or abs(s - c) < 1e-10:
        x = 0.5 * short_s
        wr, hr = (x / s, x / c) if width_is_longer else (x / c, x / s)
    else:
        cos2a = c * c - s * s
        wr = (w * c - h * s) / cos2a
        hr = (h * c - w * s) / cos2a
    return max(1.0, wr), max(1.0, hr)


def _geometry_vf(p: dict, W: int, H: int, ow, oh) -> list:
    """Geometry + luma-tone filter chain shared by the fast PDQ preview and the
    final encode. Order: [hflip] → rotate → single crop (rotation-safe + zoom +
    pan) → scale → eq. Exactly two resamples (rotate + scale) for quality.

    The crop is bounded by _rotated_safe_rect so the black rotation corners are
    ALWAYS removed regardless of angle/aspect (portrait needs much more width-
    crop than height-crop). zoom_w/zoom_h are independent → sub-perceptual aspect
    stretch. Merging into one crop (vs two) reduces compounding zoom and keeps
    more of the frame visible."""
    ang  = p["rot_deg"] * math.pi / 180.0
    sw, sh = _rotated_safe_rect(W, H, p["rot_deg"])
    sw *= 0.985; sh *= 0.985                       # safety margin vs interpolation
    fw = sw * p["zoom_w"]; fh = sh * p["zoom_h"]   # final crop size (px)
    cw = int(fw) & ~1; ch = int(fh) & ~1
    cw = max(2, min(cw, W)); ch = max(2, min(ch, H))
    # centre the safe rect, then pan within the leftover margin
    sx0 = (W - sw) / 2.0; sy0 = (H - sh) / 2.0
    mx  = max(0.0, sw - cw); my = max(0.0, sh - ch)
    cx  = int(sx0 + mx * p["pan_fx"]) & ~1
    cy  = int(sy0 + my * p["pan_fy"]) & ~1
    cx  = max(0, min(cx, W - cw)); cy = max(0, min(cy, H - ch))
    chain = ["hflip"] if p.get("hflip") else []
    chain += [
        f"rotate={ang:.6f}:c=none",
        f"crop={cw}:{ch}:{cx}:{cy}",
        f"scale={ow}:{oh}:flags=lanczos",
        f"eq=gamma={p['gamma']:.5f}:brightness={p['bright']:.5f}:contrast={p['contrast']:.5f}",
    ]
    return chain


def make_variant(src: Path, dst: Path, enable_speed: bool,
                 src_info: dict, params: Optional[dict] = None,
                 enable_flip: bool = False) -> dict:
    """Encode one HEVC/MOV variant. Draws a fresh random plan unless `params`
    is supplied. Returns the params used."""
    rng = random.Random()  # fully random — system entropy, no seed
    if params is None:
        params = _plan_variant(rng, src_info, enable_speed, enable_flip)
    W   = src_info["width"];  H = src_info["height"]
    audio = src_info["has_audio"]
    vbr = src_info["vbr_bps"]

    trim_s = params["trim_ms"] / 1000.0
    speed  = params["speed"]

    # Video filter chain: temporal (trim/speed) → geometry+luma → texture/chroma
    vf = [f"trim=start={trim_s:.4f},setpts=PTS-STARTPTS"]
    if speed != 1.0: vf.append(f"setpts=PTS/{speed:.5f}")
    vf += _geometry_vf(params, W, H, W, H)
    cgrain = max(1, params["grain"] // 3)
    vf += [
        f"hue=h={params['hue']:.3f}",
        f"eq=saturation={params['sat']:.5f}",
        f"unsharp=5:5:{params['sharp']:.3f}",
        f"noise=c0s={params['grain']}:c0f=t+u:c1s={cgrain}:c1f=t+u:c2s={cgrain}:c2f=t+u",
    ]

    # Audio fingerprint destruction — inaudible, duration-preserving.
    #   1. normalise to 48 kHz   2. volume   3. 3-band EQ (low/mid/high reshape)
    #   4. micro pitch-shift (asetrate) then 5. tempo-restore so net speed == the
    #      video speed (audio stays perfectly in sync; pitch stays shifted).
    audio_br  = params["audio_br"]
    r         = params["pitch"]                 # pitch ratio (~±0.3 %)
    net_tempo = speed / r                       # net audio speed == video speed
    pitched_sr = int(round(48000 * r))
    af = ",".join([
        f"atrim=start={trim_s:.4f},asetpts=PTS-STARTPTS",
        "aresample=48000",
        f"volume={params['volume']:.4f}",
        f"equalizer=f={params['eq1_f']}:width_type=o:width=1:g={params['eq1_g']:.2f}",
        f"equalizer=f={params['eq2_f']}:width_type=o:width=1:g={params['eq2_g']:.2f}",
        f"equalizer=f={params['eq3_f']}:width_type=o:width=1:g={params['eq3_g']:.2f}",
        f"asetrate={pitched_sr}",
        "aresample=48000",
        f"atempo={net_tempo:.6f}",
    ])

    crf = params["crf"]; gop = params["gop"]

    # ── Encoder-specific flags ────────────────────────────────────────────────
    if _HEVC_ENCODER == "hevc_nvenc":
        enc_args = [
            "-c:v", "hevc_nvenc",
            "-preset", "p4",           # balanced quality/speed on NVENC
            "-rc", "vbr",
            "-cq", str(crf),           # CQ≈CRF for NVENC
            "-b:v", "0",
        ]
    elif _HEVC_ENCODER == "hevc_amf":
        enc_args = [
            "-c:v", "hevc_amf",
            "-quality", "balanced",
            "-qp_i", str(crf),
            "-qp_p", str(crf + 2),
        ]
    else:
        enc_args = [
            "-c:v", "libx265",
            "-profile:v", "main",
            "-crf", str(crf),
            "-preset", "ultrafast",
        ]

    cmd = [
        "ffmpeg", "-i", str(src),
        "-vf", ",".join(vf),
        "-map_metadata", "-1", "-map_chapters", "-1",
        # +bitexact strips ffmpeg's writer signatures: the moov/udta '©swr'
        # Lavf tag, the 'lavc..' encoder tag, and 'videohandler'/'soundhandler'
        # handler names. The only residue is 'libx265' in hvc1 CompressorName,
        # which _normalize_compressor_name() overwrites with 'HEVC'.
        "-fflags", "+bitexact",
        *enc_args,
        "-tag:v", "hvc1",              # Apple-required; hev1 breaks Photos.app
        "-g", str(gop),
        "-pix_fmt", "yuv420p",
        # ── MOV container + Apple flags ─────────────────────────────────────────
        "-f", "mov",
        # NOTE: no +use_metadata_tags — it makes ffmpeg create a phantom
        # moov/meta with a 1-byte-name mdta hdlr. We inject ALL metadata in
        # binary ourselves, so we only need write_colr for the colr atom.
        "-movflags", "+write_colr",
        "-video_track_timescale", "600",   # Apple-canonical (ffmpeg default = 12800)
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-colorspace", "bt709",
    ]
    if vbr > 0:
        cmd += ["-maxrate", str(int(vbr*1.1)), "-bufsize", str(vbr*2)]
    if audio:
        cmd += ["-af", af, "-c:a", "aac", "-profile:a", "aac_low", "-b:a", audio_br, "-ar", "48000", "-ac", "2"]
    else:
        cmd += ["-an"]
    cmd += ["-y", str(dst)]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr[-3000:])

    return params

# ═════════════════════════════════════════════════════════════════════════════
#  BATCH RUNNER
# ═════════════════════════════════════════════════════════════════════════════

def batch(src_str: str, out_dir: str, count: int, prefix: str,
          speed: bool, cities: list, enable_flip: bool = False) -> None:

    src   = Path(src_str)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    pad   = len(str(count))

    src_info = probe(src)
    W,H  = src_info["width"], src_info["height"]
    dur  = src_info["duration"]
    kbps = src_info["vbr_bps"]//1000 if src_info["vbr_bps"] else "?"

    print()
    print(f"  Source    : {src}  ({W}×{H}, {dur:.1f}s, ~{kbps} kbps)")
    print(f"  Output    : {out_p}/  (.mov, HEVC)")
    print(f"  Variants  : {count}")
    print(f"  Speed     : {'±7% enabled' if speed else 'disabled'}")
    print(f"  Flip      : {'enabled (mirror ×2 space — text-free only)' if enable_flip else 'disabled'}")
    print(f"  GPS pool  : {len(cities)} cities {'loaded' if cities else '(disabled)'}")
    pdq_state = (f"PDQ 256-bit (threshold {PDQ_MIN_DISTANCE})" if HAS_PDQ
                 else "dHash fallback — pip install pdqhash numpy")
    print(f"  Uniqueness: {pdq_state}")
    print(f"  Signatures: tracked (ffmpeg, lavf, exiftool, mp4box)")
    print()

    gk       = Gatekeeper(source_path=src)
    bar      = _make_bar(count)
    bar_lock = threading.Lock()
    ok_count = 0
    failed   = []

    def _do_slot(slot: int) -> bool:
        dst_fin = out_p / f"{prefix}_{slot:0{pad}d}.mov"
        for attempt in range(1, MAX_ATTEMPTS + 1):
            dst_tmp = out_p / f".tmp_{slot:0{pad}d}_a{attempt}.mov"
            try:
                make_variant(src, dst_tmp, speed, src_info, enable_flip=enable_flip)
            except Exception as exc:
                dst_tmp.unlink(missing_ok=True)
                with bar_lock: _bar_write(bar, f"[slot {slot}] encode error: {exc}")
                continue

            # Authoritative gate: exact PDQ on the FINAL file + SHA/MD5 + signatures
            passed, reason = gk.validate(dst_tmp, slot)
            if not passed:
                dst_tmp.unlink(missing_ok=True)
                continue

            try:
                apply_apple_pipeline(dst_tmp, dur, src_info["fps"], cities)
            except Exception as exc:
                dst_tmp.unlink(missing_ok=True)
                with bar_lock: _bar_write(bar, f"[slot {slot}] pipeline error: {exc}")
                continue

            dst_tmp.rename(dst_fin)
            note = f"slot {slot} ✓{f' (try {attempt})' if attempt > 1 else ''}"
            with bar_lock: _bar_update(bar, note)
            return True

        with bar_lock:
            _bar_write(bar, f"[slot {slot}] GAVE UP after {MAX_ATTEMPTS} attempts")
            _bar_update(bar, f"slot {slot} FAILED")
        return False

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for slot, result in zip(range(1, count + 1),
                                ex.map(_do_slot, range(1, count + 1))):
            if result: ok_count += 1
            else:      failed.append(slot)

    bar.close()
    print(f"\n  Result  : {ok_count}/{count} variants accepted")
    print(f"  Output  : {out_p}/")
    if failed:
        print(f"  Failed  : slots {failed}")

# ═════════════════════════════════════════════════════════════════════════════
#  CITIES LOADER
# ═════════════════════════════════════════════════════════════════════════════

def load_cities(cities_file: Optional[str]) -> list:
    if not cities_file:
        default = Path(__file__).parent / "cities.json"
        if default.exists():
            cities_file = str(default)
        else:
            print("  INFO: no cities.json found — GPS metadata disabled.")
            return []
    try:
        with open(cities_file, encoding="utf-8") as f:
            data = json.load(f)
        print(f"  Cities  : {len(data)} locations loaded from {cities_file}")
        return data
    except Exception as e:
        print(f"  WARNING: could not load cities file: {e}")
        return []

# ═════════════════════════════════════════════════════════════════════════════
#  CLI
# ═════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Produce N unique Apple-authentic .mov variants with full fingerprint destruction.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python video_uniquifier.py reel.mp4 -n 200 -o variants -p account
  python video_uniquifier.py reel.mp4 -n 50 --speed
  python video_uniquifier.py reel.mp4 -n 10 -s 999 --cities cities.json
        """)
    ap.add_argument("input",                             help="Source video (mp4, mov…)")
    ap.add_argument("-n","--count",    type=int,default=5,    help="Variants  [5]")
    ap.add_argument("-o","--out-dir",  default="variants",    help="Output folder  [variants/]")
    ap.add_argument("-p","--prefix",   default="reel",        help="Filename prefix  [reel]")
    ap.add_argument("--speed",         action="store_true",   help="Enable ±7%% speed variation")
    ap.add_argument("--flip",          action="store_true",   help="Enable horizontal mirror (×2 capacity; text-free content only)")
    ap.add_argument("--cities",        default=None,          help="Path to cities.json  [cities.json next to script]")
    args = ap.parse_args()

    check_deps()

    src = Path(args.input)
    if not src.exists():
        sys.exit(f"  ERROR: file not found — {src}")

    cities = load_cities(args.cities)
    batch(args.input, args.out_dir, args.count, args.prefix,
          args.speed, cities, enable_flip=args.flip)


if __name__ == "__main__":
    main()
