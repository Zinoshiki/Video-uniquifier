#!/usr/bin/env python3
"""
photo_uniquifier.py — Photo counterpart of video_uniquifier.py.

Turns an arbitrary source image into N unique, iPhone-17-authentic JPEGs for
mass reposting across accounts. Mirrors the video tool's philosophy on all
three terrains:

  • Visual    — geometry (crop/zoom/pan/micro-rotation/optional mirror) + luma
                tone (gamma/brightness/contrast) + grain, in the 'slightly
                visible' tier, gated by Meta's PDQ hash so no two variants
                cluster (the exact algorithm Instagram runs at ingestion).
  • Encoder   — JPEG baseline, YCbCr 4:2:0, the iPhone's own quantization
                tables (byte-matched DQT fingerprint), JFIF 300 dpi.
  • Metadata  — full EXIF + Apple MakerNote + Display-P3 ICC copied from a real
                iPhone 17 capture, with every per-shot field re-randomised
                (PhotoIdentifier UUID, dates, GPS, ISO/exposure, colour temp,
                acceleration vector, brightness…) and dimensions/thumbnail fixed
                to the actual output.

Calibrated against a real iPhone 17 24MP "Scene" JPEG (iOS 26.5); the metadata
donor lives in iphone17_photo_template.jpg. Requires: Pillow, numpy, pdqhash,
exiftool.
"""

from __future__ import annotations

import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from PIL import Image

# Shared helpers from the video engine (rotation-safe crop, hashing, PDQ policy)
from video_uniquifier import (
    _rotated_safe_rect, file_hashes,
    HAS_PDQ, PDQ_MIN_DISTANCE, MAX_ATTEMPTS, MAX_WORKERS,
)

try:
    import numpy as _np
    import pdqhash as _pdqhash
except ImportError:
    _np = None
    _pdqhash = None

# ═════════════════════════════════════════════════════════════════════════════
#  CONSTANTS / TEMPLATE
# ═════════════════════════════════════════════════════════════════════════════

_HERE = Path(__file__).parent
PHOTO_TEMPLATE = _HERE / "iphone17_photo_template.jpg"   # real iPhone 17 EXIF/MakerNote/ICC donor

# iPhone 17 main-camera fixed optical specs (calibrated from references)
IPHONE17_PHOTO = {
    "model":       "iPhone 17",
    "ios":         "26.5",
    "lens_model":  "iPhone 17 back dual wide camera 5.96mm f/1.6",
    "lens_make":   "Apple",
    "lens_info":   "2.220000029-5.960000038mm f/1.6-2.2",
    "f_number":    1.6,
    "focal_mm":    6.0,
    "focal_35":    26,
    "iso_pool":    [50, 64, 80, 100, 125, 160, 200, 250, 320, 400, 500, 640, 800],
    "exp_pool":    [1/20, 1/25, 1/30, 1/33, 1/40, 1/50, 1/60, 1/80,
                    1/100, 1/120, 1/160, 1/200, 1/320, 1/500],
}

# JPEG quality knobs that move PDQ very little but vary file bytes
_JPEG_SUBSAMPLING = 2     # 4:2:0 (iPhone)

# ═════════════════════════════════════════════════════════════════════════════
#  iPhone DQT (quantization tables) — byte-matched encoder fingerprint
# ═════════════════════════════════════════════════════════════════════════════

# Standard JPEG zig-zag scan order (used to convert stored DQT ↔ natural order)
_ZIGZAG = [0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,
           27,20,13,6,7,14,21,28,35,42,49,56,57,50,43,36,29,22,15,23,30,37,
           44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63]

def _unzigzag(stored: list) -> list:
    """Stored DQT (zig-zag) → natural row-major order (what PIL.qtables wants)."""
    nat = [0] * 64
    for i in range(64):
        nat[_ZIGZAG[i]] = stored[i]
    return nat

def _extract_dqt_tables(path: Path):
    """Parse ALL DQT markers of a JPEG into a list of 64-int tables (stored
    zig-zag order). iPhone uses one DQT marker with 2 tables; PIL writes two."""
    d = path.read_bytes(); i = 2; tables = []
    while i < len(d) - 1:
        if d[i] != 0xFF: break
        m = d[i + 1]
        if m in (0xDA, 0xD9): break
        seg = struct.unpack(">H", d[i + 2:i + 4])[0]
        if m == 0xDB:
            p = d[i + 4:i + 4 + seg - 2]; o = 0
            while o < len(p):
                pq = p[o] >> 4; o += 1
                if pq == 0:
                    tables.append(list(p[o:o + 64])); o += 64
                else:
                    o += 128
        i += 2 + seg
    return tables or None

def _raw_dqt_segment(path: Path) -> Optional[bytes]:
    """Return the reference's exact DQT segment bytes (FF DB … all tables), to
    splice into our output for a byte-identical DQT fingerprint."""
    d = path.read_bytes(); i = 2
    while i < len(d) - 1:
        if d[i] != 0xFF: break
        m = d[i + 1]
        if m in (0xDA, 0xD9): break
        seg = struct.unpack(">H", d[i + 2:i + 4])[0]
        if m == 0xDB:
            return d[i:i + 2 + seg]
        i += 2 + seg
    return None

try:
    _dqt_raw = _extract_dqt_tables(PHOTO_TEMPLATE)             # zig-zag values
    _IPHONE_QTABLES = [_unzigzag(t) for t in _dqt_raw] if _dqt_raw else None  # natural for PIL
    _IPHONE_DQT_SEGMENT = _raw_dqt_segment(PHOTO_TEMPLATE)     # exact bytes for splice
except Exception:
    _IPHONE_QTABLES = None
    _IPHONE_DQT_SEGMENT = None

def _splice_dqt(path: Path) -> None:
    """Replace the encoder's DQT marker(s) with the iPhone's exact DQT segment
    (single marker, both tables, byte-identical). Safe because PIL already
    quantised the scan with these same values (via qtables) — only the segment
    framing changes, decoding is unaffected. Run before metadata injection."""
    if not _IPHONE_DQT_SEGMENT:
        return
    d = bytearray(path.read_bytes()); i = 2; spans = []
    while i < len(d) - 1:
        if d[i] != 0xFF: break
        m = d[i + 1]
        if m in (0xDA, 0xD9): break
        seg = struct.unpack(">H", d[i + 2:i + 4])[0]
        if m == 0xDB:
            spans.append((i, i + 2 + seg))
        i += 2 + seg
    if not spans:
        return
    first = spans[0][0]
    for s, e in reversed(spans):
        del d[s:e]
    d[first:first] = _IPHONE_DQT_SEGMENT
    path.write_bytes(bytes(d))

# ═════════════════════════════════════════════════════════════════════════════
#  PDQ (single image)
# ═════════════════════════════════════════════════════════════════════════════

def _pdq_image(path: Path):
    """Return (bits ndarray uint8[256], quality) for an image, or None."""
    if not HAS_PDQ or _pdqhash is None:
        return None
    try:
        img = Image.open(path).convert("RGB")
        # PDQ tent-downscales internally; cap size for speed on huge photos
        img.thumbnail((1024, 1024), Image.LANCZOS)
        bits, q = _pdqhash.compute(_np.array(img))
        return _np.asarray(bits, dtype=_np.uint8), float(q)
    except Exception:
        return None

def _pdq_dist(a, b) -> int:
    return int(_np.count_nonzero(a != b))

# ═════════════════════════════════════════════════════════════════════════════
#  PARAMETER PLANNING
# ═════════════════════════════════════════════════════════════════════════════

def _plan_photo(rng: random.Random, enable_flip: bool) -> dict:
    """Random per-variant plan. Geometry/luma move PDQ; the rest are EXIF."""
    exp = rng.choice(IPHONE17_PHOTO["exp_pool"])
    iso = rng.choice(IPHONE17_PHOTO["iso_pool"])
    return {
        # ── geometry (PDQ levers, 'slightly visible') ──
        "hflip":    bool(enable_flip and rng.random() < 0.5),
        "rot_deg":  round(rng.uniform(-3.5, 3.5), 4),
        "zoom_w":   round(rng.uniform(0.93, 0.99), 5),
        "zoom_h":   round(rng.uniform(0.93, 0.99), 5),
        "pan_fx":   round(rng.random(), 5),
        "pan_fy":   round(rng.random(), 5),
        # ── luma tone ──
        "gamma":    round(rng.uniform(0.92, 1.08), 5),
        "bright":   round(rng.uniform(-12, 12), 2),      # additive 8-bit levels
        "contrast": round(rng.uniform(0.94, 1.06), 5),
        "sat":      round(rng.uniform(0.92, 1.08), 5),
        "grain":    round(rng.uniform(1.5, 5.0), 2),     # gaussian sigma
        # ── jpeg ──
        "quality":  rng.randint(90, 96),                 # only used if qtables missing
        # ── EXIF (per-shot) ──
        "iso":      iso,
        "exposure": exp,
        "brightness": round(rng.uniform(-2.0, 5.0), 6),   # iPhone can go negative (low light)
        "color_temp": rng.randint(2500, 7000),
        "uuid":     str(uuid.uuid4()).upper(),
    }


def _random_accel(rng: random.Random) -> str:
    """Plausible accelerometer vector: gravity (~-1 g) on one axis + small noise."""
    ax = rng.gauss(0, 0.12)
    ay = -1.0 + rng.gauss(0, 0.08)
    az = rng.gauss(-0.2, 0.12)
    n = math.sqrt(ax*ax + ay*ay + az*az) or 1.0
    return f"{ax/n:.10f} {ay/n:.10f} {az/n:.10f}"


def _random_photo_date(rng: random.Random) -> datetime:
    days = rng.randint(1, 90)
    base = datetime.now(timezone.utc) - timedelta(days=days)
    return base.replace(hour=rng.randint(8, 21), minute=rng.randint(0, 59),
                        second=rng.randint(0, 59),
                        microsecond=rng.randint(10, 999) * 1000).astimezone()

# ═════════════════════════════════════════════════════════════════════════════
#  VISUAL TRANSFORM
# ═════════════════════════════════════════════════════════════════════════════

def _apply_visual(img: Image.Image, p: dict) -> Image.Image:
    """Geometry (flip → rotate-safe → zoom+pan crop → resize back) + luma tone +
    grain. Output matches input dimensions. Stays in the 'slightly visible' tier
    and never leaves black rotation corners."""
    img = img.convert("RGB")
    W, H = img.size

    if p["hflip"]:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)

    # rotate around centre, keep canvas, then crop to the rotation-safe rect
    if abs(p["rot_deg"]) > 1e-3:
        img = img.rotate(-p["rot_deg"], resample=Image.BICUBIC, expand=False)
    sw, sh = _rotated_safe_rect(W, H, p["rot_deg"])
    sw *= 0.985; sh *= 0.985
    fw = sw * p["zoom_w"]; fh = sh * p["zoom_h"]
    cw = max(8, min(int(fw), W)); ch = max(8, min(int(fh), H))
    sx0 = (W - sw) / 2.0; sy0 = (H - sh) / 2.0
    mx = max(0.0, sw - cw); my = max(0.0, sh - ch)
    cx = int(sx0 + mx * p["pan_fx"]); cy = int(sy0 + my * p["pan_fy"])
    cx = max(0, min(cx, W - cw)); cy = max(0, min(cy, H - ch))
    img = img.crop((cx, cy, cx + cw, cy + ch)).resize((W, H), Image.LANCZOS)

    # luma/colour tone via numpy
    a = _np.asarray(img).astype(_np.float32)
    # gamma (on 0..1)
    a = (_np.clip(a / 255.0, 0, 1) ** (1.0 / p["gamma"])) * 255.0
    # contrast around mid-grey + brightness
    a = (a - 128.0) * p["contrast"] + 128.0 + p["bright"]
    # saturation (luma-preserving)
    if abs(p["sat"] - 1.0) > 1e-3:
        luma = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2])[..., None]
        a = luma + (a - luma) * p["sat"]
    # grain (gaussian, luma-correlated noise)
    if p["grain"] > 0:
        a = a + _np.random.normal(0, p["grain"], a.shape)
    a = _np.clip(a, 0, 255).astype(_np.uint8)
    return Image.fromarray(a, "RGB")

# ═════════════════════════════════════════════════════════════════════════════
#  ENCODE
# ═════════════════════════════════════════════════════════════════════════════

def make_photo_variant(src: Path, dst: Path, params: Optional[dict] = None,
                       enable_flip: bool = False) -> dict:
    """Render one visually-unique JPEG with the iPhone encoder fingerprint
    (DQT + 4:2:0 + JFIF 300 dpi). Metadata is injected separately."""
    rng = random.Random()
    if params is None:
        params = _plan_photo(rng, enable_flip)
    img = Image.open(src)
    # honour any source EXIF orientation so we bake an upright image
    try:
        from PIL import ImageOps
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass
    img = _apply_visual(img, params)

    save_kw = dict(format="JPEG", subsampling=_JPEG_SUBSAMPLING,
                   dpi=(300, 300), optimize=False)
    if _IPHONE_QTABLES:
        save_kw["qtables"] = _IPHONE_QTABLES        # byte-matched iPhone DQT
    else:
        save_kw["quality"] = params["quality"]
    img.save(dst, **save_kw)
    _splice_dqt(dst)                       # byte-match the iPhone DQT segment
    params["_out_w"], params["_out_h"] = img.size
    return params

# ═════════════════════════════════════════════════════════════════════════════
#  METADATA  (exiftool: copy real iPhone block, then re-randomise per-shot)
# ═════════════════════════════════════════════════════════════════════════════

def _make_thumbnail(src_jpeg: Path) -> Optional[Path]:
    """Generate a small EXIF thumbnail from the actual image (iPhone embeds one;
    a mismatched donor thumbnail would be a forensic tell)."""
    try:
        img = Image.open(src_jpeg).convert("RGB")
        img.thumbnail((160, 160), Image.LANCZOS)
        fd, name = tempfile.mkstemp(suffix="_thumb.jpg")
        os.close(fd)                      # release the handle (Windows lock)
        tmp = Path(name)
        img.save(tmp, "JPEG", quality=80)
        return tmp
    except Exception:
        return None


def _patch_runtime_value(dst: Path, rng: random.Random) -> None:
    """Randomise the Apple MakerNote RunTimeValue (tag 0x0003, the nanosecond
    since-boot capture clock). exiftool can't write it, so we binary-patch the
    int64 in place. Two real photos never share a RunTimeValue, so leaving the
    template's would cluster every variant. Plausible uptime: 1h–72h."""
    try:
        cur = subprocess.run(["exiftool", "-s3", "-RunTimeValue", str(dst)],
                             capture_output=True, text=True).stdout.strip()
        if not cur.lstrip("-").isdigit():
            return
        old = int(cur)
        new = rng.randint(3600, 259200) * 1_000_000_000 + rng.randint(0, 999_999_999)
        d = bytearray(dst.read_bytes())
        for packer in (">q", "<q"):                 # EXIF byte order (MM here, but be safe)
            ob = struct.pack(packer, old)
            idx = d.find(ob)
            if idx >= 0:
                d[idx:idx + 8] = struct.pack(packer, new)
                dst.write_bytes(bytes(d))
                return
    except Exception:
        pass


def write_photo_metadata(dst: Path, params: dict,
                         gps: Optional[tuple] = None) -> None:
    """Copy the full iPhone 17 EXIF/MakerNote/ICC from the template, then
    override every per-shot field. gps = (lat, lon, alt) decimals or None."""
    if not PHOTO_TEMPLATE.exists():
        raise RuntimeError(f"iPhone template missing: {PHOTO_TEMPLATE}")

    # 1) clone the authentic metadata block (EXIF + Apple MakerNote + ICC)
    r = subprocess.run(
        ["exiftool", "-overwrite_original", "-m",
         "-tagsFromFile", str(PHOTO_TEMPLATE), "-all:all", "-icc_profile",
         str(dst)],
        capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"exiftool clone failed: {r.stderr[-400:]}")

    dt = _random_photo_date(params["_dt_rng"]) if "_dt_rng" in params else _random_photo_date(random.Random())
    local = dt.strftime("%Y:%m:%d %H:%M:%S")
    offset = dt.strftime("%z"); offset = offset[:3] + ":" + offset[3:]   # +0200 → +02:00
    subsec = f"{dt.microsecond // 1000:03d}"
    exp = params["exposure"]
    exp_str = f"1/{round(1/exp)}" if exp < 1 else str(exp)
    tv_apex = round(math.log2(1.0 / exp), 6) if exp > 0 else 0
    w, h = params["_out_w"], params["_out_h"]
    rng = random.Random()

    args = [
        # identity / dimensions (fixed to the real output)
        f"-IFD0:ModifyDate={local}",
        f"-ExifIFD:DateTimeOriginal={local}",
        f"-ExifIFD:CreateDate={local}",
        f"-OffsetTime={offset}", f"-OffsetTimeOriginal={offset}", f"-OffsetTimeDigitized={offset}",
        f"-SubSecTimeOriginal={subsec}", f"-SubSecTimeDigitized={subsec}",
        f"-ExifImageWidth={w}", f"-ExifImageHeight={h}",
        "-IFD0:Orientation#=1",                              # we baked it upright
        # SubjectArea is an AF box in PIXEL coords — the donor's points belong to
        # an 8064×6048 frame and would fall outside our image (a dead giveaway).
        # Re-anchor it to a plausible centred region of the actual output.
        (f"-SubjectArea={int(w*rng.uniform(0.4,0.6))} {int(h*rng.uniform(0.35,0.55))} "
         f"{int(w*rng.uniform(0.25,0.4))} {int(h*rng.uniform(0.18,0.3))}"),
        # NB: LensInfo is left as cloned from the template (standard 24MP reports
        # the single wide lens "5.96mm f/1.6"; ProRAW reported the dual range) —
        # overriding it would desync from the template's capture type.
        # exposure (per-shot)
        f"-ISO={params['iso']}",
        f"-ExposureTime={exp_str}",
        f"-ShutterSpeedValue={tv_apex}",
        f"-BrightnessValue={params['brightness']}",
        # Apple MakerNote (per-shot)
        f"-Apple:PhotoIdentifier={params['uuid']}",
        f"-Apple:ColorTemperature={params['color_temp']}",
        f"-Apple:AccelerationVector={_random_accel(rng)}",
        f"-Apple:AETarget={rng.randint(180, 220)}",
        f"-Apple:AEAverage={rng.randint(150, 190)}",
        f"-Apple:SignalToNoiseRatio={round(rng.uniform(28, 40), 6)}",
        f"-Apple:FocusPosition={rng.randint(80, 130)}",
        f"-Apple:RunTimeValue={rng.randint(40_000_000_000_000, 50_000_000_000_000)}",
    ]
    if gps:
        lat, lon, alt = gps
        utc = dt.astimezone(timezone.utc)
        heading = round(rng.uniform(0, 359.999), 6)        # compass bearing
        args += [
            f"-GPSLatitude={abs(lat)}",  f"-GPSLatitudeRef={'N' if lat>=0 else 'S'}",
            f"-GPSLongitude={abs(lon)}", f"-GPSLongitudeRef={'E' if lon>=0 else 'W'}",
            f"-GPSAltitude={abs(alt)}",  f"-GPSAltitudeRef={'0' if alt>=0 else '1'}",
            f"-GPSHPositioningError={round(rng.uniform(4,15),6)}",
            f"-GPSDateStamp={utc.strftime('%Y:%m:%d')}",
            f"-GPSTimeStamp={utc.strftime('%H:%M:%S')}",
            "-GPSSpeedRef=km/h", f"-GPSSpeed={round(rng.uniform(0.0,1.5),6)}",
            "-GPSImgDirectionRef=True North",  f"-GPSImgDirection={heading}",
            "-GPSDestBearingRef=True North",   f"-GPSDestBearing={heading}",
        ]
    else:
        args += ["-GPS:all="]   # ensure no GPS leaks from the (no-gps) template

    r = subprocess.run(["exiftool", "-overwrite_original", "-m", *args, str(dst)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"exiftool override failed: {r.stderr[-400:]}")

    # 2) randomise the RunTimeValue (exiftool can't write it)
    _patch_runtime_value(dst, rng)

    # 3) regenerate the EXIF thumbnail from the real image
    thumb = _make_thumbnail(dst)
    if thumb:
        subprocess.run(["exiftool", "-overwrite_original", "-m",
                        f"-ThumbnailImage<={thumb}", str(dst)],
                       capture_output=True, text=True)
        thumb.unlink(missing_ok=True)

# ═════════════════════════════════════════════════════════════════════════════
#  GATEKEEPER  (PDQ + binary uniqueness for stills)
# ═════════════════════════════════════════════════════════════════════════════

class PhotoGatekeeper:
    def __init__(self, source_path: Optional[Path] = None):
        self._sha = set(); self._md5 = set(); self._pdqs = []
        self._lock = threading.Lock()
        self._min_pair = 256
        self._src_pdq = _pdq_image(Path(source_path)) if source_path else None

    def validate(self, path: Path, slot: int) -> tuple:
        if not path.exists() or path.stat().st_size == 0:
            return False, "missing"
        h = file_hashes(path)
        pq = _pdq_image(path)
        with self._lock:
            if h["sha256"] in self._sha: return False, "sha dup"
            if h["md5"] in self._md5:    return False, "md5 dup"
            if pq is not None:
                for ps, pf in self._pdqs:
                    d = _pdq_dist(pq[0], pf[0])
                    if d < PDQ_MIN_DISTANCE:
                        return False, f"PDQ {d} < {PDQ_MIN_DISTANCE} vs slot {ps}"
                for _, pf in self._pdqs:
                    self._min_pair = min(self._min_pair, _pdq_dist(pq[0], pf[0]))
                self._pdqs.append((slot, pq))
            self._sha.add(h["sha256"]); self._md5.add(h["md5"])
        return True, "ok"

    def report(self) -> dict:
        with self._lock:
            n = len(self._pdqs)
            vs_src = None
            if self._src_pdq is not None and self._pdqs:
                vs_src = min(_pdq_dist(pf[0], self._src_pdq[0]) for _, pf in self._pdqs)
            return {"count": n, "min_pair": self._min_pair if n >= 2 else None,
                    "min_vs_source": vs_src, "threshold": PDQ_MIN_DISTANCE,
                    "enabled": HAS_PDQ and n > 0}

# ═════════════════════════════════════════════════════════════════════════════
#  CITIES / GPS
# ═════════════════════════════════════════════════════════════════════════════

def _pick_city_gps(cities: list, rng: random.Random):
    if not cities:
        return None
    c = rng.choice(cities)
    lat = c["lat"] + rng.uniform(-0.00072, 0.00072)
    lon = c["lon"] + rng.uniform(-0.00072, 0.00072)
    alt = c.get("alt", 50) + rng.uniform(-3.0, 3.0)
    return (lat, lon, alt)

# ═════════════════════════════════════════════════════════════════════════════
#  METADATA CHECKER  (validation report)
# ═════════════════════════════════════════════════════════════════════════════

def check_photo_metadata(path: str) -> str:
    """Human-readable authenticity report for a generated photo."""
    p = Path(path)
    if not p.exists():
        return "File not found."
    import json as _json
    r = subprocess.run(["exiftool", "-j", "-G", "-n", str(p)],
                       capture_output=True, text=True)
    try:
        d = _json.loads(r.stdout)[0]
    except Exception:
        return "Could not read metadata."

    def g(*keys, default="—"):
        for k in keys:
            for kk, v in d.items():
                if kk.lower().endswith(k.lower()):
                    return str(v)
        return default

    dqt_ok  = _extract_dqt_tables(p) == _extract_dqt_tables(PHOTO_TEMPLATE)
    icc     = g("ProfileDescription")
    has_gps = g("GPSLatitude", default="") not in ("", "—")
    checks = [
        ("Make = Apple",            g("Make") == "Apple"),
        ("Model = iPhone 17",       "iPhone 17" in g("Model")),
        ("Software present",        g("Software") != "—"),
        ("HostComputer = iPhone",   "iPhone" in g("HostComputer")),
        ("LensModel present",       "iPhone 17" in g("LensModel")),
        ("DateTimeOriginal present",g("DateTimeOriginal") != "—"),
        ("SubSecTimeOriginal",      g("SubSecTimeOriginal") != "—"),
        ("OffsetTimeOriginal",      g("OffsetTimeOriginal") != "—"),
        ("ICC = Display P3",        "Display P3" in icc),
        ("ColorSpace Uncalibrated", g("ColorSpace") in ("65535", "Uncalibrated")),
        ("Apple MakerNote present", g("MakerNoteVersion") != "—"),
        ("PhotoIdentifier present", g("PhotoIdentifier") != "—"),
        ("AccelerationVector",      g("AccelerationVector") != "—"),
        ("DQT = iPhone (byte-id)",  dqt_ok),
        ("JFIF present",            g("JFIFVersion") != "—"),
        ("4:2:0 subsampling",       "2 2" in g("YCbCrSubSampling") or g("YCbCrSubSampling")=="—"),
    ]
    lines = ["═"*52, f" {p.name}", "═"*52, "",
             f"  Make/Model   : {g('Make')} / {g('Model')}",
             f"  Software     : {g('Software')}",
             f"  Lens         : {g('LensModel')}",
             f"  Date         : {g('DateTimeOriginal')}.{g('SubSecTimeOriginal')} {g('OffsetTimeOriginal')}",
             f"  ISO/Exp/F    : {g('ISO')} / {g('ExposureTime')} / f{g('FNumber')}",
             f"  ICC          : {icc}",
             f"  PhotoID      : {g('PhotoIdentifier')}",
             f"  RunTimeValue : {g('RunTimeValue')}",
             f"  GPS          : {'yes' if has_gps else 'none'}",
             f"  Size         : {g('ImageWidth','ExifImageWidth')}x{g('ImageHeight','ExifImageHeight')}",
             "", " VALIDATION"]
    for label, ok in checks:
        lines.append(f"   {'✅' if ok else '❌'}  {label}")
    allok = all(ok for _, ok in checks)
    lines += ["", f" {'✅  Authentic iPhone 17 photo' if allok else '⚠️   Some checks failed'}", "═"*52]
    return "\n".join(lines)

# ═════════════════════════════════════════════════════════════════════════════
#  BATCH
# ═════════════════════════════════════════════════════════════════════════════

def photo_batch(src_str: str, out_dir: str, count: int, prefix: str,
                cities: list, enable_flip: bool = False,
                start_index: int = 1,
                progress_cb=None, log_cb=None, should_cancel=None) -> dict:
    """Generate `count` unique iPhone-17 photo variants of one source.

    UI integration hooks (all optional, mirror the video api_server):
      progress_cb(done:int, total:int)  — called after each slot finishes
      log_cb(msg:str)                   — human-readable progress line
      should_cancel() -> bool           — polled to abort early (cooperative)
      start_index                       — first filename number (for continuous
                                          numbering across several source photos)

    Returns {accepted, total, failed, pdq, out}. Filenames: prefix_NNN.jpg.
    """
    from concurrent.futures import as_completed
    src = Path(src_str); out_p = Path(out_dir); out_p.mkdir(parents=True, exist_ok=True)
    pad = len(str(start_index + count - 1))
    gk = PhotoGatekeeper(source_path=src)
    ok = 0; failed = []
    done_lock = threading.Lock(); done = [0]
    cancelled = {"v": False}

    def _do(slot: int) -> bool:
        if cancelled["v"]:
            return False
        dst_fin = out_p / f"{prefix}_{slot:0{pad}d}.jpg"
        rng = random.Random()
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if cancelled["v"]:
                return False
            dst_tmp = out_p / f".tmp_{slot:0{pad}d}_{attempt}.jpg"
            try:
                params = _plan_photo(rng, enable_flip)
                params["_dt_rng"] = rng
                make_photo_variant(src, dst_tmp, params=params)
                gps = _pick_city_gps(cities, rng)
                write_photo_metadata(dst_tmp, params, gps)
            except Exception:
                dst_tmp.unlink(missing_ok=True); continue
            # Validate on the FINAL file (PDQ on pixels + SHA/MD5 on final bytes)
            passed, _ = gk.validate(dst_tmp, slot)
            if not passed:
                dst_tmp.unlink(missing_ok=True); continue
            dst_tmp.rename(dst_fin)
            return True
        return False

    slots = range(start_index, start_index + count)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(_do, s): s for s in slots}
        for fut in as_completed(futures):
            slot = futures[fut]
            res = fut.result()
            with done_lock:
                done[0] += 1
                if res:
                    ok += 1
                    if log_cb: log_cb(f"✅ {done[0]}/{count} créée")
                else:
                    failed.append(slot)
                    if log_cb: log_cb(f"❌ {done[0]}/{count} échouée ({MAX_ATTEMPTS} essais)")
                if progress_cb: progress_cb(done[0], count)
            if should_cancel and should_cancel():
                cancelled["v"] = True

    rep = gk.report()
    return {"accepted": ok, "total": count, "failed": failed, "pdq": rep,
            "out": str(out_p.resolve())}


# ═════════════════════════════════════════════════════════════════════════════
#  CLI
# ═════════════════════════════════════════════════════════════════════════════

def _load_cities(path: Optional[str]):
    import json
    p = Path(path) if path else (_HERE / "cities.json")
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []

def main():
    import argparse
    try:
        sys.stdout.reconfigure(encoding="utf-8")   # Windows console emoji-safe
    except Exception:
        pass
    ap = argparse.ArgumentParser(
        description="Produce N unique iPhone-17-authentic JPEG variants of a photo.")
    ap.add_argument("input",                          help="Source image (jpg/png/heic/…)")
    ap.add_argument("-n", "--count",   type=int, default=5,        help="Variants  [5]")
    ap.add_argument("-o", "--out-dir", default="photo_variants",   help="Output folder")
    ap.add_argument("-p", "--prefix",  default="img",              help="Filename prefix  [img]")
    ap.add_argument("--flip",   action="store_true", help="Horizontal mirror (×2; text-free only)")
    ap.add_argument("--no-gps", action="store_true", help="Do not write GPS")
    ap.add_argument("--cities", default=None,         help="cities.json path")
    a = ap.parse_args()

    if not HAS_PDQ:
        print("  WARN: pdqhash/numpy not installed — uniqueness gate degraded.")
    if not PHOTO_TEMPLATE.exists():
        sys.exit(f"  ERROR: template missing: {PHOTO_TEMPLATE}")
    cities = [] if a.no_gps else _load_cities(a.cities)
    print(f"  Source : {a.input}\n  Output : {a.out_dir}/  ({a.count} variants)\n"
          f"  Flip   : {a.flip}   GPS pool: {len(cities)} cities\n")
    res = photo_batch(a.input, a.out_dir, a.count, a.prefix, cities,
                      enable_flip=a.flip,
                      log_cb=lambda m: print("   " + m))
    print(f"\n  Result : {res['accepted']}/{res['total']} accepted")
    if res["failed"]:
        print(f"  Failed : {res['failed']}")
    if res["pdq"].get("min_pair") is not None:
        print(f"  PDQ    : min pair Hamming = {res['pdq']['min_pair']} "
              f"(threshold {res['pdq']['threshold']})")
    print(f"  Output : {res['out']}")


if __name__ == "__main__":
    main()
