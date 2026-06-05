#!/usr/bin/env python3
"""shared.py — UI-agnostic helpers used by api_server.py:
dependency status, city pool, and the video metadata checker. No UI deps."""

import json
import shutil
import struct
import subprocess
from pathlib import Path

from video_uniquifier import HAS_PIL, HAS_PDQ, PDQ_MIN_DISTANCE, _HEVC_ENCODER

# ═══════════════════════════ CITIES ═══════════════════════════

def _load_cities():
    p = Path(__file__).parent / "cities.json"
    if not p.exists():
        return [], []
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    return [c["name"] for c in data], data

ALL_CITY_NAMES, ALL_CITY_DATA = _load_cities()

def _filter_cities(selected):
    return [c for c in ALL_CITY_DATA if c["name"] in selected]

# ═══════════════════════════ DEPENDENCY CHECK ═══════════════════════════

def _check_deps():
    issues = []
    for exe in ("ffmpeg", "ffprobe", "exiftool"):
        if shutil.which(exe) is None:
            issues.append(f"❌  {exe} not found in PATH")
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-encoders"], capture_output=True, text=True)
        if "libx265" not in r.stdout:
            issues.append("❌  ffmpeg missing libx265 — download the full build from gyan.dev")
    if not HAS_PIL:
        issues.append("⚠️  Pillow not installed — perceptual hash disabled  (pip install Pillow)")
    if HAS_PDQ:
        issues.append(f"✅  PDQ uniqueness active (Meta 256-bit hash, threshold {PDQ_MIN_DISTANCE})")
    else:
        issues.append("⚠️  pdqhash not installed — using weak 64-bit dHash  (pip install pdqhash numpy)")
    encoder_label = {
        "hevc_nvenc": "✅  GPU encoder: NVIDIA NVENC (fast)",
        "hevc_amf":   "✅  GPU encoder: AMD AMF (fast)",
        "libx265":    "⚠️  GPU encoder not found — using CPU x265 (slower)",
    }.get(_HEVC_ENCODER, _HEVC_ENCODER)
    issues.append(encoder_label)
    return "\n".join(issues) if issues else f"✅  All dependencies found\n{encoder_label}"

DEPS_STATUS = _check_deps()

# ═══════════════════════════ METADATA CHECKER ═══════════════════════════

_TOOL_KEYWORDS = ("lavf", "libavformat", "libav", "exiftool", "mp4box", "gpac", "handbrake")


def _find_atom(buf, fcc, start, end):
    off = start
    while off < end - 8:
        sz = struct.unpack(">I", buf[off:off + 4])[0]
        if buf[off + 4:off + 8] == fcc:
            return off, sz
        if sz < 8:
            break
        off += sz
    return -1, 0


def _parse_meta_keys(meta: bytes, meta_sz: int) -> dict:
    """Decode keys+ilst inside a meta atom. Returns {full_key_name: value}."""
    if meta[12:16] == b"hdlr":
        hdr = 8
    elif meta[16:20] == b"hdlr":
        hdr = 12
    else:
        return {}

    keys_off, keys_sz = _find_atom(meta, b"keys", hdr, meta_sz)
    ilst_off, ilst_sz = _find_atom(meta, b"ilst", hdr, meta_sz)
    if keys_off < 0 or ilst_off < 0:
        return {}

    keys_atom = meta[keys_off:keys_off + keys_sz]
    key_list = []
    off = 16
    while off < keys_sz:
        entry_sz = struct.unpack(">I", keys_atom[off:off + 4])[0]
        if entry_sz < 8 or off + entry_sz > keys_sz:
            break
        key_name = keys_atom[off + 8:off + entry_sz].decode("utf-8", "replace")
        key_list.append(key_name)
        off += entry_sz

    ilst_atom = meta[ilst_off:ilst_off + ilst_sz]
    result = {}
    off = 8
    while off < ilst_sz:
        entry_sz = struct.unpack(">I", ilst_atom[off:off + 4])[0]
        if entry_sz < 16 or off + entry_sz > ilst_sz:
            break
        key_idx = struct.unpack(">I", ilst_atom[off + 4:off + 8])[0]
        data_sz = struct.unpack(">I", ilst_atom[off + 8:off + 12])[0]
        dtype = struct.unpack(">I", ilst_atom[off + 16:off + 20])[0]
        value_b = bytes(ilst_atom[off + 24:off + 8 + data_sz])

        if 1 <= key_idx <= len(key_list):
            name = key_list[key_idx - 1]
            try:
                if dtype == 1:
                    val = value_b.decode("utf-8", "replace")
                elif dtype == 22:
                    val = int.from_bytes(value_b, "big")
                elif dtype == 21:
                    val = int.from_bytes(value_b, "big", signed=True)
                elif dtype == 23 and len(value_b) == 4:
                    val = struct.unpack(">f", value_b)[0]
                elif dtype == 77 and len(value_b) == 4:
                    val = struct.unpack(">I", value_b)[0]
                else:
                    val = value_b.hex()
                result[name] = (val, dtype)
            except Exception:
                pass
        off += entry_sz
    return result


def _read_qt_keys(path: Path) -> dict:
    """Read GLOBAL moov/meta keys. Returns {key_name: value_only} for back-compat
    with check_metadata_ui (drops the dtype, which is now in _read_all_keys)."""
    all_meta = _read_all_keys(path)
    return {k: v for k, (v, _) in all_meta.get("global", {}).items()}


def _read_all_keys(path: Path) -> dict:
    """Read BOTH global moov/meta keys AND video-track meta keys.
    Returns: {'global': {key: (value, dtype)}, 'track': {key: (value, dtype)}}.
    """
    try:
        raw = path.read_bytes()
    except Exception:
        return {"global": {}, "track": {}}

    moov_off, moov_sz = _find_atom(raw, b"moov", 0, len(raw))
    if moov_off < 0:
        return {"global": {}, "track": {}}
    moov = raw[moov_off:moov_off + moov_sz]

    # Global moov/meta
    global_keys = {}
    meta_off, meta_sz = _find_atom(moov, b"meta", 8, moov_sz)
    if meta_off >= 0:
        global_keys = _parse_meta_keys(moov[meta_off:meta_off + meta_sz], meta_sz)

    # Video track meta — walk into first video trak
    track_keys = {}
    CONT = {b"trak", b"mdia", b"minf", b"stbl", b"udta", b"meta", b"ilst", b"edts"}
    def find_desc(buf, target, start, end):
        off = start
        while off < end - 8:
            sz = struct.unpack(">I", buf[off:off + 4])[0]
            if buf[off + 4:off + 8] == target:
                return off, sz
            if buf[off + 4:off + 8] in CONT and sz > 8:
                skip = 4 if buf[off + 4:off + 8] == b"meta" else 0
                r, rs = find_desc(buf, target, off + 8 + skip, off + sz)
                if r >= 0:
                    return r, rs
            if sz < 8:
                break
            off += sz
        return -1, 0

    off = 8
    while off < moov_sz - 8:
        sz = struct.unpack(">I", moov[off:off + 4])[0]
        if moov[off + 4:off + 8] == b"trak":
            h, _ = find_desc(moov, b"hdlr", off + 8, off + sz)
            if h >= 0 and moov[h + 16:h + 20] == b"vide":
                m, ms = find_desc(moov, b"meta", off + 8, off + sz)
                if m >= 0:
                    track_keys = _parse_meta_keys(moov[m:m + ms], ms)
                break
        if sz < 8:
            break
        off += sz

    return {"global": global_keys, "track": track_keys}


def check_metadata_ui(video_file):
    if not video_file:
        return "No file selected."
    path = Path(video_file if isinstance(video_file, str) else video_file.name)
    if not path.exists():
        return "File not found."

    result = subprocess.run(
        ["exiftool", "-api", "LargeFileSupport=1", "-j", str(path)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        return f"exiftool error:\n{result.stderr}"

    try:
        data = json.loads(result.stdout)[0]
    except Exception:
        return "Could not parse metadata."

    def g(*keys):
        for key in keys:
            for k, v in data.items():
                if k.lower().endswith(key.lower()):
                    return str(v)
        return "—"

    # Exclude exiftool's own version info from signature scan (false positive otherwise)
    scan_data = {k: v for k, v in data.items() if not k.lower().startswith("exiftool")}
    sig_hits  = [(k, str(v)[:120]) for k, v in scan_data.items()
                 if any(kw in str(v).lower() for kw in _TOOL_KEYWORDS)]
    sig_found = bool(sig_hits)

    # Read BOTH global and video-track QuickTime Keys directly
    all_keys = _read_all_keys(path)
    global_keys = all_keys["global"]
    track_keys  = all_keys["track"]

    def G(name): return global_keys.get(name, (None, None))[0]
    def T(name): return track_keys.get(name, (None, None))[0]

    # Real iPhone keys in EXACT order (calibrated against iPhone 17 references):
    has_gps_key = "com.apple.quicktime.location.ISO6709" in global_keys
    if has_gps_key:
        APPLE_GLOBAL = [
            "com.apple.quicktime.location.accuracy.horizontal",
            "com.apple.quicktime.full-frame-rate-playback-intent",
            "com.apple.quicktime.location.ISO6709",
            "com.apple.quicktime.make",
            "com.apple.quicktime.model",
            "com.apple.quicktime.software",
            "com.apple.quicktime.creationdate",
        ]
    else:
        APPLE_GLOBAL = [
            "com.apple.quicktime.full-frame-rate-playback-intent",
            "com.apple.quicktime.make",
            "com.apple.quicktime.model",
            "com.apple.quicktime.software",
            "com.apple.quicktime.creationdate",
        ]
    APPLE_TRACK = [
        "com.apple.quicktime.camera.lens_model",
        "com.apple.quicktime.camera.focal_length.35mm_equivalent",
        "com.apple.quicktime.camera.lens_irisfnumber",
        "com.apple.quicktime.apple-maker-note.74",
        "com.apple.quicktime.apple-maker-note.97",
    ]
    # Validate key COUNT and ORDER match Apple's exact pattern
    actual_global_keys = list(global_keys.keys())
    global_order_ok = actual_global_keys == APPLE_GLOBAL
    actual_track_keys = list(track_keys.keys())
    track_order_ok = actual_track_keys == APPLE_TRACK
    no_extra_globals = len(actual_global_keys) == len(APPLE_GLOBAL)
    no_extra_tracks = len(actual_track_keys) == len(APPLE_TRACK)

    pasp_str = g("PixelAspectRatio")

    # ── Forensic checks: raw byte inspection of the actual file ──────────────
    try:
        file_bytes = path.read_bytes()
    except Exception:
        file_bytes = b""

    # ftyp major brand must be Apple's "qt  "
    ftyp_idx = file_bytes.find(b"ftyp")
    ftyp_major_ok = (ftyp_idx >= 0 and
                     file_bytes[ftyp_idx + 4:ftyp_idx + 8] == b"qt  ")
    # Apple writes a `free` atom (~2352 bytes) at end of file — check presence
    free_present = b"free" in file_bytes[-4096:]
    # Apple writes `tapt` (Track Aperture Mode) inside video trak
    tapt_present = b"tapt" in file_bytes
    # CompressorName must be clean (no "Lavc" / "x265" / etc.)
    compressor_name = g("CompressorName")
    compressor_clean = compressor_name == "—" or compressor_name.strip().upper() in (
        "HEVC", "H.265", "H265"
    )
    # Handler names must be Apple-canonical. Every real-iPhone handler name
    # starts with "Core Media" (Video/Audio/Metadata/Data Handler). ffmpeg
    # writes "VideoHandler"/"SoundHandler"/"DataHandler"; exiftool leaves its
    # own signature. Clean iff empty or starts with "Core Media".
    handler_name = g("HandlerName", "HandlerDescription")
    handler_clean = (handler_name in ("—", "") or
                     handler_name.strip().lower().startswith("core media"))
    # AAC bitrate should be in iPhone range (≤ 200k)
    audio_br_raw = g("AudioBitrate")
    audio_br_ok = True
    if audio_br_raw not in ("—", ""):
        try:
            br_k = float(audio_br_raw.split()[0])
            if "Mbps" in audio_br_raw or "M" in audio_br_raw.split()[-1].upper():
                br_k *= 1000
            audio_br_ok = br_k <= 200
        except Exception:
            audio_br_ok = True

    # Date format check — ISO 8601 with dashes (Apple) vs colons (exiftool)
    creation_iso = G("com.apple.quicktime.creationdate") or ""
    iso8601_ok = bool(creation_iso and "-" in creation_iso[:10] and "T" in creation_iso)

    # FullFrameRatePlaybackIntent must be 1 (real iPhone value)
    ffr_intent = G("com.apple.quicktime.full-frame-rate-playback-intent")
    ffr_ok = ffr_intent == 1

    # GPS precision: lat/lon should have 4-decimal precision (Apple format)
    iso6709 = G("com.apple.quicktime.location.ISO6709") or ""
    gps_ok = iso6709 == "" or iso6709.endswith("/") and "." in iso6709

    # Validate against real-iPhone ground truth
    checks = []
    checks.append(("ftyp major brand = qt",        ftyp_major_ok))
    checks.append(("CompressorName = HEVC",        compressor_clean))
    checks.append(("meta/hdlr name clean",         handler_clean))
    checks.append(("AAC bitrate ≤ 200 kbps",       audio_br_ok))
    checks.append(("no pasp (matches iPhone 4K)",  pasp_str == "—"))
    checks.append(("tapt atom in video trak",      tapt_present))
    checks.append(("free atom at end of file",     free_present))
    checks.append(("No tool signatures",           not sig_found))
    expected_count = 7 if has_gps_key else 5
    checks.append((f"Global keys count = {expected_count}", no_extra_globals))
    checks.append(("Global keys in Apple order",   global_order_ok))
    checks.append(("Track keys count = 5",         no_extra_tracks))
    checks.append(("Track keys in Apple order",    track_order_ok))
    checks.append(("FullFrameRatePlaybackIntent=1", ffr_ok))
    checks.append(("CreationDate ISO 8601 format", iso8601_ok))
    if has_gps_key:
        checks.append(("GPS ISO 6709 format",      gps_ok))

    check_lines = [f"   {'✅' if ok else '❌'}  {label}" for label, ok in checks]
    if sig_found:
        for k, v in sig_hits[:3]:
            check_lines.append(f"      ↳  {k}: {v}")
    all_ok = all(ok for _, ok in checks)

    lines = [
        "═" * 60,
        f" {path.name}",
        "═" * 60,
        "",
        f" GLOBAL KEYS  (moov/meta — {expected_count} expected)",
        f"   Make                       : {G('com.apple.quicktime.make') or '—'}",
        f"   Model                      : {G('com.apple.quicktime.model') or '—'}",
        f"   Software (iOS)             : {G('com.apple.quicktime.software') or '—'}",
        f"   CreationDate               : {creation_iso or '—'}",
        f"   Location ISO 6709          : {iso6709 or '—'}",
        f"   LocationAccuracyHorizontal : {G('com.apple.quicktime.location.accuracy.horizontal') or '—'}",
        f"   FullFrameRatePlaybackIntent: {ffr_intent if ffr_intent is not None else '—'}",
        "",
        " TRACK KEYS  (moov/trak[video]/meta — 5 expected)",
        f"   Lens model      : {T('com.apple.quicktime.camera.lens_model') or '—'}",
        f"   35mm equivalent : {T('com.apple.quicktime.camera.focal_length.35mm_equivalent') or '—'}",
        f"   F-Number string : {T('com.apple.quicktime.camera.lens_irisfnumber') or '—'}",
        f"   Apple-maker-74  : {T('com.apple.quicktime.apple-maker-note.74') if 'com.apple.quicktime.apple-maker-note.74' in track_keys else '—'}",
        f"   Apple-maker-97  : {T('com.apple.quicktime.apple-maker-note.97') if 'com.apple.quicktime.apple-maker-note.97' in track_keys else '—'}",
        "",
        " STRUCTURE",
        f"   Codec           : {g('CompressorID', 'CompressorName', 'VideoCodecID', 'VideoCodecName', 'VideoCodec', 'Codec')}",
        f"   CompressorName  : {compressor_name}",
        f"   Pixel AR        : {pasp_str}",
        f"   Duration        : {g('Duration', 'MediaDuration', 'TrackDuration')}",
        f"   ftyp brand      : {'qt  ' if ftyp_major_ok else '⚠ ' + (file_bytes[ftyp_idx+4:ftyp_idx+8].decode('ascii','replace') if ftyp_idx >= 0 else '?')}",
        f"   meta/hdlr name  : {handler_name if handler_name not in ('—','') else '(empty)'}",
        f"   Audio bitrate   : {audio_br_raw}",
        "",
        " VALIDATION",
        *check_lines,
        "",
        f" {'✅  Authentic iPhone metadata' if all_ok else '⚠️   Some checks failed — review above'}",
        "═" * 60,
    ]
    return "\n".join(lines)
