import csv
import math
import os
import re
import string
import subprocess
import threading
import time
from collections import Counter
from datetime import datetime, timedelta

import cv2
import imageio_ffmpeg
import numpy as np
from ultralytics import YOLO

# ===================== PENGATURAN =====================
SOURCE = "video_uji18.mp4"    # 0 = webcam, atau path video / URL RTSP

# --- Model ---
MODEL_PATH = "yolo26n.pt"     # model untuk ORANG (dilacak setiap frame)
BAG_MODEL_PATH = "yolo26s.pt" # model untuk TAS. Lebih besar = lebih peka. Boleh diisi sama dengan MODEL_PATH
IMGSZ = 256                   # ukuran gambar untuk orang
BAG_IMGSZ = 640               # ukuran gambar untuk tas. Naikkan ke 960 bila tas kecil/jauh sering terlewat (lebih lambat)
BAG_EVERY = 2                 # deteksi tas setiap N frame (tas bergerak pelan; naikkan bila terlalu lambat)
DETECT_EVERY = 4              # jalankan person_model.track setiap N frame agar tidak slow-mo

# --- Ambang keyakinan ---
CONF_PERSON = 0.35            # ambang untuk orang BARU
CONF_PERSON_TRACKED = 0.20    # ambang lebih longgar untuk orang yang identitasnya sudah dikenal
CONF_BAG_MIN = 0.06           # ambang terendah tas yang masih dipertimbangkan
CONF_BAG_STRONG = 0.25        # tas dengan keyakinan >= ini dianggap yakin
PERSON_CLASS = 0
BAG_CLASSES = {24: "backpack", 26: "handbag", 28: "suitcase"}

# --- Kriteria jarak dan waktu per status ---
R_ATTEND = 2.0      # m. Penjaga <= ini  -> ATTENDED
R_ABANDON = 3.0     # m. Penjaga > ini   -> syarat ABANDONED
T_SUSPICIOUS = 5.0    # s.
T_ABANDONED = 10.0    # s.
T_PROX = 5.0          # s. Dekat tas selama ini -> jadi pemilik pengganti
CARRY_WINDOW = 1.5    # s. Tas baru bergerak + ada di dalam kotak orang
INSIDE_OWNER_S = 1.5  # s. Tas berada di dalam kotak seseorang selama ini -> orang itu pembawanya

# --- Kalibrasi jarak (piksel -> meter) ---
PERSON_HEIGHT_M = 1.7       # tinggi orang rata-rata
PIXELS_PER_METER = None     # None = pakai tinggi orang otomatis

# --- Pelacakan tas ---
MOVE_PX = 25          # geser > ini (piksel) = tas dianggap bergerak/dibawa
MATCH_PX = 120         # jarak maks (piksel) menyambung deteksi ke tas yang sudah ada
MATCH_IOU = 0.15      # atau tumpang tindih minimum dengan tas yang sudah ada
BAG_MEMORY_S = 60.0   # detik; tas tak terlihat selama ini baru dilupakan statusnya (ID-nya tetap dicadangkan)
GHOST_DRAW = 8.0      # detik; kotak tas yang sesaat tak terdeteksi tetap digambar
BAG_CONFIRM_S = 1.0   # s. tas baru diberi ID setelah terdeteksi selama ini di tempat yang sama
BAG_WEAK_WEIGHT = 0.5 # deteksi lemah (keyakinan rendah dan tidak di badan orang) dihitung seperempat, jadi butuh ~4x lebih lama
BAG_DUP_IOU = 0.5     # dua kotak tas yang menumpuk >= ini dianggap tas yang sama
BAG_MIN_PX = 8        # kotak tas lebih kecil dari ini (lebar atau tinggi) diabaikan
BAG_MAX_FRAC = 0.35   # kotak tas lebih besar dari ini x luas layar diabaikan

# --- Kesinambungan identitas orang (mengatasi identity switch) ---
LOCK_PERSON_ID = True           # True = ID orang dikunci pada tempatnya; ID mentah yang melompat jauh dilepas
LOCK_ANCHOR_H = 1.0             # radius penguncian, dalam satuan tinggi badan
LOCK_MIN_IOU = 0.15             # tumpang tindih minimum dengan kotak acuan untuk tetap mengunci ID
LOCK_AFTER_S = 0.25             # s. ID dikunci setelah terlihat selama ini
STATIONARY_ANCHOR_PX = 55.0     # batas geser (px) untuk menjaga jangkar tetap stabil saat duduk/diam
ANCHOR_ALPHA = 0.2              # seberapa cepat jangkar mengikuti orang yang bergerak (0-1)
TRACK_BUFFER_S = 3.0            # s. ByteTrack mengingat track yang hilang selama ini
RELINK_S = 0.0                  # 0.0 = tidak menyambung ulang ke orang yang sudah hilang agar ID tidak pernah tertukar ke orang lain
RELINK_DIST_H = 0.6             # jarak maks pusat kotak, dalam satuan tinggi badan
RELINK_SPEED_GAIN = 1.5         # tambahan jarak berdasarkan kecepatan terakhir
EDGE_PX = 10                    # orang yang terakhir terlihat menempel di tepi kiri/kanan layar dianggap keluar
RELINK_SIZE_TOL = 1.6           # rasio tinggi kotak lama vs baru
RELINK_IOU = 0.30               # kotak baru yang menumpuk >= ini dengan kotak acuan lama dianggap orang yang sama
OCC_OVERLAP = 0.15              # kotak yang tertutup orang lain >= ini dianggap terhalang
REF_STALE_S = 4.0               # s. kotak acuan tetap diperbarui bila terhalang selama ini
RELINK_SHRINK = 0.75            # kotak yang tingginya < ini x kotak acuan dianggap kotak sebagian
GHOST_PERSON_S = 2.5            # s. orang yang hilang sesaat tetap dihitung di posisi terakhirnya

# --- ID terkunci selama satu sesi ---
SESSION_S = 24 * 3600   # s. Selama sesi ini ID person dan tas TIDAK dipakai ulang; setelah itu direkap lalu direset
REPORT_DIR = "laporan"
PERSON_CONFIRM_S = 0.6  # s. orang baru diberi ID setelah terdeteksi selama ini
TENT_EXPIRE_S = 1.0     # s. kandidat yang tak terdeteksi selama ini dibuang
TENT_DIST_H = 0.5       # jarak maks antar deteksi kandidat orang, dalam satuan tinggi badan
DUP_IOU = 0.6           # kotak orang yang menumpuk >= ini dianggap deteksi ganda

# --- Pengenalan ulang orang yang kembali setelah lama pergi (EKSPERIMENTAL, bawaan MATI) ---
REID_ENABLED = False
REID_MIN = 0.985
REID_MARGIN = 0.01

DEBUG_PRINT = False

SAVE_DIR = "kejadian"
LOG_PATH = os.path.join(SAVE_DIR, "log_kejadian.csv")
LOG_ID_PATH = os.path.join(SAVE_DIR, "log_identitas.csv")
# =======================================================

STATES = {
    "ATTENDED": ("Dalam pengawasan", (0, 180, 0)),            # Hijau
    "TEMP_UNATTENDED": ("Terpisah sementara", (0, 216, 255)), # Kuning
    "SUSPICIOUS": ("Perlu perhatian", (0, 140, 255)),         # Oranye
    "ABANDONED": ("SECURITY ALERT", (0, 0, 230)),            # Merah
}
STATE_RANK = {"ATTENDED": 0, "TEMP_UNATTENDED": 1, "SUSPICIOUS": 2, "ABANDONED": 3}
STATE_BY_RANK = {v: k for k, v in STATE_RANK.items()}

PERSON_COLOR = (255, 140, 0)
BAG_COLOR = (0, 165, 255)
GRAY = (130, 130, 130)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _probe_stream_size(ffmpeg_exe, url, default_w=640, default_h=360, default_fps=12.0):
    try:
        p = subprocess.run(
            [
                ffmpeg_exe,
                "-user_agent", "Mozilla/5.0",
                "-i", url,
                "-t", "1",
                "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        m = re.search(r"(\d{2,4})x(\d{2,4})", p.stderr)
        w = int(m.group(1)) if m else default_w
        h = int(m.group(2)) if m else default_h
        fm = re.search(r"(\d+(?:\.\d+)?)\s*fps", p.stderr)
        fps = float(fm.group(1)) if fm else default_fps
        return w, h, fps
    except Exception:
        return default_w, default_h, default_fps


def _read_exact(pipe, nbytes):
    if pipe is None:
        return None
    chunks = []
    remaining = nbytes
    while remaining > 0:
        chunk = pipe.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class LatestFrameReader:
    def __init__(self, source, resolver=None, target_fps=12):
        self.source = source
        self.resolver = resolver
        self.target_fps = target_fps
        self.ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        self.lock = threading.Lock()
        self.latest_frame = None
        self.fps = float(target_fps)
        self.stop_event = threading.Event()
        self.proc = None
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _spawn(self, url):
        w, h, src_fps = _probe_stream_size(self.ffmpeg_exe, url, default_fps=self.target_fps)
        if w > 640:
            scale = 640 / w
            w = 640
            h = max(int(h * scale), 1)
        self.fps = min(float(src_fps or self.target_fps), float(self.target_fps))
        cmd = [
            self.ffmpeg_exe,
            "-loglevel", "error",
            "-fflags", "nobuffer",
            "-flags", "low_delay",
            "-user_agent", "Mozilla/5.0",
            "-i", url,
            "-vf", f"fps={self.target_fps},scale={w}:{h}",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-",
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        return w, h

    def _kill_proc(self):
        if self.proc is not None:
            try:
                self.proc.kill()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=2)
            except Exception:
                pass
            self.proc = None

    def _worker(self):
        url = self.source
        frame_bytes = 0
        w = h = 0
        while not self.stop_event.is_set():
            if self.proc is None or self.proc.poll() is not None:
                self._kill_proc()
                if callable(self.resolver):
                    refreshed = self.resolver()
                    if refreshed:
                        url = refreshed
                if not url:
                    time.sleep(2.0)
                    continue
                try:
                    w, h = self._spawn(url)
                    frame_bytes = w * h * 3
                except Exception:
                    time.sleep(2.5)
                    continue

            raw = _read_exact(self.proc.stdout, frame_bytes)
            if not raw:
                self._kill_proc()
                time.sleep(1.5)
                continue

            frame = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).copy()
            with self.lock:
                self.latest_frame = frame

    def read(self):
        with self.lock:
            frame = self.latest_frame
            self.latest_frame = None
        return (frame is not None), frame

    def release(self):
        self.stop_event.set()
        self._kill_proc()


def index_to_letter(idx):
    """Konversi indeks 0, 1, 2, ... menjadi A, B, C, ..., Z, AA, AB, ..."""
    chars = []
    n = max(int(idx), 0)
    while True:
        chars.append(string.ascii_uppercase[n % 26])
        n = n // 26 - 1
        if n < 0:
            break
    return "".join(reversed(chars))


def format_luggage_code(person_num, sub_idx):
    """Format ID tas mengikuti nomor person: misal 01(A), 01(B), atau 00(A) bila tanpa person."""
    p_num = max(int(person_num or 0), 0)
    return f"{p_num:02d}({index_to_letter(sub_idx)})"


class Bag:
    def __init__(self, key, code, person_num, box, label, t, owner):
        self.key = key
        self.code = code
        self.person_num = person_num
        self.box = box
        self.label = label
        self.first_seen = t
        self.last_seen = t
        self.last_upd = t
        self.anchor = center(box)
        self.last_move_t = -1e9
        self.owner = owner
        self.guardians = set()
        self.prox = {}
        self.unatt_since = None
        self.aband_since = None
        self.state = "ATTENDED"
        self.unatt_t = 0.0
        self.aband_t = 0.0
        self.d_guard = None
        self.link_pid = None
        self.alerted = False
        self.abandoned_clock = None
        self.review = None
        self.logged_state = None
        self.captured_states = set()
        self.state_snapshots = {}


def center(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def foot(b):
    return ((b[0] + b[2]) / 2.0, float(b[3]))


def dist_m(bag_box, person_box):
    cx, cy = center(bag_box)
    if person_box[0] <= cx <= person_box[2] and person_box[1] <= cy <= person_box[3]:
        return 0.0
    bx, by = foot(bag_box)
    px, py = foot(person_box)
    d_px = math.hypot(bx - px, by - py)
    if PIXELS_PER_METER:
        return d_px / PIXELS_PER_METER
    person_h = max(person_box[3] - person_box[1], 1.0)
    return d_px / (person_h / PERSON_HEIGHT_M)


def nearest(box, persons):
    """Orang terdekat dari tas."""
    best_id, best_key = None, (float("inf"), float("inf"))
    bx = center(box)[0]
    for pid, pbox in persons:
        key = (round(dist_m(box, pbox), 3), abs(bx - center(pbox)[0]))
        if key < best_key:
            best_id, best_key = pid, key
    return best_id, best_key[0]


def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(ix2 - ix1, 0.0) * max(iy2 - iy1, 0.0)
    union = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / union if union > 0 else 0.0


def covered_frac(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(ix2 - ix1, 0.0) * max(iy2 - iy1, 0.0)
    return inter / max((a[2] - a[0]) * (a[3] - a[1]), 1.0)


def point_in_box(p, b):
    return b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]


def appearance(frame, box):
    x1, y1, x2, y2 = [int(v) for v in box]
    w, h = x2 - x1, y2 - y1
    if w < 20 or h < 40:
        return None
    fh, fw = frame.shape[:2]
    ya, yb = max(int(y1 + 0.15 * h), 0), min(int(y1 + 0.55 * h), fh)
    xa, xb = max(int(x1 + 0.2 * w), 0), min(int(x2 - 0.2 * w), fw)
    if yb - ya < 8 or xb - xa < 8:
        return None
    c = frame[ya:yb:3, xa:xb:3, ::-1].reshape(-1, 3).astype(int) // 64
    hist = np.bincount(c[:, 0] * 16 + c[:, 1] * 4 + c[:, 2], minlength=64).astype(float)
    return hist / hist.sum()


class Tentative:
    def __init__(self, need_hits):
        self.need = max(1.0, float(need_hits))
        self.items = []

    def hit(self, box, t, radius, weight=1.0):
        cx, cy = center(box)
        best, found = radius, None
        for it in self.items:
            if it["t"] == t:
                continue
            d = math.hypot(cx - it["c"][0], cy - it["c"][1])
            if d < best:
                best, found = d, it
        if found is None:
            found = {"c": (cx, cy), "hits": 0.0, "t": t}
            self.items.append(found)
        found["c"], found["t"] = (cx, cy), t
        found["hits"] += weight
        if found["hits"] >= self.need:
            self.items.remove(found)
            return True
        return False

    def expire(self, t):
        self.items = [it for it in self.items if t - it["t"] <= TENT_EXPIRE_S]


class PersonMemory:
    def __init__(self, fps):
        self.raw2sid = {}
        self.locked_sids = set()
        self.ref = {}
        self.ref_t = {}
        self.anchor = {}
        self.seen_t = {}
        self.app = {}
        self.vel = {}
        self.samp = {}
        self.edge = {}
        self.records = {}
        self.next_sid = 0
        self.relinks = []
        self.tent = Tentative(round(PERSON_CONFIRM_S * fps))
        self._prev_t = None

    def known(self, raw_id):
        return raw_id in self.raw2sid

    def _rec(self, sid, t):
        return self.records.setdefault(
            sid, {"first_t": t, "last_t": t, "seen_s": 0.0, "relinks": 0, "reid": 0})

    def _match(self, box, t, sid):
        if RELINK_S <= 0:
            return None, "relink nonaktif (ID terkunci unik per orang)"
        elapsed = t - self.seen_t[sid]
        if elapsed <= 0:
            return None, "masih terlihat"
        if elapsed > RELINK_S:
            return None, f"sudah hilang {elapsed:.1f}s (batas {RELINK_S:g}s)"
        if self.edge.get(sid):
            return None, "terakhir terlihat di tepi layar (dianggap keluar)"
        rbox = self.ref[sid]
        lh = max(rbox[3] - rbox[1], 1.0)
        nh = max(box[3] - box[1], 1.0)
        ratio = nh / lh
        iou = box_iou(box, rbox)
        cx, cy = center(box)
        lx, ly = center(rbox)
        dist = math.hypot(cx - lx, cy - ly)
        allowed = lh * RELINK_DIST_H + RELINK_SPEED_GAIN * self.vel.get(sid, 0.0) * elapsed
        if iou < RELINK_IOU:
            if ratio > RELINK_SIZE_TOL or ratio < 1.0 / RELINK_SIZE_TOL:
                return None, f"ukuran beda (x{ratio:.1f})"
            if dist > allowed:
                return None, f"posisi terlalu jauh ({dist / lh:.1f}x tinggi badan)"
        cost = dist / allowed + abs(math.log(ratio)) + (1.0 - iou)
        return (cost, dist, elapsed), "cocok"

    def _reid(self, frame, box, t, used):
        if not REID_ENABLED or frame is None:
            return None
        a = appearance(frame, box)
        if a is None:
            return None
        scores = []
        for sid, ap in self.app.items():
            if sid in used or t - self.seen_t[sid] <= max(RELINK_S, 1.0):
                continue
            scores.append((float(np.sqrt(a * ap).sum()), sid))
        if not scores:
            return None
        scores.sort(reverse=True)
        best, sid = scores[0]
        second = scores[1][0] if len(scores) > 1 else 0.0
        if best >= REID_MIN and best - second >= REID_MARGIN:
            return sid, best, t - self.seen_t[sid]
        return None

    def resolve(self, dets, t, frame=None):
        dt = 0.0 if self._prev_t is None else min(max(t - self._prev_t, 0.0), 1.0)
        self._prev_t = t
        n_before = len(self.relinks)
        visible, used, fresh = [], set(), set()

        active_raw = {raw for raw, _ in dets}
        for stale_raw in [r for r in self.raw2sid if r not in active_raw]:
            del self.raw2sid[stale_raw]

        unique_dets = []
        for raw, box in dets:
            if any(box_iou(box, kb) >= DUP_IOU for _, kb in unique_dets):
                continue
            unique_dets.append((raw, box))

        claimed_indices = set()

        if LOCK_PERSON_ID and self.locked_sids:
            candidates = []
            for sid in sorted(self.locked_sids):
                if sid not in self.anchor or sid not in self.ref:
                    continue
                rbox = self.ref[sid]
                lh = max(rbox[3] - rbox[1], 1.0)
                radius = max(LOCK_ANCHOR_H * lh, 60.0)
                ax, ay = self.anchor[sid]
                for i, (raw, box) in enumerate(unique_dets):
                    cx, cy = center(box)
                    d = math.hypot(cx - ax, cy - ay)
                    iou = box_iou(box, rbox)
                    raw_match = (self.raw2sid.get(raw) == sid)
                    if d <= radius or iou >= LOCK_MIN_IOU or (raw_match and d <= radius * 1.35):
                        score = (d / max(radius, 1.0)) - (1.8 * iou) - (0.4 * raw_match)
                        candidates.append((score, sid, i))
            candidates.sort()
            for _, sid, i in candidates:
                if sid in used or i in claimed_indices:
                    continue
                raw, box = unique_dets[i]
                claimed_indices.add(i)
                used.add(sid)
                self.raw2sid[raw] = sid
                visible.append((sid, box))

        pending = []
        for i, (raw, box) in enumerate(unique_dets):
            if i in claimed_indices:
                continue
            sid = self.raw2sid.get(raw)
            if sid is not None and sid not in used and sid not in self.locked_sids:
                claimed_indices.add(i)
                used.add(sid)
                visible.append((sid, box))
            else:
                if sid is not None:
                    del self.raw2sid[raw]
                pending.append((raw, box))

        pairs = []
        if RELINK_S > 0:
            for pi, (raw, box) in enumerate(pending):
                for sid in self.seen_t:
                    if sid in used or sid in self.locked_sids:
                        continue
                    res, _ = self._match(box, t, sid)
                    if res is not None:
                        pairs.append((res[0], pi, sid, res[1], res[2]))
        pairs.sort()
        assigned = {}
        for cost, pi, sid, dist, elapsed in pairs:
            if pi in assigned or sid in used:
                continue
            assigned[pi] = sid
            used.add(sid)
            self.relinks.append((t, pending[pi][0], sid, dist, elapsed))

        reids, new_ids = [], []
        for pi, (raw, box) in enumerate(pending):
            if pi in assigned:
                sid = assigned[pi]
                self._rec(sid, t)["relinks"] += 1
            else:
                h = max(box[3] - box[1], 1.0)
                if not self.tent.hit(box, t, TENT_DIST_H * h):
                    continue
                found = self._reid(frame, box, t, used)
                if found is not None:
                    sid = found[0]
                    reids.append((t, raw, sid, found[1], found[2]))
                    self._rec(sid, t)["reid"] += 1
                else:
                    reasons = []
                    for cand in self.seen_t:
                        if cand not in used and 0 < t - self.seen_t[cand] <= max(RELINK_S, 2.0):
                            reasons.append((cand, self._match(box, t, cand)[1]))
                    self.next_sid += 1
                    sid = self.next_sid
                    if reasons:
                        new_ids.append((t, raw, sid, reasons))
                used.add(sid)
            fresh.add(sid)
            self.raw2sid[raw] = sid
            visible.append((sid, box))
        self.tent.expire(t)

        fw = frame.shape[1] if frame is not None else None
        for sid, box in visible:
            occluded = any(covered_frac(box, other) >= OCC_OVERLAP
                           for s2, other in visible if s2 != sid)
            if sid in self.ref:
                rh = max(self.ref[sid][3] - self.ref[sid][1], 1.0)
                shrunk = (box[3] - box[1]) < RELINK_SHRINK * rh
            else:
                shrunk = False
            clean = not (occluded or shrunk)
            stale = (t - self.ref_t.get(sid, -1e9)) > REF_STALE_S
            if sid not in self.ref or stale or clean:
                self.ref[sid] = box
                self.ref_t[sid] = t

            c = center(box)
            if sid not in self.anchor or sid in fresh:
                self.anchor[sid] = c
            elif clean:
                ax, ay = self.anchor[sid]
                drift = math.hypot(c[0] - ax, c[1] - ay)
                if drift > STATIONARY_ANCHOR_PX or self.vel.get(sid, 0.0) > 25.0:
                    self.anchor[sid] = (ax + ANCHOR_ALPHA * (c[0] - ax), ay + ANCHOR_ALPHA * (c[1] - ay))

            if clean:
                sc, st0 = self.samp.get(sid, (None, None))
                if sc is None:
                    self.samp[sid] = (c, t)
                elif t - st0 >= 0.5:
                    v = math.hypot(c[0] - sc[0], c[1] - sc[1]) / (t - st0)
                    self.vel[sid] = 0.5 * self.vel.get(sid, 0.0) + 0.5 * v
                    self.samp[sid] = (c, t)
                if fw is not None:
                    self.edge[sid] = box[0] <= EDGE_PX or box[2] >= fw - EDGE_PX
                if REID_ENABLED and frame is not None:
                    a = appearance(frame, box)
                    if a is not None:
                        self.app[sid] = a if sid not in self.app else 0.9 * self.app[sid] + 0.1 * a

            self.seen_t[sid] = t
            rec = self._rec(sid, t)
            rec["last_t"] = t
            rec["seen_s"] += dt
            if rec["seen_s"] >= LOCK_AFTER_S:
                self.locked_sids.add(sid)

        ghosts = [(sid, self.ref[sid]) for sid, st in self.seen_t.items()
                  if sid not in used and 0 < t - st <= GHOST_PERSON_S and not self.edge.get(sid)]
        return visible, ghosts, self.relinks[n_before:], reids, new_ids


class Session:
    def __init__(self, t0, fps, number):
        self.number = number
        self.t0 = t0
        self.clock0 = datetime.now()
        self.pm = PersonMemory(fps)
        self.bags = {}
        self.next_key = 0
        self.person_bag_idx = {}
        self.bag_rec = {}
        self.bag_tent = Tentative(BAG_CONFIRM_S * fps / BAG_EVERY)
        self.counts = Counter()

    def clock(self, t):
        return self.clock0 + timedelta(seconds=t - self.t0)

    def allocate_bag_code(self, person_num):
        p_num = max(int(person_num or 0), 0)
        sub_idx = self.person_bag_idx.get(p_num, 0)
        self.person_bag_idx[p_num] = sub_idx + 1
        return p_num, format_luggage_code(p_num, sub_idx)


def create_bag(S, box, label, t, persons):
    S.next_key += 1
    key = S.next_key
    owner, d = nearest(box, persons)
    linked_pid = owner if (owner is not None and d <= R_ATTEND) else 0
    p_num, code = S.allocate_bag_code(linked_pid)
    S.bags[key] = Bag(key, code, p_num, box, label, t, owner if d <= R_ATTEND else None)
    S.bag_rec[key] = {"code": code, "person_num": p_num, "label": label,
                      "first_t": t, "last_t": t, "seen_s": 0.0,
                      "max_state": 0, "alert": False, "review": "", "max_conf": 0.0}
    return key


def detect_bags(bag_model, frame):
    r = bag_model.predict(frame, classes=list(BAG_CLASSES), conf=CONF_BAG_MIN,
                          imgsz=BAG_IMGSZ, agnostic_nms=True, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return []
    xyxy = r.boxes.xyxy.cpu().numpy()
    clss = r.boxes.cls.cpu().numpy().astype(int)
    confs = r.boxes.conf.cpu().numpy()
    fh, fw = frame.shape[:2]
    dets = []
    for box, cls, cf in zip(xyxy, clss, confs):
        w, h = box[2] - box[0], box[3] - box[1]
        if w < BAG_MIN_PX or h < BAG_MIN_PX or w * h > BAG_MAX_FRAC * fw * fh:
            continue
        dets.append((box, BAG_CLASSES.get(int(cls), "bag"), float(cf)))
    dets.sort(key=lambda d: -d[2])
    kept = []
    for d in dets:
        if any(box_iou(d[0], k[0]) >= BAG_DUP_IOU for k in kept):
            continue
        kept.append(d)
    return kept


def associate_bags(S, dets, persons, t):
    matched, seen = set(), set()
    for box, label, cf in dets:
        best, key = None, None
        cb = center(box)
        for k, b in S.bags.items():
            if k in matched:
                continue
            c2 = center(b.box)
            d = math.hypot(cb[0] - c2[0], cb[1] - c2[1])
            iou = box_iou(box, b.box)
            if d <= MATCH_PX or iou >= MATCH_IOU:
                score = d - 200.0 * iou
                if best is None or score < best:
                    best, key = score, k
        if key is None:
            on_person = any(point_in_box(cb, pbox) for _, pbox in persons)
            weight = 1.0 if (cf >= CONF_BAG_STRONG or on_person) else BAG_WEAK_WEIGHT
            if S.bag_tent.hit(box, t, MATCH_PX, weight):
                key = create_bag(S, box, label, t, persons)
            else:
                continue
        b = S.bags[key]
        b.box, b.label, b.last_seen = box, label, t
        S.bag_rec[key]["max_conf"] = max(S.bag_rec[key]["max_conf"], cf)
        matched.add(key)
        seen.add(key)
    S.bag_tent.expire(t)
    return seen


def write_report(S, t_end, alasan, report_dir=REPORT_DIR, source=SOURCE):
    os.makedirs(report_dir, exist_ok=True)
    base = os.path.join(report_dir, f"rekap_{S.clock0.strftime('%Y%m%d_%H%M%S')}_sesi{S.number}")
    fmt = lambda tt: S.clock(tt).strftime("%Y-%m-%d %H:%M:%S")

    with open(base + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["jenis", "id", "id_person_terkait", "pertama_terlihat", "terakhir_terlihat", "lama_terlihat_s",
                    "penyambungan_id", "jenis_tas", "keyakinan_tertinggi", "status_tertinggi", "alarm_abandoned", "keputusan_satpam"])
        for sid, r in sorted(S.pm.records.items()):
            w.writerow(["PERSON", f"P{sid:02d}", f"P{sid:02d}", fmt(r["first_t"]), fmt(r["last_t"]),
                        round(r["seen_s"], 1), r["relinks"] + r["reid"], "", "", "", "", ""])
        for key, r in sorted(S.bag_rec.items()):
            pid_str = f"P{r['person_num']:02d}" if r["person_num"] > 0 else "-"
            w.writerow(["LUGGAGE", f"L{r['code']}", pid_str, fmt(r["first_t"]), fmt(r["last_t"]),
                        round(r["seen_s"], 1), "", r["label"], round(r["max_conf"], 2),
                        STATES[STATE_BY_RANK[r["max_state"]]][0],
                        "ya" if r["alert"] else "tidak", r["review"]])

    n_person, n_bag = len(S.pm.records), len(S.bag_rec)
    per_jenis = Counter(r["label"] for r in S.bag_rec.values())
    n_susp = sum(1 for r in S.bag_rec.values() if r["max_state"] >= STATE_RANK["SUSPICIOUS"])
    n_aband = sum(1 for r in S.bag_rec.values() if r["alert"])
    n_relink = sum(r["relinks"] for r in S.pm.records.values())
    n_reid = sum(r["reid"] for r in S.pm.records.values())
    dur = int(max(t_end - S.t0, 0))
    lines = [
        f"REKAP SESI {S.number}",
        f"Sumber       : {source}",
        f"Periode      : {fmt(S.t0)} s.d. {fmt(t_end)} (durasi {dur // 3600}j {dur % 3600 // 60}m {dur % 60}d)",
        f"Sesi berakhir: {alasan}",
        "",
        f"Jumlah ID person : {n_person}",
        f"Jumlah ID tas    : {n_bag}" + ("  (" + ", ".join(f"{k}: {v}" for k, v in per_jenis.items()) + ")" if per_jenis else ""),
        f"Tas yang mencapai 'Perlu perhatian' atau lebih : {n_susp}",
        f"Tas yang memicu SECURITY ALERT                 : {n_aband}",
        f"Keputusan petugas: alarm palsu {S.counts['FALSE_ALARM']}, ditangani {S.counts['CONFIRMED']}",
        f"ID orang yang disambung kembali : {n_relink}",
        f"Orang dikenali ulang (ReID)     : {n_reid}" + ("" if REID_ENABLED else "  (fitur mati)"),
        "",
        "Catatan: selama sesi 24 jam, ID person terkunci & tidak dipakai ulang;",
        "ID tas mengikuti angka person dengan huruf berurutan (misal 01(A), 01(B)).",
        "Setelah sesi 24 jam berakhir & direkap, ID direset mulai dari 01.",
    ]
    with open(base + ".txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[REKAP] tersimpan: {base}.txt dan {base}.csv")
    return base


def fmt_durasi(detik):
    return f"{detik / 3600:g} jam" if detik >= 3600 else f"{detik:g} detik"


def make_tracker_cfg(buffer_frames, out_path="bytetrack_kampus.yaml"):
    try:
        import yaml
        import ultralytics
        src = os.path.join(os.path.dirname(ultralytics.__file__),
                           "cfg", "trackers", "bytetrack.yaml")
        with open(src, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cfg["track_buffer"] = max(int(buffer_frames), 1)
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        return out_path
    except Exception:
        return "bytetrack.yaml"


def update_bag(bag, persons, t, dt, ghosts=()):
    dists = {pid: dist_m(bag.box, pbox) for pid, pbox in persons}
    ghost_d = {pid: dist_m(bag.box, pbox) for pid, pbox in ghosts}
    c = center(bag.box)
    if math.hypot(c[0] - bag.anchor[0], c[1] - bag.anchor[1]) > MOVE_PX:
        bag.anchor = c
        bag.last_move_t = t
        bag.unatt_since = None
        bag.aband_since = None
    carried = (t - bag.last_move_t) <= CARRY_WINDOW

    for pid, d in dists.items():
        if d <= R_ATTEND:
            bag.prox[pid] = bag.prox.get(pid, 0.0) + dt
            carrying = (d == 0.0 and (carried or bag.prox[pid] >= INSIDE_OWNER_S))
            if pid == bag.owner or bag.prox[pid] >= T_PROX or carrying:
                bag.guardians.add(pid)
                if bag.owner is None and carrying:
                    bag.owner = pid
        else:
            bag.prox[pid] = 0.0
    for pid in bag.prox:
        if pid not in dists and pid not in ghost_d:
            bag.prox[pid] = 0.0

    guard_d = {p: dists[p] for p in bag.guardians if p in dists}
    for p in bag.guardians:
        if p not in guard_d and p in ghost_d:
            guard_d[p] = ghost_d[p]
    if guard_d:
        bag.link_pid = min(guard_d, key=guard_d.get)
        bag.d_guard = guard_d[bag.link_pid]
    elif not bag.guardians and dists:
        bag.link_pid = min(dists, key=dists.get)
        bag.d_guard = dists[bag.link_pid]
    else:
        bag.link_pid, bag.d_guard = None, None

    near_attend = bag.d_guard is not None and bag.d_guard <= R_ATTEND
    near_abandon = bag.d_guard is not None and bag.d_guard <= R_ABANDON

    if near_attend:
        bag.unatt_since = None
    elif bag.unatt_since is None:
        bag.unatt_since = t
    if near_abandon:
        bag.aband_since = None
    elif bag.aband_since is None:
        bag.aband_since = t

    bag.unatt_t = 0.0 if bag.unatt_since is None else t - bag.unatt_since
    bag.aband_t = 0.0 if bag.aband_since is None else t - bag.aband_since

    if bag.aband_t >= T_ABANDONED:
        bag.state = "ABANDONED"
        if bag.abandoned_clock is None:
            bag.abandoned_clock = datetime.now().strftime("%H:%M:%S WIB")
    elif bag.unatt_t >= T_SUSPICIOUS:
        bag.state = "SUSPICIOUS"
        bag.abandoned_clock = None
    elif bag.unatt_since is not None:
        bag.state = "TEMP_UNATTENDED"
        bag.abandoned_clock = None
    else:
        bag.state = "ATTENDED"
        bag.alerted = False
        bag.abandoned_clock = None
        bag.review = None


def review_flagged(S, decision, t, log_path=LOG_PATH):
    n = 0
    for b in S.bags.values():
        if b.state in ("SUSPICIOUS", "ABANDONED") and b.review is None:
            b.review = decision
            S.bag_rec[b.key]["review"] = "alarm_palsu" if decision == "FALSE_ALARM" else "ditangani"
            S.counts[decision] += 1
            log_event(t, b, "KEPUTUSAN_" + decision, log_path=log_path)
            n += 1
    return n


def log_event(t, bag, event, log_path=LOG_PATH, camera_id="Kamera 01", location="Kantin Utama"):
    log_dir = os.path.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    new = not os.path.exists(log_path)
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["waktu_video_s", "id_tas", "jenis", "kejadian",
                        "jarak_penjaga_m", "terpisah_2m_s", "terpisah_3m_s",
                        "waktu_tampil", "kamera", "lokasi"])
        w.writerow([
            round(t, 1), bag.code, bag.label, event,
            "" if bag.d_guard is None else round(bag.d_guard, 2),
            round(bag.unatt_t, 1), round(bag.aband_t, 1),
            datetime.now().strftime("%d %b %Y %H:%M"),
            camera_id, location
        ])


def _log_identitas(row, log_id_path=LOG_ID_PATH):
    log_dir = os.path.dirname(log_id_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    new = not os.path.exists(log_id_path)
    with open(log_id_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["waktu_video_s", "id_mentah", "id_stabil", "tindakan", "keterangan"])
        w.writerow(row)


def log_relink(ev, log_id_path=LOG_ID_PATH):
    t, raw, sid, dist, elapsed = ev
    _log_identitas([round(t, 1), raw, sid, "disambung",
                    f"hilang {elapsed:.1f}s; selisih posisi {dist:.0f}px"], log_id_path=log_id_path)


def log_reid(ev, log_id_path=LOG_ID_PATH):
    t, raw, sid, score, elapsed = ev
    _log_identitas([round(t, 1), raw, sid, "dikenali_ulang",
                    f"hilang {elapsed:.0f}s; kemiripan warna {score:.3f}"], log_id_path=log_id_path)


def log_new_id(ev, log_id_path=LOG_ID_PATH):
    t, raw, sid, reasons = ev
    _log_identitas([round(t, 1), raw, sid, "orang_baru",
                    "; ".join(f"P{c:02d}: {why}" for c, why in reasons)], log_id_path=log_id_path)


def draw_tag(img, x, y, text, bg, below=False):
    scale = 0.5
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 1)
    x = int(x)
    y0 = int(y) + 3 if below else max(int(y) - th - 10, 0)
    cv2.rectangle(img, (x, y0), (x + tw + 10, y0 + th + 10), bg, -1)
    lum = 0.114 * bg[0] + 0.587 * bg[1] + 0.299 * bg[2]
    fg = (30, 30, 30) if lum > 150 else (255, 255, 255)
    cv2.putText(img, text, (x + 5, y0 + th + 4), FONT, scale, fg, 1, cv2.LINE_AA)


def draw_person(img, pbox, text):
    x1, y1, x2, y2 = [int(v) for v in pbox]
    cv2.rectangle(img, (x1, y1), (x2, y2), PERSON_COLOR, 2)
    draw_tag(img, x1, y1, text, PERSON_COLOR)


def draw_bag(img, bag):
    dismissed = bag.review == "FALSE_ALARM"
    name, scolor = STATES[bag.state]
    if dismissed:
        scolor = GRAY
    x1, y1, x2, y2 = [int(v) for v in bag.box]

    if not dismissed and bag.state in ("SUSPICIOUS", "ABANDONED"):
        cv2.rectangle(img, (x1 - 5, y1 - 5), (x2 + 5, y2 + 5), scolor, 3)

    cv2.rectangle(img, (x1, y1), (x2, y2), BAG_COLOR, 2)
    draw_tag(img, x1, y1, f"LUGGAGE {bag.code}", BAG_COLOR)

    if dismissed:
        text = "Alarm palsu (diabaikan)"
    else:
        if bag.state in ("TEMP_UNATTENDED", "SUSPICIOUS"):
            text = f"{name} {bag.unatt_t:.0f}s"
        elif bag.state == "ABANDONED":
            text = f"{name} {bag.aband_t:.0f}s"
        else:
            text = name
        if bag.d_guard is not None:
            text += f" | d={bag.d_guard:.1f}m"
        if bag.link_pid is not None:
            text += f" | P{bag.link_pid:02d}"
        if bag.review == "CONFIRMED":
            text += " [ditangani]"
    draw_tag(img, x1, y2, text, scolor, below=True)


def make_placeholder_frame(title, subtitle):
    canvas = np.zeros((480, 854, 3), dtype=np.uint8)
    canvas[:] = (26, 20, 15)
    cv2.putText(canvas, title, (40, 220), FONT, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, subtitle, (40, 260), FONT, 0.55, (180, 190, 210), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", canvas)
    return buf.tobytes() if ok else None


class DetectionService:
    """Runner latar belakang multi-kamera untuk menghubungkan deteksi tas ke web Flask."""

    def __init__(
        self,
        source=SOURCE,
        base_dir=".",
        camera_id="Kamera 01",
        location="Kantin Utama",
        tracker_name="bytetrack_kampus.yaml",
        source_resolver=None,
    ):
        self.source = source
        self.base_dir = os.path.abspath(base_dir)
        self.camera_id = camera_id
        self.location = location
        self.tracker_name = tracker_name
        self.source_resolver = source_resolver
        self.lock = threading.Lock()
        self.running = False
        self.thread = None

        self.latest_jpeg = None
        self.session = None
        self.last_t = None
        self.fps = 25.0
        self.person_count = 0
        self.bag_count = 0
        self.counts = {s: 0 for s in STATES}
        self.active_bags = []
        self.recent_alerts = []
        self.pending_decisions = []

    def start(self):
        with self.lock:
            if self.running:
                return
            self.running = True
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()

    def stop(self):
        with self.lock:
            self.running = False

    def submit_review(self, bag_code, decision):
        if decision not in ("FALSE_ALARM", "CONFIRMED"):
            return False
        with self.lock:
            self.pending_decisions.append((bag_code, decision))
        return True

    def get_snapshot_state(self):
        with self.lock:
            return {
                "running": self.running,
                "camera_id": self.camera_id,
                "location": self.location,
                "source": str(self.source),
                "fps": round(self.fps, 1),
                "person_count": self.person_count,
                "bag_count": self.bag_count,
                "counts": dict(self.counts),
                "bags": list(self.active_bags),
                "alerts": list(self.recent_alerts[-10:]),
            }

    def get_frame(self):
        with self.lock:
            return self.latest_jpeg

    def _resolve_path(self, rel_or_abs):
        if isinstance(rel_or_abs, str) and not rel_or_abs.lower().startswith(("rtsp", "http")) and not os.path.isabs(rel_or_abs):
            return os.path.join(self.base_dir, rel_or_abs)
        return rel_or_abs

    def _run_loop(self):
        save_dir = os.path.join(self.base_dir, SAVE_DIR)
        report_dir = os.path.join(self.base_dir, REPORT_DIR)
        log_path = os.path.join(self.base_dir, LOG_PATH)
        log_id_path = os.path.join(self.base_dir, LOG_ID_PATH)
        tracker_out = os.path.join(self.base_dir, self.tracker_name)

        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(report_dir, exist_ok=True)

        person_model = YOLO(self._resolve_path(MODEL_PATH))
        bag_model = YOLO(self._resolve_path(BAG_MODEL_PATH))

        src = self._resolve_path(self.source)
        is_http = isinstance(src, str) and src.lower().startswith(("http://", "https://"))
        is_file = isinstance(src, str) and not src.lower().startswith(("rtsp", "http"))

        cap = None
        reader = None
        if is_http:
            reader = LatestFrameReader(src, resolver=self.source_resolver, target_fps=12)
            fps = float(reader.fps or 12.0)
        else:
            cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                placeholder = make_placeholder_frame(
                    f"{self.camera_id} - Sumber Tidak Terbuka",
                    f"File/Kamera: {self.source}"
                )
                with self.lock:
                    self.latest_jpeg = placeholder
                    self.running = False
                return
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not fps or fps <= 0:
                fps = 25.0

        with self.lock:
            self.fps = float(fps)

        conf_person_min = min(CONF_PERSON, CONF_PERSON_TRACKED)
        tracker_cfg = make_tracker_cfg(round(TRACK_BUFFER_S * fps), out_path=tracker_out)

        S, frame_idx, last_t = None, 0, None
        persons, ghost_persons = [], []

        try:
            while True:
                with self.lock:
                    if not self.running:
                        break
                    decisions = list(self.pending_decisions)
                    self.pending_decisions.clear()

                if is_http:
                    ok, frame = reader.read()
                    if not ok or frame is None:
                        time.sleep(0.05)
                        continue
                else:
                    ok, frame = cap.read()
                    if not ok:
                        if is_file and cap is not None:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            frame_idx = 0
                            S = None
                            continue
                        break

                if frame.shape[1] > 640:
                    scale = 640 / frame.shape[1]
                    frame = cv2.resize(frame, (640, int(frame.shape[0] * scale)))

                if is_file and cap is not None:
                    target_dt = 1.0 / max(fps, 1.0)
                    if not hasattr(self, "_loop_start_wall") or frame_idx == 0:
                        self._loop_start_wall = time.perf_counter()
                    expected_elapsed = (frame_idx + 1) * target_dt
                    actual_elapsed = time.perf_counter() - self._loop_start_wall
                    if expected_elapsed - actual_elapsed > 0.002:
                        time.sleep(min(expected_elapsed - actual_elapsed, 0.05))
                    elif actual_elapsed - expected_elapsed > target_dt * 2:
                        skip_n = min(int((actual_elapsed - expected_elapsed) / target_dt), 3)
                        for _ in range(skip_n):
                            if not cap.grab():
                                break
                            frame_idx += 1

                t = frame_idx / fps if is_file else time.time()
                n_frame = frame_idx
                frame_idx += 1

                if S is None:
                    S = Session(t, fps, 1)
                elif t - S.t0 >= SESSION_S:
                    write_report(S, t, f"batas {fmt_durasi(SESSION_S)} tercapai", report_dir=report_dir, source=self.source)
                    S = Session(t, fps, S.number + 1)

                last_t = t

                for b_code, dec in decisions:
                    for b in S.bags.values():
                        if (b_code == "ALL" or b.code == b_code) and b.state in ("SUSPICIOUS", "ABANDONED") and b.review is None:
                            b.review = dec
                            S.bag_rec[b.key]["review"] = "alarm_palsu" if dec == "FALSE_ALARM" else "ditangani"
                            S.counts[dec] += 1
                            log_event(t, b, "KEPUTUSAN_" + dec, log_path=log_path, camera_id=self.camera_id, location=self.location)

                if n_frame % DETECT_EVERY == 0:
                    r = person_model.track(
                        frame, persist=True, tracker=tracker_cfg,
                        classes=[PERSON_CLASS], conf=conf_person_min,
                        imgsz=IMGSZ, verbose=False,
                    )[0]

                    person_dets = []
                    if r.boxes is not None and r.boxes.id is not None:
                        for box, tid, cf in zip(r.boxes.xyxy.cpu().numpy(),
                                                r.boxes.id.cpu().numpy().astype(int),
                                                r.boxes.conf.cpu().numpy()):
                            thr = CONF_PERSON_TRACKED if S.pm.known(int(tid)) else CONF_PERSON
                            if cf >= thr:
                                person_dets.append((int(tid), box))

                    persons, ghost_persons, relink_ev, reid_ev, new_ev = S.pm.resolve(person_dets, t, frame)
                    for ev in relink_ev:
                        log_relink(ev, log_id_path=log_id_path)
                    for ev in reid_ev:
                        log_reid(ev, log_id_path=log_id_path)
                    for ev in new_ev:
                        log_new_id(ev, log_id_path=log_id_path)

                if n_frame % BAG_EVERY == 0:
                    seen = associate_bags(S, detect_bags(bag_model, frame), persons, t)
                    for key in seen:
                        b = S.bags[key]
                        bdt = min(max(t - b.last_upd, 0.0), 1.0)
                        b.last_upd = t
                        update_bag(b, persons, t, bdt, ghost_persons)
                        rec = S.bag_rec[key]
                        rec["last_t"] = t
                        rec["seen_s"] += bdt
                        rec["max_state"] = max(rec["max_state"], STATE_RANK[b.state])
                        if b.state != b.logged_state:
                            if not (b.logged_state is None and b.state == "ATTENDED"):
                                log_event(t, b, b.state, log_path=log_path, camera_id=self.camera_id, location=self.location)
                            b.logged_state = b.state

                for key in [k for k, b in S.bags.items() if t - b.last_seen > BAG_MEMORY_S]:
                    del S.bags[key]

                out = frame.copy()
                visible = [b for b in S.bags.values() if t - b.last_seen <= GHOST_DRAW]
                for pid, pbox in persons:
                    draw_person(out, pbox, f"PERSON P{pid:02d}")

                counts = {s: 0 for s in STATES}
                bag_list = []
                new_captures = []

                for bag in visible:
                    draw_bag(out, bag)
                    if bag.review != "FALSE_ALARM":
                        counts[bag.state] += 1

                    if bag.state in ("TEMP_UNATTENDED", "SUSPICIOUS", "ABANDONED") and bag.review is None:
                        if bag.state not in bag.captured_states:
                            bag.captured_states.add(bag.state)
                            if bag.state == "ABANDONED":
                                bag.alerted = True
                            new_captures.append(bag)

                    durasi = float(bag.aband_t if bag.state == "ABANDONED" else bag.unatt_t)
                    snap_fname = (
                        bag.state_snapshots.get(bag.state)
                        or bag.state_snapshots.get("ABANDONED")
                        or bag.state_snapshots.get("SUSPICIOUS")
                        or bag.state_snapshots.get("TEMP_UNATTENDED")
                    )
                    bag_list.append({
                        "camera_id": self.camera_id,
                        "location": self.location,
                        "code": bag.code,
                        "label": bag.label,
                        "state": bag.state,
                        "state_label": STATES[bag.state][0],
                        "duration_s": round(durasi, 1),
                        "abandoned_clock": bag.abandoned_clock or datetime.now().strftime("%H:%M:%S WIB"),
                        "distance_m": None if bag.d_guard is None else round(float(bag.d_guard), 2),
                        "person_id": None if bag.link_pid is None else f"P{int(bag.link_pid):02d}",
                        "person_num": int(bag.person_num or 0),
                        "review": bag.review,
                        "snapshot": snap_fname,
                    })

                alert_records = []
                for bag in new_captures:
                    if bag.state == "ABANDONED":
                        S.bag_rec[bag.key]["alert"] = True
                        S.counts["ALERT"] += 1
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    cam_slug = self.camera_id.lower().replace(" ", "_")
                    state_slug = bag.state.lower()
                    fname = f"{cam_slug}_tas_{bag.code}_{state_slug}_{stamp}.jpg"
                    cv2.imwrite(os.path.join(save_dir, fname), out)
                    bag.state_snapshots[bag.state] = fname
                    for item in bag_list:
                        if item["code"] == bag.code and item["state"] == bag.state:
                            item["snapshot"] = fname
                    alert_records.append({
                        "camera_id": self.camera_id,
                        "location": self.location,
                        "code": bag.code,
                        "label": bag.label,
                        "state": bag.state,
                        "state_label": STATES[bag.state][0],
                        "duration_s": round(float(bag.aband_t if bag.state == "ABANDONED" else bag.unatt_t), 1),
                        "timestamp": stamp,
                        "image": fname,
                    })

                active_person_ids = {pid for pid, _ in persons}
                active_bag_count = sum(1 for b in visible if b.review != "FALSE_ALARM")

                ok_jpg, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                with self.lock:
                    self.session = S
                    self.last_t = last_t
                    self.person_count = len(active_person_ids)
                    self.bag_count = active_bag_count
                    self.counts = counts
                    self.active_bags = bag_list
                    if alert_records:
                        self.recent_alerts.extend(alert_records)
                    if ok_jpg:
                        self.latest_jpeg = buf.tobytes()

        finally:
            if reader is not None:
                reader.release()
            if cap is not None:
                cap.release()
            with self.lock:
                self.running = False
            if S is not None:
                write_report(S, last_t if last_t is not None else S.t0,
                             "service dihentikan", report_dir=report_dir, source=self.source)


if __name__ == "__main__":
    service = DetectionService(
        source=SOURCE,
        base_dir=os.path.dirname(os.path.abspath(__file__)),
        camera_id="Kamera 01",
        location="Kantin Utama",
    )
    service.start()
    print("Jendela YOLOv11 dibuka. Tekan 'q' pada jendela video atau Ctrl+C di terminal untuk berhenti.")

    window_name = "Deteksi Tas - YOLOv11"
    try:
        while True:
            jpg_bytes = service.get_frame()
            if jpg_bytes:
                arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
                frame_show = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame_show is not None:
                    cv2.imshow(window_name, frame_show)

            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        service.stop()
        cv2.destroyAllWindows()
        print("Dihentikan.")