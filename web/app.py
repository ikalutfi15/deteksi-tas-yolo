import csv
import os
import sys
import subprocess
import time
from datetime import datetime, timedelta
from urllib.parse import quote
from flask import (
    Flask, render_template, Response, request,
    redirect, url_for, flash, jsonify, send_from_directory
)
from flask_sqlalchemy import SQLAlchemy
from flask_login import (
    LoginManager, UserMixin, login_user,
    login_required, logout_user, current_user
)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import numpy as np
from flask.json.provider import DefaultJSONProvider

CCTV_USER = quote("ikalutfianir@gmail.com", safe="")
CCTV_PASS = quote("Ika*2025", safe="")
CCTV_IP = "10.100.174.61"

YOUTUBE_LIVE_URL = "https://youtube.com/live/VX3xQGaIpuk?feature=share"
FALLBACK_CAM1 = ""  # kosongkan karena RTSP 10.100.174.61 itu CCTV lama


def resolve_youtube_stream_url(watch_url: str, fallback: str = "") -> str:
    try:
        out = subprocess.check_output(
            [
                sys.executable,
                "-m",
                "yt_dlp",
                "-g",
                "-f",
                "best[protocol^=m3u8]/best",
                "--no-warnings",
                watch_url,
            ],
            text=True,
            timeout=20,
        )
        lines = [line.strip() for line in out.splitlines() if line.strip()]
        return lines[0] if lines else fallback
    except Exception as e:
        print("[YT-DLP ERROR]", e)
        return fallback


WEB_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(WEB_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

os.chdir(ROOT_DIR)

from deteksi_tas_yolov26 import DetectionService, SAVE_DIR, LOG_PATH

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'kunci-rahasia-skripsi-ta')
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(WEB_DIR, 'instance', 'database.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['REMEMBER_COOKIE_DURATION'] = timedelta(days=7)
app.config['REMEMBER_COOKIE_NAME'] = 'pantau_tas_remember_v3'


class NumpyJSONProvider(DefaultJSONProvider):
    def default(self, obj):
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


app.json = NumpyJSONProvider(app)

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

AVATAR_DIR = os.path.join(WEB_DIR, 'static', 'avatars')
os.makedirs(AVATAR_DIR, exist_ok=True)
ALLOWED_AVATAR_EXT = {'.png', '.jpg', '.jpeg', '.webp'}


def _user_initials(name: str) -> str:
    parts = [p for p in (name or '').strip().split() if p]
    if not parts:
        return 'SP'
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


# Dua kamera: Kamera 01 (YouTube Live / EZVIZ C6N G1) dan Kamera 02 (video_uji10.mp4)
cam1_source = resolve_youtube_stream_url(YOUTUBE_LIVE_URL, FALLBACK_CAM1)
print("[CAM1 SOURCE]", cam1_source)

detector_cam1 = DetectionService(
    source=cam1_source,
    base_dir=ROOT_DIR,
    camera_id="Kamera 01",
    location="Kantin Utama",
    tracker_name="bytetrack_cam1.yaml",
    source_resolver=lambda: resolve_youtube_stream_url(YOUTUBE_LIVE_URL, FALLBACK_CAM1),
)
detector_cam2 = DetectionService(
    source="video_uji10.mp4",
    base_dir=ROOT_DIR,
    camera_id="Kamera 02",
    location="Perpustakaan Lt. 1",
    tracker_name="bytetrack_cam2.yaml",
)
DETECTORS = {
    1: detector_cam1,
    2: detector_cam2,
}

# Pelacak akumulasi deteksi orang & tas sepanjang kamera menyala per tanggal
DAILY_RECAP = {
    "date": datetime.now().strftime("%Y-%m-%d"),
    "person_total": 0,
    "bag_total": 0,
    "last_cam1_person": 0,
    "last_cam1_bag": 0,
    "last_cam2_person": 0,
    "last_cam2_bag": 0,
}

SESSION_CASES = {
    "date": datetime.now().strftime("%Y-%m-%d"),
    "cases": {},       # key unik: f"{cam_num}:{bag_code}:{state}" -> dict info kasus
    "order": [],       # urutan kemunculan kasus (terbaru di depan saat dibalik)
    "hourly": {h: 0 for h in [7, 8, 9, 10, 11, 12, 13, 14, 15, 16]},
}


def _normalize_display_name(raw_name: str) -> str:
    return " ".join((raw_name or "").replace("@", " ").strip().split())


class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(120), nullable=False)
    username = db.Column(db.String(120), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False, default='satpam')
    avatar_filename = db.Column(db.String(255), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def set_password(self, raw_password: str):
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password: str) -> bool:
        return check_password_hash(self.password_hash, raw_password)


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


with app.app_context():
    os.makedirs(os.path.join(WEB_DIR, 'instance'), exist_ok=True)
    inspector = db.inspect(db.engine)
    if inspector.has_table('user'):
        cols = [c['name'] for c in inspector.get_columns('user')]
        if 'password_hash' not in cols or 'full_name' not in cols or 'email' not in cols:
            db.session.execute(db.text('DROP TABLE user'))
            db.session.commit()

    db.create_all()

    inspector = db.inspect(db.engine)
    if inspector.has_table('user'):
        existing_cols = {c['name'] for c in inspector.get_columns('user')}
        if 'avatar_filename' not in existing_cols:
            db.session.execute(db.text('ALTER TABLE user ADD COLUMN avatar_filename VARCHAR(255)'))
            db.session.commit()

    if not User.query.filter(db.func.lower(User.email) == 'satpam@kampus.ac.id').first():
        satpam_user = User(
            full_name='Petugas Satpam',
            username='Petugas Satpam',
            email='satpam@kampus.ac.id',
            role='satpam',
        )
        satpam_user.set_password('satpam123')
        db.session.add(satpam_user)
        db.session.commit()


@app.context_processor
def inject_user_ui():
    if getattr(current_user, 'is_authenticated', False):
        avatar_url = (
            url_for('static', filename=f'avatars/{current_user.avatar_filename}')
            if current_user.avatar_filename else None
        )
        return {
            'user_avatar_url': avatar_url,
            'user_initials': _user_initials(current_user.full_name or current_user.username),
        }
    return {'user_avatar_url': None, 'user_initials': 'SP'}


def ensure_detectors_started():
    for det in DETECTORS.values():
        t = getattr(det, "thread", None)
        if t is None or not t.is_alive():
            det.start()


def format_waktu_asli():
    return datetime.now().strftime("%d %b %Y %H:%M")


def _update_daily_recap(cam1_raw, cam2_raw):
    today_str = datetime.now().strftime("%Y-%m-%d")
    if DAILY_RECAP["date"] != today_str:
        DAILY_RECAP.update({
            "date": today_str,
            "person_total": 0,
            "bag_total": 0,
            "last_cam1_person": 0,
            "last_cam1_bag": 0,
            "last_cam2_person": 0,
            "last_cam2_bag": 0,
        })

    c1_p = int(cam1_raw.get("total_persons_seen") or cam1_raw.get("person_count") or 0)
    c1_b = int(cam1_raw.get("total_bags_seen") or cam1_raw.get("bag_count") or 0)
    c2_p = int(cam2_raw.get("total_persons_seen") or cam2_raw.get("person_count") or 0)
    c2_b = int(cam2_raw.get("total_bags_seen") or cam2_raw.get("bag_count") or 0)

    if "total_persons_seen" in cam1_raw or "total_persons_seen" in cam2_raw:
        DAILY_RECAP["person_total"] = c1_p + c2_p
    else:
        if c1_p > DAILY_RECAP["last_cam1_person"]:
            DAILY_RECAP["person_total"] += (c1_p - DAILY_RECAP["last_cam1_person"])
        if c2_p > DAILY_RECAP["last_cam2_person"]:
            DAILY_RECAP["person_total"] += (c2_p - DAILY_RECAP["last_cam2_person"])
        DAILY_RECAP["last_cam1_person"] = c1_p
        DAILY_RECAP["last_cam2_person"] = c2_p

    if "total_bags_seen" in cam1_raw or "total_bags_seen" in cam2_raw:
        DAILY_RECAP["bag_total"] = c1_b + c2_b
    else:
        if c1_b > DAILY_RECAP["last_cam1_bag"]:
            DAILY_RECAP["bag_total"] += (c1_b - DAILY_RECAP["last_cam1_bag"])
        if c2_b > DAILY_RECAP["last_cam2_bag"]:
            DAILY_RECAP["bag_total"] += (c2_b - DAILY_RECAP["last_cam2_bag"])
        DAILY_RECAP["last_cam1_bag"] = c1_b
        DAILY_RECAP["last_cam2_bag"] = c2_b

    return DAILY_RECAP["person_total"], DAILY_RECAP["bag_total"]


def read_event_logs():
    log_file = os.path.join(ROOT_DIR, LOG_PATH)
    if not os.path.exists(log_file):
        return []
    rows = []
    with open(log_file, encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            row['no'] = idx
            if not row.get('waktu_tampil'):
                row['waktu_tampil'] = format_waktu_asli()
            rows.append(row)
    return list(reversed(rows))


def _normalize_case_status(raw_status):
    s = (raw_status or "").strip().lower()
    if s in ("selesai", "resolved", "sudah ditangani"):
        return "Selesai"
    if s in ("sedang ditangani", "confirmed", "ditangani"):
        return "Sedang ditangani"
    if s in ("alarm palsu", "false_alarm", "false alarm"):
        return "Alarm palsu"
    return "Baru"


def _format_camera_block(cam_num, st):
    st = st or {}
    bags = st.get("bags") or []
    counts = st.get("counts") or {}

    abandoned_active = [
        b for b in bags
        if b.get("state") == "ABANDONED" and b.get("review") != "FALSE_ALARM"
    ]
    suspicious_active = [
        b for b in bags
        if b.get("state") == "SUSPICIOUS" and b.get("review") != "FALSE_ALARM"
    ]
    return {
        "cam_num": cam_num,
        "camera_id": st.get("camera_id", f"Kamera {cam_num:02d}"),
        "location": st.get("location", "-"),
        "source": st.get("source", "-"),
        "fps": st.get("fps", 0),
        "person_count": st.get("person_count", 0),
        "bag_count": st.get("bag_count", 0),
        "abandoned_count": len(abandoned_active),
        "suspicious_count": len(suspicious_active),
        "counts": counts,
        "bags": bags,
    }


def build_live_summary(start_if_needed=False):
    if start_if_needed:
        ensure_detectors_started()

    cam1_raw = detector_cam1.get_snapshot_state() or {}
    cam2_raw = detector_cam2.get_snapshot_state() or {}

    cam1 = _format_camera_block(1, cam1_raw)
    cam2 = _format_camera_block(2, cam2_raw)

    active_cases = []
    for cam_num, st in [(1, cam1_raw), (2, cam2_raw)]:
        for b in (st.get("bags") or []):
            state = b.get("state")
            if state in ("ABANDONED", "SUSPICIOUS") and b.get("review") != "FALSE_ALARM":
                p_num = b.get("person_num")
                owner_str = b.get("person_id") or (f"P{int(p_num):02d}" if p_num else "-")
                active_cases.append({
                    "cam_num": cam_num,
                    "camera_id": b.get("camera_id", f"Kamera {cam_num:02d}"),
                    "location": b.get("location", "-"),
                    "detected_time": b.get("abandoned_clock") or "-",
                    "owner_id": owner_str,
                    "bag_code": b.get("code", "-"),
                    "duration_s": b.get("duration_s", 0),
                    "state": state,
                    "state_label": b.get("state_label", state),
                    "review": b.get("review"),
                })

    active_cases.sort(key=lambda x: (0 if x["state"] == "ABANDONED" else 1, -(x["duration_s"] or 0)))
    total_abandoned = cam1["abandoned_count"] + cam2["abandoned_count"]

    return {
        "waktu_sekarang": format_waktu_asli(),
        "total_abandoned": total_abandoned,
        "cam1": cam1,
        "cam2": cam2,
        "active_cases": active_cases,
    }


TRACKED_HISTORY_STATES = {"TEMP_UNATTENDED", "SUSPICIOUS", "ABANDONED"}


def _format_durasi_label(dur_s):
    sec = max(int(round(float(dur_s or 0))), 0)
    if sec >= 60:
        return f"{sec // 60:02d}:{sec % 60:02d} menit"
    return f"{sec} detik"


def _sync_session_abandoned_cases(cam1_raw, cam2_raw):
    today_str = datetime.now().strftime("%Y-%m-%d")
    if SESSION_CASES["date"] != today_str:
        SESSION_CASES["date"] = today_str
        SESSION_CASES["cases"] = {}
        SESSION_CASES["order"] = []
        SESSION_CASES["hourly"] = {h: 0 for h in [7, 8, 9, 10, 11, 12, 13, 14, 15, 16]}

    now_full = format_waktu_asli()
    now_hm = datetime.now().strftime("%H:%M")
    jam_now = datetime.now().hour

    for cam_num, st in [(1, cam1_raw or {}), (2, cam2_raw or {})]:
        cam_label = st.get("camera_id") or f"Kamera {cam_num:02d}"
        loc_label = st.get("location") or ("Perpustakaan Lt. 1" if cam_num == 2 else "Kantin Utama")

        alerts_by_key = {}
        for al in (st.get("alerts") or []):
            a_state = (al.get("state") or "").upper()
            a_code = (al.get("code") or "").strip()
            if a_code and a_state in TRACKED_HISTORY_STATES and al.get("image"):
                alerts_by_key[(a_code, a_state)] = al.get("image")

        for b in (st.get("bags") or []):
            state = (b.get("state") or "").upper()
            bag_code = (b.get("code") or "").strip()
            if not bag_code or state not in TRACKED_HISTORY_STATES:
                continue

            case_key = f"{cam_num}:{bag_code}:{state}"
            snap_img = b.get("snapshot") or alerts_by_key.get((bag_code, state)) or _find_abandoned_snapshot(bag_code)
            dur_s = int(round(float(b.get("duration_s") or 0)))

            if case_key not in SESSION_CASES["cases"]:
                inherited_penanganan = "Baru"
                inherited_step = 1
                inherited_catatan = ""
                for prev_k in reversed(SESSION_CASES["order"]):
                    prev_c = SESSION_CASES["cases"].get(prev_k)
                    if prev_c and prev_c.get("id_tas") == bag_code and prev_c.get("cam_num") == cam_num:
                        inherited_penanganan = prev_c.get("penanganan") or prev_c.get("status") or "Baru"
                        inherited_step = prev_c.get("progress_step") or 1
                        inherited_catatan = prev_c.get("catatan") or ""
                        break

                SESSION_CASES["cases"][case_key] = {
                    "case_key": case_key,
                    "cam_num": cam_num,
                    "camera_id": b.get("camera_id") or cam_label,
                    "location": b.get("location") or loc_label,
                    "id_tas": bag_code,
                    "state": state,
                    "state_label": b.get("state_label") or state,
                    "waktu_tampil": now_full,
                    "jam_menit": (b.get("abandoned_clock") or now_hm)[:5],
                    "duration_s": dur_s,
                    "penanganan": inherited_penanganan,
                    "status": inherited_penanganan,
                    "progress_step": inherited_step,
                    "catatan": inherited_catatan,
                    "snapshot": snap_img,
                    "bukti_photos": [],
                    "history": [
                        {
                            "step": 1,
                            "label": f"Status {b.get('state_label') or state} terdeteksi",
                            "waktu": now_full,
                            "catatan": "Tercatat otomatis dari deteksi AI.",
                            "foto": None,
                        }
                    ],
                }
                SESSION_CASES["order"].append(case_key)
                if state == "ABANDONED" and jam_now in SESSION_CASES["hourly"]:
                    SESSION_CASES["hourly"][jam_now] += 1
            else:
                item = SESSION_CASES["cases"][case_key]
                item["camera_id"] = b.get("camera_id") or cam_label
                item["location"] = b.get("location") or loc_label
                if snap_img and not item.get("snapshot"):
                    item["snapshot"] = snap_img
                if item.get("penanganan") in ("Baru", "Sedang ditangani"):
                    item["duration_s"] = max(int(item.get("duration_s") or 0), dur_s)


def build_dashboard_data(start_if_needed=False):
    if start_if_needed:
        ensure_detectors_started()

    cam1_raw = detector_cam1.get_snapshot_state() or {}
    cam2_raw = detector_cam2.get_snapshot_state() or {}
    person_today, bag_today = _update_daily_recap(cam1_raw, cam2_raw)
    _sync_session_abandoned_cases(cam1_raw, cam2_raw)

    total_cameras = len(DETECTORS)
    online_cameras = 0
    for det in DETECTORS.values():
        t = getattr(det, "thread", None)
        if t is not None and t.is_alive():
            online_cameras += 1

    ordered_keys = list(reversed(SESSION_CASES["order"]))
    formatted_logs = [SESSION_CASES["cases"][k] for k in ordered_keys if k in SESSION_CASES["cases"]]

    belum_ditangani = sum(1 for c in formatted_logs if c["status"] == "Baru")
    sedang_ditangani = sum(1 for c in formatted_logs if c["status"] == "Sedang ditangani")
    sudah_ditangani = sum(1 for c in formatted_logs if c["status"] == "Selesai")
    alarm_palsu = sum(1 for c in formatted_logs if c["status"] == "Alarm palsu")
    total_kejadian_hari_ini = len(formatted_logs)

    banner_alert = None
    unhandled_or_active = [c for c in formatted_logs if c["status"] in ("Baru", "Sedang ditangani")]
    if unhandled_or_active:
        top_case = unhandled_or_active[0]
        dur_s = int(top_case.get("duration_s") or 0)
        menit = dur_s // 60
        detik = dur_s % 60
        banner_alert = {
            "active": True,
            "camera_id": top_case["camera_id"],
            "location": top_case["location"],
            "bag_code": top_case["id_tas"],
            "duration_text": f"ditinggal {menit:02d}:{detik:02d} menit",
            "detail_url": url_for("detail_kejadian", id_tas=top_case["id_tas"]),
        }

    hours_range = [7, 8, 9, 10, 11, 12, 13, 14, 15, 16]

    return {
        "waktu_sekarang": format_waktu_asli(),
        "person_today": person_today,
        "bag_today": bag_today,
        "online_cameras": online_cameras,
        "total_cameras": total_cameras,
        "kejadian_hari_ini": total_kejadian_hari_ini,
        "belum_ditangani": belum_ditangani,
        "sedang_ditangani": sedang_ditangani,
        "sudah_ditangani": sudah_ditangani,
        "alarm_palsu": alarm_palsu,
        "banner_alert": banner_alert,
        "hourly_labels": [f"{h:02d}" for h in hours_range],
        "hourly_values": [SESSION_CASES["hourly"].get(h, 0) for h in hours_range],
        "recent_logs": formatted_logs[:4],
    }


def generate_frames(cam_id=1):
    det = DETECTORS.get(cam_id, detector_cam1)
    t = getattr(det, "thread", None)
    if t is None or not t.is_alive():
        det.start()
    while True:
        frame_bytes = det.get_frame()
        if frame_bytes is not None:
            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n'
            )
        time.sleep(0.05)


@app.route('/', methods=['GET', 'POST'])
@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))

    active_tab = request.args.get('tab', 'login')

    if request.method == 'POST':
        identifier = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        remember = request.form.get('remember') == 'on'

        if not identifier or not password:
            flash('Nama lengkap / username atau email dan password wajib diisi.', 'error')
            return render_template('login.html', active_tab='login')

        id_norm = _normalize_display_name(identifier).lower()
        id_email = identifier.lower()

        user = User.query.filter(
            (db.func.lower(User.username) == id_norm)
            | (db.func.lower(User.full_name) == id_norm)
            | (db.func.lower(User.email) == id_email)
        ).first()

        if not user or not user.check_password(password):
            flash('Nama lengkap / username, email, atau password salah.', 'error')
            return render_template('login.html', active_tab='login')

        login_user(user, remember=remember)
        next_page = request.args.get('next')
        if next_page and next_page.startswith('/'):
            return redirect(next_page)
        return redirect(url_for('dashboard'))

    return render_template('login.html', active_tab=active_tab)


@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))

    if request.method == 'GET':
        return redirect(url_for('login', tab='register'))

    full_name = _normalize_display_name(request.form.get('full_name', ''))
    email = request.form.get('email', '').strip().lower()
    password = request.form.get('password', '')
    confirm_password = request.form.get('confirm_password', '')

    missing = []
    if not full_name:
        missing.append('Nama Lengkap')
    if not email:
        missing.append('Email')
    if not password:
        missing.append('Password')
    if not confirm_password:
        missing.append('Konfirmasi Password')

    if missing:
        flash(f"Field berikut wajib diisi: {', '.join(missing)}.", 'error')
        return render_template('login.html', active_tab='register', reg_form=request.form)

    if len(full_name) < 3:
        flash('Nama lengkap / username minimal 3 karakter.', 'error')
        return render_template('login.html', active_tab='register', reg_form=request.form)

    if '@' not in email or '.' not in email:
        flash('Format email tidak valid.', 'error')
        return render_template('login.html', active_tab='register', reg_form=request.form)

    if len(password) < 6:
        flash('Password minimal 6 karakter.', 'error')
        return render_template('login.html', active_tab='register', reg_form=request.form)

    if password != confirm_password:
        flash('Konfirmasi password tidak cocok dengan password.', 'error')
        return render_template('login.html', active_tab='register', reg_form=request.form)

    if User.query.filter(db.func.lower(User.username) == full_name.lower()).first():
        flash('Nama lengkap tersebut sudah terdaftar. Silakan gunakan nama lain.', 'error')
        return render_template('login.html', active_tab='register', reg_form=request.form)

    if User.query.filter(db.func.lower(User.email) == email).first():
        flash('Email sudah terdaftar. Silakan gunakan email lain atau langsung login.', 'error')
        return render_template('login.html', active_tab='register', reg_form=request.form)

    new_user = User(
        full_name=full_name,
        username=full_name,
        email=email,
        role='satpam',
    )
    new_user.set_password(password)
    db.session.add(new_user)
    db.session.commit()

    flash('Pendaftaran berhasil! Silakan masuk dengan nama lengkap atau email dan password Anda.', 'success')
    return redirect(url_for('login', tab='login'))


@app.route('/dashboard')
@login_required
def dashboard():
    dash = build_dashboard_data(start_if_needed=True)
    return render_template(
        'dashboard.html',
        user=current_user,
        dash=dash,
        waktu_sekarang=dash["waktu_sekarang"]
    )


@app.route('/live-monitoring')
@login_required
def live_monitoring():
    summary = build_live_summary(start_if_needed=True)
    return render_template(
        'live_monitoring.html',
        user=current_user,
        summary=summary,
        waktu_sekarang=summary["waktu_sekarang"]
    )


@app.route('/video_feed')
@app.route('/video_feed/<int:cam_id>')
@login_required
def video_feed(cam_id=1):
    return Response(generate_frames(cam_id), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/riwayat')
@login_required
def riwayat():
    ensure_detectors_started()
    cam1_raw = detector_cam1.get_snapshot_state() or {}
    cam2_raw = detector_cam2.get_snapshot_state() or {}
    _sync_session_abandoned_cases(cam1_raw, cam2_raw)

    ordered_keys = list(reversed(SESSION_CASES.get("order") or []))
    session_items = [
        SESSION_CASES["cases"][k]
        for k in ordered_keys
        if k in SESSION_CASES.get("cases", {})
    ]

    logs = []
    for idx, c in enumerate(session_items, start=1):
        dur_s = int(c.get("duration_s") or 0)
        cam_str = c.get("camera_id") or f"Kamera {int(c.get('cam_num') or 1):02d}"
        loc_str = c.get("location") or ("Perpustakaan Lt. 1" if "02" in cam_str else "Kantin Utama")
        det_state = (c.get("state") or "TEMP_UNATTENDED").upper()
        penanganan_str = c.get("penanganan") or c.get("status") or "Baru"

        logs.append({
            "no": idx,
            "case_key": c.get("case_key") or "",
            "waktu_tampil": c.get("waktu_tampil") or format_waktu_asli(),
            "kamera": cam_str,
            "lokasi": loc_str,
            "id_tas": c.get("id_tas") or "-",
            "status_deteksi": det_state,
            "status_deteksi_label": c.get("state_label") or det_state,
            "penanganan": penanganan_str,
            "kejadian": penanganan_str,
            "terpisah_3m_s": dur_s if det_state == "ABANDONED" else "-",
            "terpisah_2m_s": dur_s,
            "durasi_fmt": _format_durasi_label(dur_s),
            "snapshot": c.get("snapshot"),
        })

    return render_template(
        'riwayat.html',
        user=current_user,
        logs=logs,
        waktu_sekarang=format_waktu_asli()
    )


def _find_abandoned_snapshot(bag_code):
    save_path = os.path.join(ROOT_DIR, SAVE_DIR)
    if not os.path.exists(save_path):
        return None

    clean_code = (bag_code or "").strip()
    compact_code = "".join(c for c in clean_code if c.isalnum()).lower()

    candidates = []
    for fname in os.listdir(save_path):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        low_f = fname.lower()
        compact_f = "".join(c for c in low_f if c.isalnum())
        if not clean_code or (clean_code.lower() in low_f) or (compact_code and compact_code in compact_f):
            full_p = os.path.join(save_path, fname)
            candidates.append((os.path.getmtime(full_p), fname))

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1] if candidates else None


def _get_session_case_by_code(bag_code, case_key="", state="", cam_num=None):
    cases = SESSION_CASES.get("cases") or {}
    if case_key and case_key in cases:
        return cases[case_key]

    bag_code = (bag_code or "").strip()
    state_up = (state or "").strip().upper()
    if not bag_code:
        return None

    for key in reversed(SESSION_CASES.get("order") or []):
        item = cases.get(key)
        if not item or item.get("id_tas") != bag_code:
            continue
        if cam_num is not None and int(item.get("cam_num") or 0) != int(cam_num):
            continue
        if state_up and (item.get("state") or "").upper() != state_up:
            continue
        return item

    for key in reversed(SESSION_CASES.get("order") or []):
        item = cases.get(key)
        if item and item.get("id_tas") == bag_code:
            return item
    return None


@app.route('/detail-kejadian')
@app.route('/riwayat/detail')
@login_required
def detail_kejadian():
    ensure_detectors_started()
    bag_code = request.args.get('id_tas', '').strip()
    case_key = request.args.get('case_key', '').strip()
    req_state = request.args.get('state', '').strip().upper()
    req_cam = request.args.get('cam', '').strip()

    cam_num_filter = None
    if req_cam.isdigit():
        cam_num_filter = int(req_cam)
    elif "02" in req_cam:
        cam_num_filter = 2
    elif "01" in req_cam:
        cam_num_filter = 1

    cam1_raw = detector_cam1.get_snapshot_state() or {}
    cam2_raw = detector_cam2.get_snapshot_state() or {}
    _sync_session_abandoned_cases(cam1_raw, cam2_raw)

    session_case = _get_session_case_by_code(
        bag_code,
        case_key=case_key,
        state=req_state,
        cam_num=cam_num_filter,
    )

    all_logs = read_event_logs()
    logs = [
        r for r in all_logs
        if not bag_code or (r.get('id_tas') or '').strip() == bag_code
    ]
    latest_log = logs[0] if logs else {}

    matched_img = (session_case or {}).get("snapshot")
    if not matched_img:
        for cam_num, st in [(1, cam1_raw), (2, cam2_raw)]:
            if cam_num_filter is not None and cam_num != cam_num_filter:
                continue
            for b in (st.get("bags") or []):
                if (b.get("code") or "").strip() == bag_code and b.get("snapshot"):
                    matched_img = b.get("snapshot")
                    break
            if matched_img:
                break
    if not matched_img:
        matched_img = _find_abandoned_snapshot(bag_code)

    images = [matched_img] if matched_img else []

    if session_case:
        cam_name = session_case.get("camera_id") or "Kamera 01"
        loc_name = session_case.get("location") or ("Perpustakaan Lt. 1" if "02" in cam_name else "Kantin Utama")
        waktu_kejadian = session_case.get("waktu_tampil") or format_waktu_asli()
        durasi_tampil = _format_durasi_label(session_case.get("duration_s") or 0)
        status_deteksi = (session_case.get("state") or "TEMP_UNATTENDED").upper()
        status_deteksi_label = session_case.get("state_label") or status_deteksi
        status_awal = session_case.get("penanganan") or session_case.get("status") or "Baru"
    else:
        cam_name = (latest_log.get("kamera") if latest_log else "") or ("Kamera 02" if cam_num_filter == 2 else "Kamera 01")
        loc_name = (latest_log.get("lokasi") if latest_log else "") or ("Perpustakaan Lt. 1" if "02" in cam_name else "Kantin Utama")
        waktu_kejadian = (latest_log.get("waktu_tampil") if latest_log else "") or format_waktu_asli()
        if latest_log.get("terpisah_3m_s") not in (None, "", "-"):
            durasi_tampil = f"{latest_log.get('terpisah_3m_s')} detik"
        elif latest_log.get("terpisah_2m_s") not in (None, "", "-"):
            durasi_tampil = f"{latest_log.get('terpisah_2m_s')} detik"
        else:
            durasi_tampil = "0 detik"
        status_deteksi = req_state or "TEMP_UNATTENDED"
        status_deteksi_label = status_deteksi
        status_awal = _normalize_case_status(latest_log.get("kejadian")) if latest_log else "Baru"

    return render_template(
        'detail_kejadian.html',
        user=current_user,
        bag_code=bag_code,
        case_key=(session_case or {}).get("case_key", case_key),
        logs=logs,
        images=images,
        latest_log=latest_log,
        cam_name=cam_name,
        loc_name=loc_name,
        waktu_kejadian=waktu_kejadian,
        durasi_tampil=durasi_tampil,
        status_deteksi=status_deteksi,
        status_deteksi_label=status_deteksi_label,
        status_awal=status_awal,
        waktu_sekarang=format_waktu_asli()
    )


@app.route('/kamera')
@login_required
def kamera():
    summary = build_live_summary(start_if_needed=True)
    return render_template('live_monitoring.html', user=current_user, summary=summary, waktu_sekarang=summary["waktu_sekarang"])


@app.route('/pengaturan', methods=['GET', 'POST'])
@login_required
def pengaturan():
    if request.method == 'POST':
        action = (request.form.get('action') or 'profile').strip()

        if action == 'profile':
            new_name = _normalize_display_name(request.form.get('full_name', ''))
            new_email = request.form.get('email', '').strip().lower()

            if len(new_name) < 3:
                flash('Nama lengkap / username minimal 3 karakter.', 'error')
                return redirect(url_for('pengaturan') + '#akun')
            if '@' not in new_email or '.' not in new_email:
                flash('Format email tidak valid.', 'error')
                return redirect(url_for('pengaturan') + '#akun')

            dup_name = User.query.filter(
                User.id != current_user.id,
                db.func.lower(User.username) == new_name.lower()
            ).first()
            if dup_name:
                flash('Nama lengkap / username sudah digunakan akun lain.', 'error')
                return redirect(url_for('pengaturan') + '#akun')

            dup_email = User.query.filter(
                User.id != current_user.id,
                db.func.lower(User.email) == new_email
            ).first()
            if dup_email:
                flash('Email sudah digunakan akun lain.', 'error')
                return redirect(url_for('pengaturan') + '#akun')

            file = request.files.get('avatar')
            if file and file.filename:
                safe_name = secure_filename(file.filename)
                ext = os.path.splitext(safe_name)[1].lower()
                if ext not in ALLOWED_AVATAR_EXT:
                    flash('Format foto profil harus PNG, JPG, JPEG, atau WEBP.', 'error')
                    return redirect(url_for('pengaturan') + '#akun')

                file.seek(0, os.SEEK_END)
                size_bytes = file.tell()
                file.seek(0)
                if size_bytes > 2 * 1024 * 1024:
                    flash('Ukuran foto profil maksimal 2 MB.', 'error')
                    return redirect(url_for('pengaturan') + '#akun')

                if current_user.avatar_filename:
                    old_path = os.path.join(AVATAR_DIR, current_user.avatar_filename)
                    if os.path.exists(old_path):
                        try:
                            os.remove(old_path)
                        except OSError:
                            pass

                fname = f"user_{current_user.id}_{int(time.time())}{ext}"
                file.save(os.path.join(AVATAR_DIR, fname))
                current_user.avatar_filename = fname

            current_user.full_name = new_name
            current_user.username = new_name
            current_user.email = new_email
            db.session.commit()
            flash('Profil akun berhasil diperbarui.', 'success')
            return redirect(url_for('pengaturan') + '#akun')

        if action == 'remove_avatar':
            if current_user.avatar_filename:
                old_path = os.path.join(AVATAR_DIR, current_user.avatar_filename)
                if os.path.exists(old_path):
                    try:
                        os.remove(old_path)
                    except OSError:
                        pass
                current_user.avatar_filename = None
                db.session.commit()
                flash('Foto profil dihapus, kembali ke inisial.', 'success')
            return redirect(url_for('pengaturan') + '#akun')

        if action == 'password':
            curr_pw = request.form.get('current_password', '')
            new_pw = request.form.get('new_password', '')
            conf_pw = request.form.get('confirm_password', '')

            if not curr_pw or not current_user.check_password(curr_pw):
                flash('Password saat ini salah.', 'password_error')
                return redirect(url_for('pengaturan') + '#keamanan')
            if len(new_pw) < 6:
                flash('Password baru minimal 6 karakter.', 'password_error')
                return redirect(url_for('pengaturan') + '#keamanan')
            if new_pw != conf_pw:
                flash('Konfirmasi password baru tidak cocok.', 'password_error')
                return redirect(url_for('pengaturan') + '#keamanan')
            if new_pw == curr_pw:
                flash('Password baru harus berbeda dari password saat ini.', 'password_error')
                return redirect(url_for('pengaturan') + '#keamanan')

            current_user.set_password(new_pw)
            db.session.commit()
            flash('Password berhasil diganti.', 'password_success')
            return redirect(url_for('pengaturan') + '#keamanan')

    return render_template(
        'pengaturan.html',
        user=current_user,
        waktu_sekarang=format_waktu_asli(),
    )


@app.route('/kejadian/<path:filename>')
@login_required
def serve_kejadian_image(filename):
    return send_from_directory(os.path.join(ROOT_DIR, SAVE_DIR), filename)


BUKTI_DIR = os.path.join(ROOT_DIR, SAVE_DIR, "bukti")
os.makedirs(BUKTI_DIR, exist_ok=True)


@app.route('/kejadian/bukti/<path:filename>')
@login_required
def serve_bukti_image(filename):
    return send_from_directory(BUKTI_DIR, filename)


def _ensure_case_tracking(case_obj):
    if "progress_step" not in case_obj:
        case_obj["progress_step"] = 1
    if "bukti_photos" not in case_obj:
        case_obj["bukti_photos"] = []
    if "history" not in case_obj:
        case_obj["history"] = [
            {
                "step": 1,
                "label": "Tas tertinggal terdeteksi",
                "waktu": case_obj.get("waktu_tampil") or format_waktu_asli(),
                "catatan": "Terdeteksi otomatis oleh sistem YOLOv8.",
                "foto": None,
            }
        ]


@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))


@app.route('/api/status', methods=['GET'])
@login_required
def api_status():
    resp = jsonify(build_live_summary(start_if_needed=False))
    resp.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    return resp


@app.route('/api/live-summary', methods=['GET'])
@login_required
def api_live_summary():
    resp = jsonify(build_live_summary(start_if_needed=False))
    resp.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    return resp


@app.route('/api/dashboard-summary', methods=['GET'])
@login_required
def api_dashboard_summary():
    resp = jsonify(build_dashboard_data(start_if_needed=False))
    resp.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    return resp


@app.route('/api/review', methods=['POST'])
@login_required
def api_review():
    data = request.get_json(silent=True) or request.form
    bag_code = data.get('bag_code', 'ALL')
    decision = data.get('decision', '').upper()
    catatan = data.get('catatan', '').strip()

    status_map = {
        'CONFIRMED': 'Sedang ditangani',
        'RESOLVED': 'Selesai',
        'FALSE_ALARM': 'Alarm palsu',
    }
    if decision not in status_map:
        return jsonify({"ok": False, "message": "Keputusan tidak valid"}), 400

    for det in DETECTORS.values():
        if decision in ('CONFIRMED', 'RESOLVED'):
            det.submit_review(bag_code, 'CONFIRMED')
        elif decision == 'FALSE_ALARM':
            det.submit_review(bag_code, 'FALSE_ALARM')

    log_file = os.path.join(ROOT_DIR, LOG_PATH)
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    label_status = status_map[decision]
    waktu_klik = format_waktu_asli()

    uploaded_file = request.files.get('foto') if request.files else None
    saved_foto_url = None
    if uploaded_file and uploaded_file.filename:
        ext = os.path.splitext(uploaded_file.filename)[1].lower()
        if ext not in ('.jpg', '.jpeg', '.png', '.webp'):
            ext = '.jpg'
        safe_code = "".join(c if c.isalnum() else "_" for c in (bag_code or "tas"))
        fname = f"bukti_{safe_code}_{int(time.time())}{ext}"
        uploaded_file.save(os.path.join(BUKTI_DIR, fname))
        saved_foto_url = url_for('serve_bukti_image', filename=fname)

    step_by_decision = {
        'CONFIRMED': 2,
        'RESOLVED': 4,
        'FALSE_ALARM': 4,
    }
    label_by_decision = {
        'CONFIRMED': 'Mulai tangani & amankan tas',
        'RESOLVED': 'Tas dikembalikan ke pemilik (Selesai)',
        'FALSE_ALARM': 'Ditandai sebagai alarm palsu',
    }

    for case_item in SESSION_CASES["cases"].values():
        same_bag = (bag_code in ("ALL", "")) or (case_item["id_tas"] == bag_code)
        if same_bag and case_item["status"] in ("Baru", "Sedang ditangani"):
            _ensure_case_tracking(case_item)
            case_item["penanganan"] = label_status
            case_item["status"] = label_status
            case_item["waktu_tampil"] = waktu_klik
            case_item["progress_step"] = max(case_item["progress_step"], step_by_decision[decision])
            if catatan:
                case_item["catatan"] = catatan
            if saved_foto_url:
                case_item["bukti_photos"].append({
                    "url": saved_foto_url,
                    "waktu": waktu_klik,
                    "catatan": catatan or label_status,
                })
            case_item["history"].append({
                "step": step_by_decision[decision],
                "label": label_by_decision[decision],
                "waktu": waktu_klik,
                "catatan": catatan or "-",
                "foto": saved_foto_url,
            })

    fieldnames = [
        "waktu_video_s", "id_tas", "jenis", "kejadian",
        "jarak_penjaga_m", "terpisah_2m_s", "terpisah_3m_s",
        "waktu_tampil", "catatan"
    ]

    existing_rows = []
    if os.path.exists(log_file):
        with open(log_file, encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for r in reader:
                existing_rows.append({col: r.get(col, "") for col in fieldnames})

    updated = False
    for r in reversed(existing_rows):
        same_bag = (r.get("id_tas") == bag_code) or (bag_code in ("ALL", ""))
        st_now = _normalize_case_status(r.get("kejadian"))
        if same_bag and st_now in ("Baru", "Sedang ditangani"):
            r["kejadian"] = label_status
            r["waktu_tampil"] = waktu_klik
            if catatan:
                r["catatan"] = catatan
            updated = True
            break

    if not updated:
        existing_rows.append({
            "waktu_video_s": "-",
            "id_tas": bag_code,
            "jenis": "bag",
            "kejadian": label_status,
            "jarak_penjaga_m": "-",
            "terpisah_2m_s": "-",
            "terpisah_3m_s": "-",
            "waktu_tampil": waktu_klik,
            "catatan": catatan,
        })

    with open(log_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing_rows)

    return jsonify({
        "ok": True,
        "bag_code": bag_code,
        "decision": decision,
        "status_label": label_status,
        "waktu": waktu_klik,
        "updated": updated,
        "foto_url": saved_foto_url,
    })


@app.route('/api/riwayat', methods=['GET'])
@login_required
def api_riwayat():
    return jsonify({"logs": read_event_logs(), "waktu_sekarang": format_waktu_asli()})


if __name__ == '__main__':
    app.run(debug=True, use_reloader=False, port=5000)