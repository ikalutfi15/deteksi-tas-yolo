import csv
import os
import sys
import time
from datetime import datetime
from flask import (
    Flask, render_template, Response, request,
    redirect, url_for, flash, jsonify, send_from_directory
)
from flask_sqlalchemy import SQLAlchemy
from flask_login import (
    LoginManager, UserMixin, login_user,
    login_required, logout_user, current_user
)

WEB_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(WEB_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

os.chdir(ROOT_DIR)

from deteksi_tas import DetectionService, SAVE_DIR, LOG_PATH

app = Flask(__name__)
app.config['SECRET_KEY'] = 'kunci-rahasia-skripsi-ta'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(WEB_DIR, 'instance', 'database.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

import numpy as np
from flask.json.provider import DefaultJSONProvider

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

# Dua kamera: Kamera 01 (video_uji16.mp4) dan Kamera 02 (video_uji2.mp4)
detector_cam1 = DetectionService(
    source="video_uji16.mp4",
    base_dir=ROOT_DIR,
    camera_id="Kamera 01",
    location="Kantin Utama",
    tracker_name="bytetrack_cam1.yaml",
)
detector_cam2 = DetectionService(
    source="video_uji2.mp4",
    base_dir=ROOT_DIR,
    camera_id="Kamera 02",
    location="Perpustakaan Lt. 1",
    tracker_name="bytetrack_cam2.yaml",
)
DETECTORS = {
    1: detector_cam1,
    2: detector_cam2,
}


class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(100), nullable=False)
    role = db.Column(db.String(20), nullable=False)


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


with app.app_context():
    os.makedirs(os.path.join(WEB_DIR, 'instance'), exist_ok=True)
    db.create_all()
    if not User.query.filter_by(username='admin').first():
        db.session.add(User(username='admin', password='123', role='admin'))
        db.session.add(User(username='satpam', password='123', role='satpam'))
        db.session.commit()


def ensure_detectors_started():
    for det in DETECTORS.values():
        t = getattr(det, "thread", None)
        if t is None or not t.is_alive():
            det.start()

def format_waktu_asli():
    return datetime.now().strftime("%d %b %Y %H:%M")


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


def generate_frames(cam_id=1):
    det = DETECTORS.get(cam_id, detector_cam1)
    t = getattr(det, "thread", None)
    if t is None or not t.is_alive():
        det.start()
    while True:
        frame_bytes = det.get_frame()
        if frame_bytes is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.03)


@app.route('/', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        user = User.query.filter_by(username=username, password=password).first()
        if user:
            login_user(user)
            return redirect(url_for('dashboard'))
        flash('Username atau Password salah!')
    return render_template('login.html')


@app.route('/dashboard')
@login_required
def dashboard():
    ensure_detectors_started()
    state = detector_cam1.get_snapshot_state()
    logs = read_event_logs()[:10]
    return render_template(
        'dashboard.html',
        user=current_user,
        state=state,
        logs=logs,
        waktu_sekarang=format_waktu_asli()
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
    logs = read_event_logs()
    return render_template(
        'riwayat.html',
        user=current_user,
        logs=logs,
        waktu_sekarang=format_waktu_asli()
    )


@app.route('/detail-kejadian')
@app.route('/riwayat/detail')
@login_required
def detail_kejadian():
    bag_code = request.args.get('id_tas', '')
    logs = [r for r in read_event_logs() if not bag_code or r.get('id_tas') == bag_code]
    save_path = os.path.join(ROOT_DIR, SAVE_DIR)
    images = []
    if os.path.exists(save_path):
        images = sorted(
            [f for f in os.listdir(save_path) if f.endswith('.jpg') and (not bag_code or bag_code in f)],
            reverse=True
        )
    latest_log = logs[0] if logs else {}
    return render_template(
        'detail_kejadian.html',
        user=current_user,
        bag_code=bag_code,
        logs=logs,
        images=images,
        latest_log=latest_log,
        waktu_sekarang=format_waktu_asli()
    )


@app.route('/kamera')
@login_required
def kamera():
    summary = build_live_summary(start_if_needed=True)
    return render_template('live_monitoring.html', user=current_user, summary=summary, waktu_sekarang=summary["waktu_sekarang"])


@app.route('/pengaturan')
@login_required
def pengaturan():
    return redirect(url_for('dashboard'))


@app.route('/kejadian/<path:filename>')
@login_required
def serve_kejadian_image(filename):
    return send_from_directory(os.path.join(ROOT_DIR, SAVE_DIR), filename)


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
    if decision == 'RESOLVED':
        for r in reversed(existing_rows):
            same_bag = (r.get("id_tas") == bag_code) or (bag_code in ("ALL", "01(A)", ""))
            if same_bag and r.get("kejadian") == "Sedang ditangani":
                r["kejadian"] = "Selesai"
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
        "updated": updated
    })


@app.route('/api/riwayat', methods=['GET'])
@login_required
def api_riwayat():
    return jsonify({"logs": read_event_logs(), "waktu_sekarang": format_waktu_asli()})


if __name__ == '__main__':
    app.run(debug=True, use_reloader=False, port=5000)