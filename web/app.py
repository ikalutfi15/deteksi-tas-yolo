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

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

detector = DetectionService(base_dir=ROOT_DIR)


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


def generate_frames():
    detector.start()
    while True:
        frame_bytes = detector.get_frame()
        if frame_bytes is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.04)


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
    detector.start()
    state = detector.get_snapshot_state()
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
    detector.start()
    return render_template(
        'live_monitoring.html',
        user=current_user,
        waktu_sekarang=format_waktu_asli()
    )


@app.route('/video_feed')
@login_required
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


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
    data = detector.get_snapshot_state()
    data['waktu_sekarang'] = format_waktu_asli()
    return jsonify(data)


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

    if decision in ('CONFIRMED', 'RESOLVED'):
        detector.submit_review(bag_code, 'CONFIRMED')
    elif decision == 'FALSE_ALARM':
        detector.submit_review(bag_code, 'FALSE_ALARM')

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
    # Jika diselesaikan (RESOLVED), cari baris 'Sedang ditangani' terakhir yang cocok lalu ubah jadi 'Selesai'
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