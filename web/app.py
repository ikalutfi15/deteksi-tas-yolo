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


class IncidentReview(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    bag_code = db.Column(db.String(50), index=True, nullable=False)
    decision = db.Column(db.String(30), nullable=False)       # CONFIRMED, RESOLVED, FALSE_ALARM
    status_label = db.Column(db.String(50), nullable=False)   # Sedang ditangani, Selesai, Alarm palsu
    catatan = db.Column(db.Text, nullable=True)
    petugas = db.Column(db.String(100), nullable=True)
    updated_at = db.Column(db.DateTime, default=datetime.now, onupdate=datetime.now, nullable=False)


with app.app_context():
    os.makedirs(os.path.join(WEB_DIR, 'instance'), exist_ok=True)
    db.create_all()
    if not User.query.filter_by(username='admin').first():
        db.session.add(User(username='admin', password='123', role='admin'))
        db.session.add(User(username='satpam', password='123', role='satpam'))
        db.session.commit()


def format_waktu_asli():
    return datetime.now().strftime("%d %b %Y %H:%M")


def normalize_bag_code(code):
    val = (code or "").strip()
    if len(val) > 1 and val[0].upper() == "L" and val[1:2].isdigit():
        return val[1:]
    return val


def get_latest_reviews_by_bag():
    reviews = IncidentReview.query.order_by(IncidentReview.id.desc()).all()
    latest = {}
    for rev in reviews:
        norm = normalize_bag_code(rev.bag_code)
        if norm and norm not in latest:
            latest[norm] = rev
    return latest


def read_event_logs():
    log_file = os.path.join(ROOT_DIR, LOG_PATH)
    if not os.path.exists(log_file):
        return []

    latest_reviews = get_latest_reviews_by_bag()
    rows = []
    with open(log_file, encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            clean_row = {k: (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k}
            raw_code = clean_row.get('id_tas', '')
            norm_code = normalize_bag_code(raw_code)
            clean_row['no'] = idx
            clean_row['id_tas_raw'] = raw_code
            clean_row['id_tas'] = norm_code

            try:
                detik_video = float(clean_row.get('waktu_video_s') or 0)
                menit = int(detik_video // 60)
                sisa_detik = int(detik_video % 60)
                clean_row['waktu_tampil'] = f"Detik ke-{int(detik_video)} ({menit:02d}:{sisa_detik:02d})"
            except (ValueError, TypeError):
                clean_row['waktu_tampil'] = clean_row.get('waktu_tampil') or format_waktu_asli()

            rev = latest_reviews.get(norm_code)
            if rev:
                clean_row['review_decision'] = rev.decision
                clean_row['review_status_label'] = rev.status_label
                clean_row['review_catatan'] = rev.catatan or ''
                clean_row['review_petugas'] = rev.petugas or ''
                clean_row['review_waktu'] = rev.updated_at.strftime("%d %b %Y %H:%M")
                clean_row['status_tampil'] = rev.status_label
            else:
                clean_row['review_decision'] = ''
                clean_row['review_status_label'] = ''
                clean_row['review_catatan'] = ''
                clean_row['review_petugas'] = ''
                clean_row['review_waktu'] = ''
                clean_row['status_tampil'] = clean_row.get('kejadian') or 'Baru'

            rows.append(clean_row)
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
    raw_bag_code = request.args.get('id_tas', '')
    bag_code = normalize_bag_code(raw_bag_code)
    all_logs = read_event_logs()
    logs = [r for r in all_logs if not bag_code or normalize_bag_code(r.get('id_tas', '')) == bag_code]

    save_path = os.path.join(ROOT_DIR, SAVE_DIR)
    images = []
    if os.path.exists(save_path):
        target_token = f"tas_{bag_code}_" if bag_code else ""
        images = sorted(
            [
                f for f in os.listdir(save_path)
                if f.lower().endswith('.jpg') and (not target_token or target_token in f)
            ],
            reverse=True
        )

    latest_log = logs[0] if logs else {}
    latest_review = (
        IncidentReview.query.filter_by(bag_code=bag_code)
        .order_by(IncidentReview.id.desc())
        .first()
        if bag_code else None
    )

    return render_template(
        'detail_kejadian.html',
        user=current_user,
        bag_code=bag_code,
        logs=logs,
        images=images,
        latest_log=latest_log,
        latest_review=latest_review,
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
    bag_code = normalize_bag_code(data.get('bag_code', 'ALL')) or 'ALL'
    decision = (data.get('decision') or '').strip().upper()
    catatan = (data.get('catatan') or '').strip()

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

    label_status = status_map[decision]
    review_entry = IncidentReview(
        bag_code=bag_code,
        decision=decision,
        status_label=label_status,
        catatan=catatan,
        petugas=current_user.username if current_user.is_authenticated else 'system',
    )
    db.session.add(review_entry)
    db.session.commit()

    waktu_klik = review_entry.updated_at.strftime("%d %b %Y %H:%M")

    return jsonify({
        "ok": True,
        "id": review_entry.id,
        "bag_code": bag_code,
        "decision": decision,
        "status_label": label_status,
        "catatan": catatan,
        "petugas": review_entry.petugas,
        "waktu": waktu_klik,
    })


@app.route('/api/riwayat', methods=['GET'])
@login_required
def api_riwayat():
    return jsonify({"logs": read_event_logs(), "waktu_sekarang": format_waktu_asli()})


if __name__ == '__main__':
    app.run(debug=True, use_reloader=False, port=5000)