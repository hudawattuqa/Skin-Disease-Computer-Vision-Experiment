"""DermaVision dashboard + REAL PanDerm Experiment 12 inference (no demo scores).

Run: streamlit run app.py
Keeps the exact model/preprocessing in inference_engine.py from the validated starter.
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
from datetime import datetime
from html import escape
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from inference_engine import CLASSES, PanDermPredictor

BASE = Path(__file__).resolve().parent
CHECKPOINT = Path(os.environ.get("DERMAVISION_CHECKPOINT", str(BASE / "weights" / "ft_best_state.pt")))
REPO = Path(os.environ.get("DERMAVISION_PANDERM_REPO", str(BASE / "vendor" / "PanDerm")))
MODEL_SOURCE = REPO / "classification" / "models" / "modeling_finetune.py"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000

st.set_page_config(page_title="DermaVision | Analisis Foto Kulit", page_icon="🔬", layout="wide", initial_sidebar_state="collapsed")
st.markdown("<style>" + (BASE / "assets" / "style.css").read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat model PanDerm (sekali per sesi server)…")
def load_predictor(checkpoint_path: str, repo_dir: str) -> PanDermPredictor:
    """Cached torch model; prediction method has a thread lock in the shared engine."""
    return PanDermPredictor.from_checkpoint(checkpoint_path, repo_dir, device="auto")


def validated_photo(upload):
    """Load into memory only, validate bytes/pixels and correct EXIF orientation."""
    if upload is None:
        return None, None, None
    raw = upload.getvalue()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("Ukuran foto melebihi 10 MB.")
    digest = hashlib.sha256(raw).hexdigest()
    try:
        with Image.open(io.BytesIO(raw)) as handle:
            if handle.width * handle.height > MAX_IMAGE_PIXELS:
                raise ValueError("Resolusi gambar terlalu besar (maksimal 40 megapiksel).")
            img = ImageOps.exif_transpose(handle)
            img.load()
            img = img.convert("RGB")
        return img, digest, (img.width, img.height)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("File tidak dapat dibaca sebagai foto yang valid.") from exc


def image_data_url(photo: Image.Image) -> str:
    # Only display a downscaled preview. Inference still receives the original RGB PIL image.
    preview = photo.copy()
    preview.thumbnail((1250, 1100), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=84, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def block(content: str):
    st.markdown(content, unsafe_allow_html=True)


def card(title: str, icon: str, content: str, extra_class: str = "") -> str:
    return f'<section class="dv-card {extra_class}"><div class="dv-card-title"><span class="dv-card-icon">{icon}</span>{escape(title)}</div>{content}</section>'


def view_stage(photo: Image.Image | None, pred) -> None:
    if photo is None:
        scene = ('<div class="dv-photo-placeholder">'
                 '<svg viewBox="0 0 72 72"><rect x="7" y="13" width="58" height="45" rx="9"/>'
                 '<circle cx="24" cy="28" r="6"/><path d="M12 53l18-17 9 9 8-8 14 15"/></svg>'
                 '<b>Foto kulit Anda</b><span>Unggah JPG, PNG, atau WEBP untuk mulai</span></div>')
    else:
        scene = f'<img src="{image_data_url(photo)}" alt="Foto kulit yang diunggah untuk dianalisis" />'
    first_name = escape(pred.class_name) if pred else ("Siap dianalisis" if photo is not None else "Belum ada foto")
    first_score = f"{pred.model_score:.1%}" if pred else "—"
    if pred:
        ranked = sorted(pred.probabilities, key=lambda kv: kv[1], reverse=True)
        second_label, second_value = escape(ranked[1][0]), f"{ranked[1][1]:.1%}"
    else:
        second_label, second_value = "—", "Menunggu hasil"
    quality_title = "RGB / 224px" if photo is not None else "Siap upload"
    # This is a preprocessing status, NOT a fabricated medical image-quality score.
    block(f'''
    <section class="dv-stage" aria-label="Pratinjau dan hasil prediksi">
      <div class="dv-ticker"></div><div class="dv-photo-wrap">{scene}</div>
      <div class="dv-floating dv-float-class"><small><span class="dv-icon-dot">▧</span>Kelas teratas</small><strong>{first_name}</strong><em>Prediksi PanDerm Base</em></div>
      <div class="dv-floating dv-float-conf"><small><span class="dv-icon-dot">◎</span>Skor softmax</small><strong>{first_score}</strong><em>Bukan kepastian diagnosis</em></div>
      <div class="dv-floating dv-float-quality"><small><span class="dv-icon-dot">▧</span>Input gambar</small><strong>{quality_title}</strong><em>Resize + padding saat inferensi</em></div>
      <div class="dv-floating dv-float-second"><small><span class="dv-icon-dot">☆</span>Prediksi kedua</small><strong>{second_label}</strong><em>{second_value}</em></div>
    </section>''')


def top_prediction(pred):
    if pred:
        value = f'<div class="dv-top-prediction"><span class="name">{escape(pred.class_name)}</span><span class="percent">{pred.model_score:.1%}</span></div><div class="dv-session-note">Skor model, bukan probabilitas diagnosis</div>'
    else:
        value = '<div class="dv-top-prediction"><span class="name">Belum ada hasil</span><span class="percent">—</span></div><div class="dv-session-note">Upload foto, lalu klik Analisis</div>'
    block(card("Top Prediction", "✺", value))


def model_info(pred, ready):
    runtime = f"{pred.inference_seconds:.3f} s" if pred else "—"
    dev = escape(pred.device.upper()) if pred else "—"
    status = "Siap" if ready else "Perlu disiapkan"
    rows = [("Arsitektur", "PanDerm ViT-B/16"), ("Checkpoint", "Exp 12 — Fine-Tuning"), ("Inference", runtime), ("Perangkat", dev), ("Status model", status)]
    detail = "".join(f'<div class="dv-kv"><span>{escape(k)}</span><b>{escape(v)}</b></div>' for k, v in rows)
    block(card("Model Info", "⬡", detail))


def softmax_panel(pred):
    if pred is None:
        display = '<div class="dv-muted">Delapan skor akan muncul setelah foto dianalisis.</div>'
    else:
        rows = sorted(pred.probabilities, key=lambda kv:kv[1],reverse=True)
        display = ''.join(
            f'<div class="dv-score-row"><span class="label">{escape(name)}</span>'
            f'<div class="bar"><div class="fill" style="width:{max(0,min(score*100,100)):.3f}%"></div></div>'
            f'<span class="pct">{score:.1%}</span></div>' for name,score in rows
        )
    block(card("Softmax Probabilities", "▥", display))


def detailed_scores(pred):
    if pred is None:
        value = '<div class="dv-muted">Nilai softmax dalam bentuk desimal akan tampil di sini.</div>'
    else:
        rows = sorted(pred.probabilities, key=lambda kv:kv[1],reverse=True)
        value = ''.join(f'<div class="dv-raw-row"><span>{escape(name)}</span><strong>{score:.4f}</strong></div>' for name,score in rows[:5])
        value += '<div class="dv-session-note">8 kelas lengkap ditampilkan pada grafik di samping.</div>'
    block(card("Detailed Scores", "◎",value))


def recent_analysis():
    history = st.session_state.get("dv_history", [])
    if not history:
        value='<div class="dv-muted">Belum ada riwayat sesi. Hasil yang dianalisis akan muncul di sini.</div>'
    else:
        value = ''.join(
            '<div class="dv-history-row"><span class="dv-history-dot">✦</span>'
            f'<div class="dv-history-details"><b>{escape(item["class_name"])}</b><small>{escape(item["at"])}</small></div>'
            f'<span class="dv-history-score">{item["score"]:.1%}</span></div>' for item in history[-3:][::-1]
        )
    value += '<div class="dv-session-note">Hanya disimpan selama sesi; foto tidak disimpan ke disk.</div>'
    block(card("Recent Analysis", "↺",value))


def safety_note():
    block(card("Catatan penggunaan", "✚",
        '<div class="dv-safety">Hasil ini adalah prediksi AI, bukan diagnosis medis. '
        'Skor softmax belum dikalibrasi sebagai tingkat kepastian klinis.</div>'
        '<div class="dv-list-note">✓ Untuk evaluasi medis, konsultasikan keluhan dengan tenaga kesehatan.</div>'
        '<div class="dv-list-note">✓ Foto di luar 8 kelas atau dengan kualitas rendah tetap dapat memperoleh prediksi yang keliru.</div>'
    ))


def dashboard():
    ready = CHECKPOINT.is_file() and MODEL_SOURCE.is_file()
    if not ready:
        st.info("Mode persiapan: foto bisa dipratinjau, tetapi prediksi nyata belum tersedia hingga checkpoint dan source PanDerm dipasang. Tidak ada nilai simulasi.")
    left, right = st.columns([1.13,1],gap="large")
    with left:
        stage_slot = st.empty()  # reserve the large image area ABOVE the upload control
        block('<div class="dv-uploader-heading">Upload a Skin Image</div><div class="dv-uploader-hint">Pilih gambar di bawah, lalu jalankan analisis pada model PanDerm.</div>')
        upload = st.file_uploader("Unggah foto kulit (JPG, PNG, WEBP; maksimal 10 MB)", type=["jpg","jpeg","png","webp"], help="Foto diproses secara lokal oleh server Streamlit; tidak disimpan ke disk oleh aplikasi ini.", label_visibility="collapsed",key="dv_upload")
        photo = digest = dims = None
        if upload is not None:
            try:
                photo, digest, dims = validated_photo(upload)
            except ValueError as exc:
                st.error(str(exc))
        pred = st.session_state.get("dv_prediction") if digest and digest == st.session_state.get("dv_result_digest") else None
        with stage_slot:
            view_stage(photo,pred)
        pressed = st.button("🔬  Analisis gambar",type="primary",disabled=(photo is None or not ready),use_container_width=True,key="dv_analyze")
        if pressed and photo is not None:
            try:
                with st.spinner("PanDerm sedang menganalisis gambar…"):
                    result = load_predictor(str(CHECKPOINT),str(REPO)).predict(photo)
                st.session_state["dv_prediction"] = result
                st.session_state["dv_result_digest"] = digest
                st.session_state.setdefault("dv_history", []).append({
                    "class_name":result.class_name,"score":result.model_score,
                    "at":datetime.now().strftime("%d %b %Y · %H:%M"),"digest":digest[:12]})
                st.rerun()
            except Exception as exc:
                st.error(f"Inference gagal: {exc}")
                st.caption("Jika uji CLI sebelumnya berhasil, cek bahwa jalur checkpoint dan folder kode PanDerm sama dengan folder aplikasi ini.")
        if photo is not None and dims:
            st.caption(f"Foto: {dims[0]} × {dims[1]} piksel · 8 kelas · skor hanya muncul dari model asli")
        elif not ready:
            st.caption(f"Bobot diharapkan: {CHECKPOINT}")
    with right:
        a,b=st.columns([1.13,1],gap="small")
        with a: top_prediction(pred)
        with b: model_info(pred,ready)
        a,b=st.columns([1.13,1],gap="small")
        with a: softmax_panel(pred)
        with b: detailed_scores(pred)
        a,b=st.columns([1.13,1],gap="small")
        with a: recent_analysis()
        with b: safety_note()
    block('<div class="dv-footnote">DermaVision · Prototype penelitian klasifikasi penyakit kulit · Bukan alat diagnosis medis</div>')


def history_page():
    block('<div class="dv-section"><h2>Riwayat analisis dalam sesi ini</h2><p>Riwayat hanya berada di memori sesi Streamlit dan akan hilang saat sesi berakhir. Gambar tidak disimpan oleh aplikasi.</p></div>')
    entries = st.session_state.get("dv_history",[])
    if not entries:
        st.info("Belum ada hasil inference di sesi ini.")
    else:
        for ix,row in enumerate(entries[::-1],start=1):
            st.write(f'**{ix}. {row["class_name"]}** · skor {row["score"]:.1%} · {row["at"]}')
        if st.button("Hapus riwayat sesi",type="secondary"):
            st.session_state["dv_history"] = []
            st.rerun()


def model_page():
    block('<div class="dv-section"><h2>Model yang digunakan</h2><p>PanDerm Base (ViT-B/16) hasil fine-tuning Experiment 12. Model memproses gambar dengan normalisasi yang sama seperti saat training, kemudian menghasilkan delapan logits dan skor softmax.</p></div>')
    st.write("**Sumber model:** PanDerm Base · checkpoint terbaik `ft_best_state.pt` dari Experiment 12")
    st.write("**Preprocessing:** RGB → resize dengan mempertahankan rasio dan padding hitam 224×224 → tensor → normalisasi mean `[0.485,0.456,0.406]`, std `[0.228,0.224,0.225]`.")
    st.write("**Kelas dalam urutan checkpoint:**", ", ".join(CLASSES))
    st.write("**Hasil eksperimen sebelumnya:** Test Accuracy 83,68%; Macro F1 84,35% pada split pengujian proyek.")
    st.warning("Performa di dataset eksperimen tidak menjamin ketepatan pada foto pengguna atau populasi lain.")


def about_page():
    block('<div class="dv-section"><h2>Tentang DermaVision</h2><p>Prototipe dashboard untuk proyek penelitian klasifikasi delapan kategori kondisi kulit. Website hanya menampilkan prediksi dan informasi skor dari model yang telah dilatih.</p></div>')
    st.write("**Penggunaan:** unggah satu foto kulit, klik Analisis, lalu lihat prediksi teratas dan skor model untuk delapan kelas.")
    st.write("**Privasi contoh ini:** foto tidak disimpan ke file oleh kode aplikasi, namun pemrosesan tetap berlangsung di server tempat Streamlit berjalan. Hindari mengunggah data sensitif pada server yang tidak dipercaya.")
    st.write("**Batasan:** model hanya mengenali delapan label training dan belum dikalibrasi untuk kepastian klinis.")


# HEADER
h1,h2,h3=st.columns([.29,.60,.11],gap="small")
with h1:
    block('<div class="dv-brand"><span class="dv-brand-icon"><i></i><i></i><i></i><i></i></span><span class="dv-brand-name">DermaVision</span></div>')
with h2:
    page=st.radio("Menu navigasi",options=["Dashboard","Upload","History","Model","About"],horizontal=True,label_visibility="collapsed",key="dv_nav")
with h3:
    block('<div class="dv-top-tag">AI · Skin Analysis</div>')

if page in ("Dashboard","Upload"):
    dashboard()
elif page == "History":
    history_page()
elif page == "Model":
    model_page()
else:
    about_page()
