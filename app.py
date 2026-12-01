import os
import streamlit as st
from PIL import Image
import plotly.express as px
from ultralytics import YOLO
from analyzer import analyze_traffic

# 1. Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="Smart Traffic & Vehicle Analyzer",
    page_icon="🚦",
    layout="wide"
)

# 2. Load Model YOLO dengan Caching (agar tidak reload berulang kali)
@st.cache_resource
def load_model(model_path):
    return YOLO(model_path)

MODEL_PATH = os.path.join("models", "best.pt")

if not os.path.exists(MODEL_PATH):
    st.error(f"File model tidak ditemukan di `{MODEL_PATH}`. Pastikan `best.pt` sudah ditaruh di folder `models/`.")
    st.stop()

model = load_model(MODEL_PATH)

# 3. Sidebar: Pengaturan Parameter & Input Gambar
st.sidebar.header("⚙️ Pengaturan Deteksi")

conf_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.40,
    step=0.05,
    help="Batas minimum keyakinan model. Naikkan nilai ini untuk mengurangi false positive pada background."
)

iou_threshold = st.sidebar.slider(
    "IoU Threshold (NMS)",
    min_value=0.10,
    max_value=0.90,
    value=0.45,
    step=0.05,
    help="Batas tumpang tindih bounding box untuk Non-Maximum Suppression."
)

st.sidebar.markdown("---")
st.sidebar.header("🖼️ Sumber Gambar")
input_mode = st.sidebar.radio("Pilih metode input:", ["Gunakan Gambar Sampel", "Upload Gambar Sendiri"])

selected_image = None
image_caption = ""

if input_mode == "Gunakan Gambar Sampel":
    sample_dir = "samples"
    sample_files = sorted([f for f in os.listdir(sample_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]) if os.path.exists(sample_dir) else []
    
    if sample_files:
        chosen_sample = st.sidebar.selectbox("Pilih sampel jalan raya:", sample_files)
        sample_path = os.path.join(sample_dir, chosen_sample)
        selected_image = Image.open(sample_path).convert("RGB")
        image_caption = f"Sampel: {chosen_sample}"
    else:
        st.sidebar.warning("Folder `samples/` masih kosong.")
else:
    uploaded_file = st.sidebar.file_uploader("Upload foto lalu lintas (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        selected_image = Image.open(uploaded_file).convert("RGB")
        image_caption = f"Uploaded: {uploaded_file.name}"

# 4. Header Utama
st.title("🚦 Sistem Deteksi Kendaraan & Analisis Kepadatan Lalu Lintas")
st.markdown(
    "Aplikasi berbasis **YOLO11s** untuk mendeteksi objek kendaraan (`Car`, `Van`, `Bus`), "
    "menghitung beban jalan dalam **Satuan Mobil Penumpang (SMP)**, serta mengestimasi tingkat kepadatan arus lalu lintas."
)

# 5. Eksekusi Deteksi & Analisis
if selected_image is not None:
    with st.spinner("Menganalisis objek kendaraan..."):
        # Jalankan inferensi YOLO
        results = model.predict(
            source=selected_image,
            conf=conf_threshold,
            iou=iou_threshold,
            verbose=False
        )
        result = results[0]

        # Render gambar dengan bounding box hasil deteksi (konversi BGR ke RGB)
        annotated_bgr = result.plot()
        annotated_rgb = annotated_bgr[:, :, ::-1]

        # Ekstrak data deteksi untuk dikirim ke analyzer.py
        detections = []
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            cls_name = result.names[cls_id]
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append({
                "class_name": cls_name,
                "confidence": conf,
                "bbox": (x1, y1, x2, y2)
            })

        # Jalankan analisis lalu lintas
        img_w, img_h = selected_image.size
        analysis = analyze_traffic(detections, img_w, img_h)

    # 6. Tampilkan Visualisasi Perbandingan Gambar
    st.subheader("1. Visualisasi Deteksi Objek")
    col_img1, col_img2 = st.columns(2)
    with col_img1:
        st.image(selected_image, caption=f"Gambar Asli ({image_caption})", use_container_width=True)
    with col_img2:
        st.image(annotated_rgb, caption=f"Hasil Deteksi (Conf ≥ {conf_threshold:.2f})", use_container_width=True)

    st.markdown("---")

    # 7. Ringkasan Hitungan & Status Kepadatan
    st.subheader("2. Ringkasan Jumlah Kendaraan & Estimasi Kepadatan")
    
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("🚗 Car (SMP 1.0)", analysis["counts"]["car"], f"Avg Conf: {analysis['avg_conf']['car']}%")
    m2.metric("🚐 Van (SMP 1.2)", analysis["counts"]["van"], f"Avg Conf: {analysis['avg_conf']['van']}%")
    m3.metric("🚌 Bus (SMP 2.5)", analysis["counts"]["bus"], f"Avg Conf: {analysis['avg_conf']['bus']}%")
    m4.metric("Total Kendaraan", analysis["total_vehicles"])
    m5.metric("Total Beban (SMP)", analysis["total_smp"], f"Okupansi: {analysis['occupancy_pct']}%")

    # Banner Status & Rekomendasi
    status_text = f"**Status Lalu Lintas:** {analysis['status']} — {analysis['recommendation']}"
    if analysis["status_color"] == "green":
        st.success(status_text)
    elif analysis["status_color"] == "orange":
        st.warning(status_text)
    else:
        st.error(status_text)

    st.markdown("---")

    # 8. Grafik Distribusi & Tabel Detail Objek
    st.subheader("3. Analisis Komposisi & Rincian Objek")
    col_chart, col_table = st.columns([1, 1.3])

    with col_chart:
        if analysis["total_vehicles"] > 0:
            chart_data = {
                "Jenis Kendaraan": ["Car", "Van", "Bus"],
                "Jumlah": [
                    analysis["counts"]["car"],
                    analysis["counts"]["van"],
                    analysis["counts"]["bus"]
                ]
            }
            fig = px.bar(
                chart_data,
                x="Jenis Kendaraan",
                y="Jumlah",
                color="Jenis Kendaraan",
                text="Jumlah",
                title="Distribusi Jumlah Kendaraan Terdeteksi",
                color_discrete_map={"Car": "#3498db", "Van": "#2ecc71", "Bus": "#e74c3c"}
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(showlegend=False, height=380)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Belum ada grafik karena tidak ada kendaraan yang terdeteksi pada threshold saat ini.")

    with col_table:
        if not analysis["df_details"].empty:
            st.dataframe(analysis["df_details"], use_container_width=True, height=320)
            
            # Tombol Download CSV
            csv_data = analysis["df_details"].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Laporan Deteksi (CSV)",
                data=csv_data,
                file_name="laporan_deteksi_kendaraan.csv",
                mime="text/csv"
            )
        else:
            st.info("Tidak ada data rincian objek untuk ditampilkan.")
else:
    st.info("👈 Silakan pilih gambar sampel atau upload gambar jalan raya melalui panel di sebelah kiri.")