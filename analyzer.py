import pandas as pd

# Bobot Satuan Mobil Penumpang (SMP / Passenger Car Equivalent)
PCE_WEIGHTS = {
    "car": 1.0,
    "van": 1.2,
    "bus": 2.5
}

def analyze_traffic(detections, image_width, image_height):
    """
    Menganalisis hasil deteksi YOLO menjadi metrik lalu lintas yang actionable.
    
    Parameters:
    - detections: list of dict berisi {'class_name', 'confidence', 'bbox': (x1, y1, x2, y2)}
    - image_width, image_height: dimensi gambar input dalam piksel
    """
    counts = {"car": 0, "van": 0, "bus": 0}
    confidences = {"car": [], "van": [], "bus": []}
    total_bbox_area = 0.0
    total_image_area = float(image_width * image_height)
    
    detail_rows = []

    for idx, det in enumerate(detections, start=1):
        cls_name = det["class_name"].lower()
        conf = det["confidence"]
        x1, y1, x2, y2 = det["bbox"]
        
        # Hitung luas bounding box kendaraan ini
        box_w = max(0.0, x2 - x1)
        box_h = max(0.0, y2 - y1)
        box_area = box_w * box_h
        total_bbox_area += box_area
        
        if cls_name in counts:
            counts[cls_name] += 1
            confidences[cls_name].append(conf)
            
        detail_rows.append({
            "No": idx,
            "Jenis Kendaraan": cls_name.upper(),
            "Confidence (%)": round(conf * 100, 1),
            "Bobot SMP": PCE_WEIGHTS.get(cls_name, 1.0),
            "Luas Area (px²)": int(box_area)
        })

    # 1. Hitung Total Kendaraan & Total Skor SMP (Beban Jalan)
    total_vehicles = sum(counts.values())
    total_smp = sum(counts[k] * PCE_WEIGHTS[k] for k in counts)

    # 2. Hitung Persentase Okupansi Ruang Gambar oleh Kendaraan
    occupancy_pct = min(100.0, round((total_bbox_area / total_image_area) * 100, 2)) if total_image_area > 0 else 0.0

    # 3. Rata-rata Confidence per Kelas
    avg_conf = {
        k: round((sum(v) / len(v)) * 100, 1) if len(v) > 0 else 0.0
        for k, v in confidences.items()
    }

    # 4. Klasifikasi Status Kepadatan & Rekomendasi Tindakan
    if total_vehicles <= 2 and total_smp <= 3.0:
        status = "Lancar"
        status_color = "green"
        recommendation = "Volume kendaraan rendah, arus lalu lintas bergerak bebas tanpa hambatan."
    elif total_smp <= 8.0 and occupancy_pct < 45.0:
        status = "Ramai Lancar"
        status_color = "orange"
        recommendation = "Volume kendaraan mulai meningkat namun ruang jalan masih memadai."
    else:
        status = "Macet / Kepadatan Tinggi"
        status_color = "red"
        recommendation = "Beban SMP atau okupansi ruang jalan tinggi (dominasi kendaraan besar/antrean rapat). Disarankan rekayasa pengalihan arus atau prioritas lajur."

    # Susun DataFrame detail untuk ditampilkan & di-export CSV
    df_details = pd.DataFrame(detail_rows)

    return {
        "counts": counts,
        "total_vehicles": total_vehicles,
        "total_smp": round(total_smp, 2),
        "occupancy_pct": occupancy_pct,
        "avg_conf": avg_conf,
        "status": status,
        "status_color": status_color,
        "recommendation": recommendation,
        "df_details": df_details
    }