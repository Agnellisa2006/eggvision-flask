from flask import Flask, request, jsonify
from flask_cors import CORS
import onnxruntime as ort
import cv2
import numpy as np
import os
from PIL import Image
import io
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops

app = Flask(__name__)
CORS(app)  # ✅ Izinkan request dari domain lain (Laravel Hostinger)

# ===== LOAD MODEL ONNX (Pipeline utuh: Scaler + KNN sudah di dalam) =====
CANDIDATE_MODELS = ['eggvision_model_v2.onnx', 'eggvision_model.onnx']
MODEL_PATH = None
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

for m in CANDIDATE_MODELS:
    p = os.path.join(BASE_DIR, m)
    if os.path.exists(p):
        MODEL_PATH = p
        break

# ✅ FALLBACK: Kalau model tidak ditemukan, server tetap jalan (Render tidak crash)
session = None
input_name = None
output_names = None

if MODEL_PATH is None:
    print("⚠️  WARNING: Model ONNX tidak ditemukan!")
    print(f"    Cari di: {BASE_DIR}")
    print(f"    File yang dicari: {CANDIDATE_MODELS}")
    print("    Daftar file di folder:")
    for f in os.listdir(BASE_DIR):
        print(f"      - {f}")
else:
    try:
        session = ort.InferenceSession(MODEL_PATH)
        input_name = session.get_inputs()[0].name
        output_names = [o.name for o in session.get_outputs()]
        print(f"📦 Model loaded: {os.path.basename(MODEL_PATH)}")
        print(f"📤 Output: {output_names}")
    except Exception as e:
        print(f"❌ GAGAL LOAD MODEL: {e}")
        print(f"    Path: {MODEL_PATH}")
        print(f"    Ukuran file: {os.path.getsize(MODEL_PATH)} bytes")
        session = None

# Urutan kelas = sama dengan model.classes_ di Colab (alphabetis)
CLASSES = ['BERKEMBANG', 'TIDAK BERKEMBANG']

# ===== PREPROCESSING (100% identik dengan Colab) =====
IMG_SIZE = (128, 128)

def preprocessing_citra(img):
    img_r = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
    hsv   = cv2.cvtColor(img_r, cv2.COLOR_BGR2HSV)
    gray  = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return img_r, hsv, clahe.apply(gray)

def ekstraksi_fitur(img):
    """Ekstrak 74 fitur MENTAH. Scaling akan dilakukan otomatis oleh ONNX."""
    _, hsv, gray = preprocessing_citra(img)
    fitur = []
    
    # 1. HSV Histogram (48)
    for ch, rng in [(0, [0, 180]), (1, [0, 256]), (2, [0, 256])]:
        hist = cv2.calcHist([hsv], [ch], None, [16], rng)
        hist = cv2.normalize(hist, None, norm_type=cv2.NORM_L1)
        fitur.extend(hist.flatten())
        
    # 2. GLCM (10)
    gq = (gray // 32).astype(np.uint8)
    glcm = graycomatrix(gq, [1, 2], [0, np.pi/4, np.pi/2, 3*np.pi/4], levels=8, symmetric=True, normed=True)
    for p in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]:
        v = graycoprops(glcm, p)
        fitur.append(np.mean(v))
        fitur.append(np.std(v))
        
    # 3. LBP (11)
    lbp = local_binary_pattern(gray, 8, 1, method="uniform")
    hl, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 12), range=(0, 10), density=True)
    fitur.extend(hl)
    
    # 4. Statistik Grayscale (5)
    fitur.extend([np.mean(gray), np.std(gray), np.median(gray),
                  np.percentile(gray, 25), np.percentile(gray, 75)])
                  
    return np.array(fitur, dtype=np.float32)

def read_image_from_bytes(b):
    img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    if img is not None: 
        return img
    try:
        return cv2.cvtColor(np.array(Image.open(io.BytesIO(b)).convert('RGB')), cv2.COLOR_RGB2BGR)
    except Exception: 
        return None

def normalize_status(lbl):
    s = str(lbl).strip().upper()
    if 'TIDAK' in s or 'INFERTILE' in s or s == '0': 
        return 'Tidak Berkembang'
    if 'BERKEMBANG' in s or 'FERTILE' in s or s == '1': 
        return 'Berkembang'
    return str(lbl)

def get_probs(result):
    """Ekstrak vektor probabilitas dari output ONNX."""
    out = result[1]
    if isinstance(out, list) and out and isinstance(out[0], dict):
        # Fallback jika zipmap=True (model lama)
        return np.array([out[0].get(c, 0.0) for c in CLASSES], dtype=np.float64)
    a = np.array(out, dtype=np.float64)
    return a[0] if a.ndim > 1 else a

# ===== ✅ ROUTE HEALTH CHECK (untuk Render) =====
@app.route('/')
def health():
    return {
        'status': 'ok',
        'service': 'EggVision AI',
        'model_loaded': session is not None,
        'model_file': os.path.basename(MODEL_PATH) if MODEL_PATH else None,
        'classes': CLASSES,
        'endpoints': ['/', '/predict', '/health']
    }, 200

# ===== ✅ ROUTE /health (alias untuk Render health check) =====
@app.route('/health')
def health_check():
    if session is None:
        return {'status': 'error', 'message': 'Model not loaded'}, 500
    return {'status': 'ok'}, 200

# ===== ENDPOINT PREDIKSI =====
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # ✅ Cek session dulu
        if session is None:
            return jsonify({
                'success': False, 
                'error': 'Model ONNX tidak terload di server'
            }), 503
            
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'Tidak ada gambar'}), 400
            
        img = read_image_from_bytes(request.files['image'].read())
        if img is None:
            return jsonify({'success': False, 'error': 'Gagal baca gambar'}), 400

        # Kirim fitur MENTAH. ONNX (Pipeline) akan melakukan scaling otomatis.
        feats = ekstraksi_fitur(img).reshape(1, -1).astype(np.float32)

        result = session.run(output_names, {input_name: feats})
        probs = get_probs(result)

        # Tentukan kelas berdasarkan probabilitas tertinggi
        idx = int(np.argmax(probs))
        status = normalize_status(CLASSES[idx])
        
        # Hitung confidence dan margin
        sp = np.sort(probs)[::-1]
        confidence = round(float(sp[0]) * 100, 2)
        margin = round(float(sp[0] - sp[1]) * 100, 2) if len(sp) > 1 else 100.0
        
        # Tentukan level keyakinan
        level = 'TINGGI' if confidence >= 85 else ('SEDANG' if confidence >= 65 else 'RENDAH')

        print(f"🎯 {status} | conf={confidence}% | margin={margin}% | level={level}")
        
        return jsonify({
            'success': True,
            'status': status,
            'confidence': confidence,
            'level': level,
            'margin': margin
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500

# ===== ✅ ENTRY POINT (untuk local testing) =====
if __name__ == '__main__':
    # Render kasih port via environment variable PORT
    port = int(os.environ.get('PORT', 5000))
    print("=" * 60)
    print(f"🚀 Flask AI Server running on http://0.0.0.0:{port}")
    print("🔬 Confidence: probabilitas asli KNN (Scaling ditangani ONNX)")
    print("=" * 60)
    app.run(host='0.0.0.0', port=port, debug=False)