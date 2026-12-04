import os
import joblib

try:
    from app.ml.src.preprocess import build_input
except ImportError:
    from src.preprocess import build_input

_DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "..", "models", "nbq_tfidf_lr.joblib"
)
_model = None
_loaded_model_path = None


def load_nbq_model(model_path=None):
    """Memuat model NBQ pre-trained sekali ke memori dan mengembalikannya."""
    global _model, _loaded_model_path
    resolved = str(
        model_path or os.environ.get("NBQ_MODEL_PATH") or _DEFAULT_MODEL_PATH
    )
    if _model is None or _loaded_model_path != resolved:
        _model = joblib.load(resolved)
        _loaded_model_path = resolved
    return _model


def prediksi_nbq(teks, acara_terisi, anggaran_terisi, warna_terisi, model=None):
    """Mengembalikan langkah berikutnya chatbot dan tingkat keyakinan model."""
    aktif = model if model is not None else load_nbq_model()
    x = build_input(teks, acara_terisi, anggaran_terisi, warna_terisi)
    label = aktif.predict([x])[0]
    keyakinan = aktif.predict_proba([x])[0].max()
    return {"next_action": str(label), "confidence": round(float(keyakinan), 3)}
