import os
import joblib
from src.preprocess import build_input

_ALAMAT_MODEL = os.path.join(os.path.dirname(__file__), '..', 'models', 'nbq_tfidf_lr.joblib')
_model = joblib.load(_ALAMAT_MODEL)       # dimuat sekali


def prediksi_nbq(teks, acara_terisi, anggaran_terisi, warna_terisi):
    """Mengembalikan langkah berikutnya chatbot dan tingkat keyakinan model."""
    x = build_input(teks, acara_terisi, anggaran_terisi, warna_terisi)
    label = _model.predict([x])[0]
    keyakinan = _model.predict_proba([x])[0].max()
    return {'next_action': str(label), 'confidence': round(float(keyakinan), 3)}
