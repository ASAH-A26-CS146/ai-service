import re

# Kamus: singkatan atau typo -> bentuk baku
SINGKATAN = {
    'wisda': 'wisuda', 'grad': 'wisuda', 'graduation': 'wisuda',
    'ultah': 'ulang tahun', 'bday': 'ulang tahun', 'birthday': 'ulang tahun',
    'anniv': 'anniversary', 'aniv': 'anniversary',
    'budjet': 'budget', 'valentin': 'valentine',
    'pengen': 'ingin', 'nggak': 'tidak', 'gak': 'tidak', 'ga': 'tidak',
    'kelulusan': 'wisuda', 'lulus': 'wisuda',
}


def preprocess(text):
    """Merapikan satu pesan pelanggan."""
    text = str(text).lower()                                    # 1. huruf kecil
    text = re.sub(r'\brp\s*(?=\d)', '', text)                   # 2. buang 'rp' di depan angka
    text = re.sub(r'(?<=\d)[.,](?=\d{3}\b)', '', text)          # 3. 200.000 -> 200000
    text = re.sub(r'(\d+)\s*(rb|ribu|k)\b', r'\1 ribu', text)   # 4. 200rb / 200k -> 200 ribu
    text = re.sub(r'(\d+)\s*(jt|juta)\b', r'\1 juta', text)     #    1jt -> 1 juta
    text = re.sub(r'[^a-z0-9_\s]', ' ', text)                   # 5. buang tanda baca
    kata = [SINGKATAN.get(k, k) for k in text.split()]          # 6. ganti singkatan / typo
    return ' '.join(kata)


def build_input(text, acara_terisi, anggaran_terisi, warna_terisi):
    """Tempelkan tiga penanda status di depan teks yang sudah dibersihkan."""
    status = ' '.join([
        'acara_ada' if acara_terisi else 'acara_kosong',
        'anggaran_ada' if anggaran_terisi else 'anggaran_kosong',
        'warna_ada' if warna_terisi else 'warna_kosong',
    ])
    return status + ' ' + preprocess(text)
