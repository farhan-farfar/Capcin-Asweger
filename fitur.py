import numpy as np, pandas as pd

FITUR = ['dow', 'weekend', 'hujan', 'libur', 'rata2_7hari']

def rata2_7hari(riwayat: pd.Series, tanggal) -> float:
    """Rata-rata gelas 7 hari kalender sebelum `tanggal` (minimal 3 data)."""
    tanggal = pd.Timestamp(tanggal)
    jendela = riwayat[(riwayat.index >= tanggal - pd.Timedelta(days=7)) & (riwayat.index < tanggal)]
    if len(jendela) >= 3:
        return float(jendela.mean())
    return float(riwayat[riwayat.index < tanggal].tail(7).mean())   # cadangan: 7 data terakhir

def buat_fitur(tanggal, status_kuliah, musim, rata2):
    tanggal = pd.Timestamp(tanggal)
    return pd.DataFrame([{
        'dow': tanggal.dayofweek,
        'weekend': int(tanggal.dayofweek >= 5),
        'hujan': int(musim == 'Hujan'),
        'libur': int(status_kuliah == 'Libur'),
        'rata2_7hari': rata2,
    }])[FITUR]

def ramal(model, riwayat: pd.Series, mulai, hari=3, status_kuliah='Kuliah', musim='Hujan', buffer=0.10):
    """Ramalan rekursif: hasil hari ke-1 dipakai sebagai riwayat untuk hari ke-2, dst."""
    riwayat = riwayat.sort_index().copy()
    hasil = []
    for t in pd.date_range(pd.Timestamp(mulai), periods=hari):
        x = buat_fitur(t, status_kuliah, musim, rata2_7hari(riwayat, t))
        y = max(float(model.predict(x)[0]), 0)
        riwayat.loc[t] = y
        hasil.append({'tanggal': t.strftime('%Y-%m-%d'), 'prediksi_gelas': round(y),
                      'rekomendasi_stok': int(np.ceil(y * (1 + buffer)))})
    return hasil
