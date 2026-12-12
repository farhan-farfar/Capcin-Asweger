import pandas as pd

WAJIB = {'tanggal', 'total_gelas', 'omzet', 'musim', 'status_kuliah'}
HARI = ['Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu']
KOLOM = ['tanggal', 'hari', 'akhir_pekan', 'musim', 'status_kuliah',
         'total_gelas', 'omzet', 'pengeluaran', 'laba_bersih']

def validasi_dan_gabung(lama: pd.DataFrame, baru: pd.DataFrame):
    """Return (data_gabungan, pesan). Jika gagal, data_gabungan = None."""
    kurang = WAJIB - set(baru.columns)
    if kurang:
        return None, f"Kolom wajib belum ada: {sorted(kurang)}"
    baru = baru.copy()
    baru['tanggal'] = pd.to_datetime(baru['tanggal'], errors='coerce')
    baru = baru.dropna(subset=['tanggal', 'total_gelas'])
    if baru.empty:
        return None, "Tidak ada baris valid (cek format tanggal dan total_gelas)."
    if not baru['musim'].isin(['Hujan', 'Kemarau']).all():
        return None, "Kolom musim hanya boleh berisi 'Hujan' atau 'Kemarau'."
    if not baru['status_kuliah'].isin(['Kuliah', 'Libur']).all():
        return None, "Kolom status_kuliah hanya boleh berisi 'Kuliah' atau 'Libur'."
    if (baru['total_gelas'] < 0).any():
        return None, "total_gelas tidak boleh negatif."
    baru['hari'] = baru['tanggal'].dt.dayofweek.map(dict(enumerate(HARI)))
    baru['akhir_pekan'] = baru['tanggal'].dt.dayofweek.ge(5).map({True: 'Ya', False: 'Tidak'})
    for k in KOLOM:
        if k not in baru.columns:
            baru[k] = pd.NA
    lama = lama.copy(); lama['tanggal'] = pd.to_datetime(lama['tanggal'])
    gab = (pd.concat([lama[KOLOM], baru[KOLOM]]).drop_duplicates('tanggal', keep='last')
             .sort_values('tanggal').reset_index(drop=True))
    tambah = len(gab) - len(lama)
    return gab, f"{len(baru)} baris diproses: {tambah} tanggal baru, {len(baru) - tambah} tanggal diperbarui."
