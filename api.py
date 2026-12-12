from fastapi import FastAPI, HTTPException, Query
import joblib, pandas as pd
from fitur import ramal

app = FastAPI(title="API Prediksi Stok Capcin Asweger")
model = joblib.load("model/model_final.joblib")

def muat_riwayat():
    h = pd.read_csv("data/harian_clean.csv", parse_dates=["tanggal"])
    return h.set_index("tanggal")["total_gelas"].dropna()

@app.get("/forecast")
def forecast(mulai: str, hari: int = Query(3, ge=1, le=7),
             status_kuliah: str = "Kuliah", musim: str = "Hujan", buffer: float = 0.10):
    if status_kuliah not in ("Kuliah", "Libur") or musim not in ("Hujan", "Kemarau"):
        raise HTTPException(422, "status_kuliah: Kuliah/Libur; musim: Hujan/Kemarau")
    riwayat = muat_riwayat()
    return {"data_terakhir": riwayat.index.max().strftime("%Y-%m-%d"),
            "hasil": ramal(model, riwayat, mulai, hari, status_kuliah, musim, buffer)}
