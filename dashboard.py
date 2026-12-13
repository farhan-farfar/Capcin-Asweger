import pandas as pd, plotly.express as px, streamlit as st, joblib
from fitur import ramal
from data_utils import validasi_dan_gabung

st.set_page_config(page_title="Capcin Asweger", layout="wide")
st.title("Dasbor Penjualan & Prediksi Stok - Capcin Asweger")

@st.cache_data
def muat():
    h = pd.read_csv("data/harian_dengan_sintetis.csv", parse_dates=["tanggal"])
    d = pd.read_csv("data/detail_dengan_sintetis.csv", parse_dates=["tanggal"])
    return h, d

@st.cache_resource
def muat_model():
    return joblib.load("model/model_final.joblib")

h, d = muat()
tab1, tab2, tab3 = st.tabs(["Ringkasan", "Prediksi Stok", "Perbarui Data"])

# ---------- TAB 1: indikator + filter ----------
with tab1:
    musim_all, kuliah_all, menu_all = sorted(h.musim.unique()), sorted(h.status_kuliah.unique()), sorted(d.menu.unique())
    c = st.columns(3)
    musim = c[0].multiselect("Musim", musim_all, default=musim_all)
    kuliah = c[1].multiselect("Status kuliah", kuliah_all, default=kuliah_all)
    menu = c[2].multiselect("Menu", menu_all, default=menu_all)

    hf = h[h.musim.isin(musim) & h.status_kuliah.isin(kuliah)]
    df_ = d[d.musim.isin(musim) & d.status_kuliah.isin(kuliah) & d.menu.isin(menu)]
    if hf.empty:
        st.warning("Tidak ada data untuk kombinasi filter ini."); st.stop()

    k = st.columns(4)
    k[0].metric("Total gelas terjual", f"{df_.jumlah_terjual.sum():,.0f}")
    k[1].metric("Total omzet", f"Rp{df_.omzet.sum():,.0f}")
    k[2].metric("Rata-rata gelas/hari", f"{hf.total_gelas.mean():.1f}")
    k[3].metric("Rata-rata laba/hari", f"Rp{hf.laba_bersih.mean():,.0f}" if hf.laba_bersih.notna().any() else "-")

        # isi tanggal yang tidak ada catatan dengan kosong (NaN) supaya garis TERPUTUS, bukan menyambung
    tren = hf.set_index("tanggal")["total_gelas"].resample("D").mean().reset_index()
    fig = px.line(tren, x="tanggal", y="total_gelas", markers=True,
                  title="Tren gelas terjual per hari (garis putus = tidak ada catatan)")
    fig.update_traces(connectgaps=False)
    st.plotly_chart(fig, use_container_width=True)
    
    a, b = st.columns(2)
    per_kond = hf.assign(kondisi=hf.musim + " - " + hf.status_kuliah).groupby("kondisi", as_index=False).total_gelas.mean()
    a.plotly_chart(px.bar(per_kond, x="kondisi", y="total_gelas", title="Rata-rata gelas/hari per kondisi"), use_container_width=True)
    top = df_.groupby("menu", as_index=False).jumlah_terjual.sum().sort_values("jumlah_terjual")
    b.plotly_chart(px.bar(top, x="jumlah_terjual", y="menu", orientation="h", title="Menu terlaris"), use_container_width=True)

# ---------- TAB 2: prediksi ----------
with tab2:
    st.subheader("Prediksi kebutuhan stok")
    riwayat = h.set_index("tanggal")["total_gelas"].dropna()
    awal = riwayat.index.max() + pd.Timedelta(days=1)
    c = st.columns(4)
    mulai = c[0].date_input("Mulai tanggal", awal)
    hari = c[1].slider("Berapa hari", 1, 7, 3)
    sk = c[2].selectbox("Status kuliah", ["Kuliah", "Libur"])
    ms = c[3].selectbox("Musim", ["Hujan", "Kemarau"])
    buf = st.slider("Cadangan stok (%)", 0, 30, 10) / 100
    hasil = pd.DataFrame(ramal(muat_model(), riwayat, mulai, hari, sk, ms, buf))
    st.dataframe(hasil, use_container_width=True, hide_index=True)
    st.caption(f"Berdasarkan data penjualan terakhir: {riwayat.index.max():%d %b %Y}. "
               "Semakin jauh dari data terakhir, semakin kurang akurat.")

# ---------- TAB 3: unggah ----------
with tab3:
    st.subheader("Perbarui data lewat unggah file")
    st.write("Kolom wajib: `tanggal`, `total_gelas`, `omzet`, `musim` (Hujan/Kemarau), `status_kuliah` (Kuliah/Libur).")
    up = st.file_uploader("Unggah CSV atau XLSX", type=["csv", "xlsx"])
    if up is not None:
        baru = pd.read_csv(up) if up.name.endswith(".csv") else pd.read_excel(up)
        st.dataframe(baru.head(), use_container_width=True)
        if st.button("Simpan ke data"):
            gab, pesan = validasi_dan_gabung(h, baru)
            if gab is None:
                st.error(pesan)
            else:
                gab.to_csv("data/harian_dengan_sintetis.csv", index=False)
                st.cache_data.clear()
                st.success(pesan)
