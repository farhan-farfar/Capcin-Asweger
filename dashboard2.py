import math
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_utils import validasi_dan_gabung
from fitur import ramal

st.set_page_config(page_title="Capcin Asweger", layout="wide")

HIJAU = "#2FA36B"
WARNA_MUSIM = {"Hujan": "#3B82F6", "Kemarau": "#F59E0B"}
URUT_HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
BLN = ["", "Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
RENTANG = {"1B": 30, "3B": 90, "6B": 180, "1Th": 365, "Semua": None}


@st.cache_data
def muat():
    h = pd.read_csv("data/harian_lengkap_sintetis.csv", parse_dates=["tanggal"])
    d = pd.read_csv("data/detail_lengkap_sintetis.csv", parse_dates=["tanggal"])
    return h, d


@st.cache_resource
def muat_model():
    return joblib.load("model/model_final.joblib")


def tgl(t):
    return f"{t.day} {BLN[t.month]} {t.year}"


def rapikan(fig, tinggi=380):
    """Tampilan bersih: tanpa judul sumbu, latar transparan, grid tipis."""
    fig.update_layout(height=tinggi, margin=dict(l=10, r=10, t=10, b=10),
                      legend_title_text="", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", hoverlabel=dict(font_size=13))
    fig.update_xaxes(title_text="", showgrid=False)
    fig.update_yaxes(title_text="", gridcolor="rgba(128,128,128,0.25)", zeroline=False)
    return fig


def sumbu_bulan(fig, awal, akhir):
    """Label sumbu X berbahasa Indonesia (Mei, Agu, Okt, Des)."""
    bulan = pd.date_range(awal.to_period("M").to_timestamp(), akhir, freq="MS")
    if len(bulan) == 0:
        return fig
    bulan = bulan[::math.ceil(len(bulan) / 10)]
    fig.update_xaxes(tickmode="array", tickvals=bulan,
                     ticktext=[f"{BLN[b.month]} {str(b.year)[2:]}" for b in bulan])
    return fig


st.title("Dasbor Penjualan & Prediksi Stok - Capcin Asweger")
h, d = muat()
# False = data sintetis diperlakukan sama seperti data lain (tanpa pilihan "Sumber data" dan tanpa blok abu-abu).
# Ubah ke True kalau suatu saat ingin membedakan data asli dan sintetis di tampilan.
TAMPILKAN_SUMBER = False
ADA_SUMBER = TAMPILKAN_SUMBER and "sumber" in h.columns
tab1, tab2, tab3 = st.tabs(["Ringkasan", "Prediksi Stok", "Perbarui Data"])

# ======================= TAB 1: RINGKASAN =======================
with tab1:
    musim_all = sorted(h.musim.unique())
    kuliah_all = sorted(h.status_kuliah.unique())
    menu_all = sorted(d.menu.unique())

    c = st.columns(4 if ADA_SUMBER else 3)
    musim = c[0].multiselect("Musim", musim_all, default=musim_all)
    kuliah = c[1].multiselect("Status kuliah (Libur = Sabtu-Minggu)", kuliah_all, default=kuliah_all)
    menu = c[2].multiselect("Menu", menu_all, default=menu_all)
    sumber = c[3].radio("Sumber data", ["Semua", "Asli saja"], horizontal=True) if ADA_SUMBER else "Semua"

    hf = h[h.musim.isin(musim) & h.status_kuliah.isin(kuliah)]
    df_ = d[d.musim.isin(musim) & d.status_kuliah.isin(kuliah) & d.menu.isin(menu)]
    if sumber == "Asli saja":
        hf = hf[hf.sumber == "asli"]
        if "sumber" in df_.columns:
            df_ = df_[df_.sumber == "asli"]
    if hf.empty:
        st.warning("Tidak ada data untuk kombinasi filter ini.")
        st.stop()

    # ---------- Angka utama + lencana naik/turun ----------
    akhir = hf.tanggal.max()
    kini = hf[hf.tanggal > akhir - pd.Timedelta(days=30)].total_gelas
    lalu = hf[(hf.tanggal <= akhir - pd.Timedelta(days=30)) &
              (hf.tanggal > akhir - pd.Timedelta(days=60))].total_gelas
    badge = ""
    if len(kini) >= 5 and len(lalu) >= 5:
        sel = (kini.mean() / lalu.mean() - 1) * 100
        if abs(sel) < 1:
            bg, fg, teks = "#E5E7EB", "#374151", "Stabil"
        elif sel > 0:
            bg, fg, teks = "#BBF7D0", "#14532D", f"▲ Naik {sel:.1f}%"
        else:
            bg, fg, teks = "#FECACA", "#7F1D1D", f"▼ Turun {abs(sel):.1f}%"
        badge = (f'<span style="background:{bg};color:{fg};padding:.3rem .8rem;border-radius:999px;'
                 f'font-weight:600;font-size:1rem;margin-left:.8rem;vertical-align:middle">{teks}</span>')

    k = st.columns([2.2, 1, 1, 1])
    k[0].markdown(
        f'<div style="opacity:.75">Rata-rata gelas per hari: 30 hari terakhir (s.d. {tgl(akhir)})</div>'
        f'<div style="font-size:4.2rem;font-weight:800;line-height:1.1">{kini.mean():.1f}{badge}</div>'
        f'<div style="opacity:.6;font-size:.85rem">dibanding 30 hari sebelumnya</div>',
        unsafe_allow_html=True)
    k[1].metric("Total gelas", f"{df_.jumlah_terjual.sum():,.0f}")
    k[2].metric("Total omzet", f"Rp{df_.omzet.sum():,.0f}")
    k[3].metric("Rata-rata laba/hari",
                f"Rp{hf.laba_bersih.mean():,.0f}" if hf.laba_bersih.notna().any() else "-")

    # ---------- Grafik 1: tren (rata-rata bergerak 7 hari) ----------
    st.subheader("Tren penjualan")
    pilih = st.radio("Rentang waktu", list(RENTANG), index=2, horizontal=True, label_visibility="collapsed")
    harian = hf.set_index("tanggal")["total_gelas"].resample("D").mean()
    halus = harian.rolling(7, min_periods=3).mean()
    if RENTANG[pilih]:
        mulai = akhir - pd.Timedelta(days=RENTANG[pilih])
        halus = halus[halus.index > mulai]
    halus_ok = halus.dropna()
    if halus_ok.empty:
        st.info("Belum cukup data pada rentang ini.")
    else:
        fig = go.Figure()
        if ADA_SUMBER:   # blok abu-abu untuk periode data sintetis
            sint = hf[hf.sumber != "asli"].tanggal.sort_values()
            sint = sint[(sint >= halus.index.min()) & (sint <= halus.index.max())]
            if not sint.empty:
                grup = (sint.diff().dt.days != 1).cumsum()
                for _, g in sint.groupby(grup):
                    fig.add_vrect(x0=g.min() - pd.Timedelta(hours=12), x1=g.max() + pd.Timedelta(hours=12),
                                  fillcolor="gray", opacity=0.15, line_width=0, layer="below")
        fig.add_trace(go.Scatter(x=halus.index, y=halus.values, mode="lines",
                                 line=dict(color=HIJAU, width=3), connectgaps=False,
                                 hovertemplate="%{x|%d-%m-%Y}<br><b>%{y:.0f}</b> gelas/hari<extra></extra>"))
        fig.add_trace(go.Scatter(x=[halus_ok.index[-1]], y=[halus_ok.iloc[-1]], mode="markers+text",
                                 marker=dict(color=HIJAU, size=14), text=[f"{halus_ok.iloc[-1]:.0f}"],
                                 textposition="top center", hoverinfo="skip"))
        fig.update_layout(showlegend=False)
        fig.update_yaxes(side="right", rangemode="tozero")
        sumbu_bulan(rapikan(fig, 360), halus.index.min(), halus.index.max())
        st.plotly_chart(fig)
        cap = "Garis = rata-rata bergerak 7 hari (meredam naik-turun harian)."
        if ADA_SUMBER and (hf.sumber != "asli").any():
            cap += " Area abu-abu = data sintetis, bukan catatan asli."
        st.caption(cap)

    # ---------- Grafik 2 & 3 ----------
    a, b = st.columns(2)
    with a:
        st.subheader("Rata-rata per bulan")
        bln = (hf.assign(bulan=hf.tanggal.dt.to_period("M").dt.to_timestamp())
                 .groupby(["bulan", "musim"], as_index=False)
                 .agg(total_gelas=("total_gelas", "mean"), hari=("total_gelas", "count")))
        sedikit = int((bln.hari < 5).sum())          # bulan dengan < 5 hari tercatat kurang representatif
        bln = bln[bln.hari >= 5]
        if bln.empty:
            st.info("Belum cukup data per bulan.")
        else:
            fb = px.bar(bln, x="bulan", y="total_gelas", color="musim", color_discrete_map=WARNA_MUSIM,
                        text=bln.total_gelas.round(0).astype(int), custom_data=["hari"])
            fb.update_traces(textposition="outside", cliponaxis=False,
                             hovertemplate="%{x|%b %Y}<br><b>%{y:.0f}</b> gelas/hari"
                                           "<br>(%{customdata[0]} hari tercatat)<extra></extra>")
            fb.update_yaxes(range=[0, bln.total_gelas.max() * 1.18])
            sumbu_bulan(rapikan(fb, 340), bln.bulan.min(), bln.bulan.max())
            st.plotly_chart(fb)
            top_b = bln.loc[bln.total_gelas.idxmax()]
            cap = f"Bulan tertinggi: {BLN[top_b.bulan.month]} {top_b.bulan.year} ({top_b.total_gelas:.0f} gelas/hari)."
            if sedikit:
                cap += f" {sedikit} bulan disembunyikan karena kurang dari 5 hari tercatat."
            st.caption(cap)
    with b:
        st.subheader("Pola per hari dalam seminggu")
        hr = hf.groupby(["hari", "musim"], as_index=False).total_gelas.mean()
        fh = px.bar(hr, x="hari", y="total_gelas", color="musim", barmode="group",
                    color_discrete_map=WARNA_MUSIM, category_orders={"hari": URUT_HARI},
                    text=hr.total_gelas.round(0).astype(int))
        fh.update_traces(textposition="outside", cliponaxis=False)
        fh.update_yaxes(range=[0, hr.total_gelas.max() * 1.18])
        st.plotly_chart(rapikan(fh, 340))
        tp = hf.groupby("hari").total_gelas.mean()
        st.caption(f"Hari tersibuk: {tp.idxmax()} ({tp.max():.0f} gelas); tersepi: {tp.idxmin()} ({tp.min():.0f} gelas).")

    # ---------- Grafik 4: menu terlaris ----------
    st.subheader("Menu terlaris")
    top = (df_.groupby("menu", as_index=False).jumlah_terjual.sum()
              .sort_values("jumlah_terjual", ascending=False).head(10).sort_values("jumlah_terjual"))
    fm = px.bar(top, x="jumlah_terjual", y="menu", orientation="h", text="jumlah_terjual",
                color_discrete_sequence=[HIJAU])
    fm.update_traces(textposition="outside", cliponaxis=False)
    fm.update_xaxes(visible=False)
    st.plotly_chart(rapikan(fm, 40 * len(top) + 60))

# ======================= TAB 2: PREDIKSI =======================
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
    st.dataframe(hasil, hide_index=True)
    st.caption(f"Berdasarkan data penjualan terakhir: {tgl(riwayat.index.max())}. "
               "Semakin jauh dari data terakhir, semakin kurang akurat.")

# ======================= TAB 3: UNGGAH =======================
with tab3:
    st.subheader("Perbarui data lewat unggah file")
    st.write("Kolom wajib: `tanggal`, `total_gelas`, `omzet`, `musim` (Hujan/Kemarau), `status_kuliah` (Kuliah/Libur).")
    up = st.file_uploader("Unggah CSV atau XLSX", type=["csv", "xlsx"])
    if up is not None:
        baru = pd.read_csv(up) if up.name.endswith(".csv") else pd.read_excel(up)
        st.dataframe(baru.head())
        if st.button("Simpan ke data"):
            gab, pesan = validasi_dan_gabung(h, baru)
            if gab is None:
                st.error(pesan)
            else:
                gab.to_csv("data/harian_lengkap_sintetis.csv", index=False)
                st.cache_data.clear()
                st.success(pesan)