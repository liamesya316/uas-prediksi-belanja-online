from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / "model.pkl")
    with open(BASE_DIR / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta

model, meta = load_artifacts()
threshold = meta["threshold"]
cats = meta["categories"]

st.title("🛒 Prediksi Niat Pembelian Pengunjung Toko Online")
st.caption(f"Model: **{meta['model_name']}** | Threshold keputusan: **{threshold:.2f}** | Dataset: UCI Online Shoppers Purchasing Intention")

tab1, tab2 = st.tabs(["🔮 Prediksi", "📊 Performa Model"])

with tab1:
    st.subheader("Masukkan data sesi pengunjung")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Aktivitas halaman**")
        administrative = st.number_input("Administrative (jumlah halaman)", 0, 50, 0)
        administrative_duration = st.number_input("Administrative Duration (detik)", 0.0, 5000.0, 0.0)
        informational = st.number_input("Informational (jumlah halaman)", 0, 30, 0)
        informational_duration = st.number_input("Informational Duration (detik)", 0.0, 5000.0, 0.0)
        product_related = st.number_input("ProductRelated (jumlah halaman)", 0, 800, 10)
        product_related_duration = st.number_input("ProductRelated Duration (detik)", 0.0, 70000.0, 300.0)

    with c2:
        st.markdown("**Metrik perilaku**")
        bounce_rates = st.number_input("Bounce Rates", 0.0, 0.2, 0.02, step=0.005, format="%.4f")
        exit_rates = st.number_input("Exit Rates", 0.0, 0.2, 0.04, step=0.005, format="%.4f")
        page_values = st.number_input("Page Values", 0.0, 400.0, 0.0, step=1.0)
        special_day = st.selectbox("Special Day", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        weekend = st.checkbox("Kunjungan di akhir pekan")

    with c3:
        st.markdown("**Info pengunjung & perangkat**")
        month = st.selectbox("Bulan", cats["Month"])
        visitor_type = st.selectbox("Tipe pengunjung", cats["VisitorType"])
        os_ = st.selectbox("Operating Systems", cats["OperatingSystems"])
        browser = st.selectbox("Browser", cats["Browser"])
        region = st.selectbox("Region", cats["Region"])
        traffic = st.selectbox("Traffic Type", cats["TrafficType"])

    if st.button("Prediksi", type="primary", use_container_width=True):
        row = {
            "Administrative": administrative,
            "Administrative_Duration": administrative_duration,
            "Informational": informational,
            "Informational_Duration": informational_duration,
            "ProductRelated": product_related,
            "ProductRelated_Duration": product_related_duration,
            "BounceRates": bounce_rates,
            "ExitRates": exit_rates,
            "PageValues": page_values,
            "SpecialDay": special_day,
            "Month": str(month),
            "OperatingSystems": str(os_),
            "Browser": str(browser),
            "Region": str(region),
            "TrafficType": str(traffic),
            "VisitorType": str(visitor_type),
            "Weekend": int(weekend),
        }
        X_new = pd.DataFrame([row])[meta["feature_order"]]
        proba = float(model.predict_proba(X_new)[0, 1])

        st.divider()
        m1, m2 = st.columns(2)
        m1.metric("Probabilitas membeli", f"{proba*100:.1f}%")
        m2.metric("Threshold", f"{threshold*100:.1f}%")
        st.progress(min(max(proba, 0.0), 1.0))

        if proba >= threshold:
            st.success("✅ Pengunjung diprediksi AKAN MEMBELI. Pertimbangkan penawaran / live chat untuk menutup transaksi.")
        else:
            st.warning("⚠️ Pengunjung diprediksi TIDAK membeli. Pertimbangkan retargeting atau kupon agar tertarik.")

with tab2:
    st.subheader("Hasil evaluasi pada data test (kelas 'Beli')")
    st.dataframe(pd.DataFrame([meta["metrics"]]).T.rename(columns={0: "Nilai"}), use_container_width=True)
    st.info(
        "Dataset tidak seimbang (±15% pembeli), sehingga model dinilai dengan Precision, Recall, dan F1, "
        "bukan hanya accuracy. Threshold keputusan ditentukan dari F1 optimal pada data training."
    )
