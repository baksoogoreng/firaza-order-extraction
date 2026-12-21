"""
streamlit_app/app.py
Demo toko Firaza dengan dua peran yang bisa diganti lewat tombol di kanan atas:
- Customer: lihat katalog, pesan dengan chat bebas, pantau status dan balas admin.
- Admin   : kotak masuk, hasil ekstraksi AI (BiLSTM-CRF NumPy), koreksi form,
            minta klarifikasi, konfirmasi, dan update status produksi.
Jalankan lokal (dari root repo):  streamlit run streamlit_app/app.py
"""
import os
import sys
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Firaza · Hampers & Personalized Gifts", page_icon="🎁",
                   layout="wide", initial_sidebar_state="collapsed")

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parent), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import fz_store as store  # noqa: E402
import fz_ui as ui  # noqa: E402
import view_admin  # noqa: E402
import view_customer  # noqa: E402

# kunci Gemini dari Secrets (jika ada); tanpa kunci, ringkasan memakai template
try:
    if "GEMINI_API_KEY" in st.secrets:
        os.environ["GEMINI_API_KEY"] = str(st.secrets["GEMINI_API_KEY"])
except Exception:
    pass

ROLES = {"customer": ":material/storefront: Customer",
         "admin": ":material/admin_panel_settings: Admin"}

ss = st.session_state
ui.inject_css()
store.ensure_seed()

# Streamlit menghapus state widget yang tidak tampil (mis. menu customer saat di mode admin).
# Menulis ulang nilainya menjaga posisi menu tetap sama ketika peran diganti bolak-balik.
for _k in ("cust_page", "adm_page", "adm_filter", "cat_filter", "cat_q"):
    if _k in ss:
        ss[_k] = ss[_k]

# navigasi tertunda (diset dari dialog/tombol sebelum widget dibuat ulang)
if (page := ss.pop("_goto_cust", None)):
    ss["cust_page"] = page
if (page := ss.pop("_goto_adm", None)):
    ss["adm_page"] = page
    ss["adm_filter"] = "semua"
ss.setdefault("role", "customer")

with st.container(key="topbar"):
    left, right = st.columns([3, 2], vertical_alignment="center")
    left.html(ui.brand())
    with right:
        st.html('<div class="fz-role-hint">Mode demo · ganti peran</div>')
        n_new = store.count("baru")
        role = st.segmented_control(
            "Peran", list(ROLES), key="role", required=True, label_visibility="collapsed",
            width="stretch",
            format_func=lambda r: ROLES[r] + (f" · {n_new} baru" if r == "admin" and n_new else ""))

if (flash := ss.pop("flash", None)):
    st.toast(flash[1], icon=flash[0])

if role == "admin":
    view_admin.render()
else:
    view_customer.render()

ui.footer()
