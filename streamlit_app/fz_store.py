"""
Penyimpanan pesanan untuk demo. Disimpan di st.session_state, jadi setiap pengunjung
punya toko sendiri dan pesanan bisa dilihat dari dua sisi dengan tombol ganti peran.
"""
from datetime import datetime, timedelta

import streamlit as st

import fz_pipeline as P

try:
    from zoneinfo import ZoneInfo
    TZ = ZoneInfo("Asia/Jakarta")
except Exception:  # zona waktu tidak tersedia: pakai waktu lokal server
    TZ = None

STATUS = {
    "baru": {"admin": "Perlu ditinjau", "cust": "Menunggu dicek admin", "color": "blue"},
    "klarifikasi": {"admin": "Menunggu customer", "cust": "Admin butuh info tambahan", "color": "orange"},
    "dikonfirmasi": {"admin": "Dikonfirmasi", "cust": "Pesanan dikonfirmasi", "color": "violet"},
    "produksi": {"admin": "Diproduksi", "cust": "Sedang diproduksi", "color": "yellow"},
    "selesai": {"admin": "Selesai", "cust": "Selesai", "color": "green"},
}
STEPS = [("baru", "Pesanan dikirim"), ("dikonfirmasi", "Dikonfirmasi"),
         ("produksi", "Diproduksi"), ("selesai", "Selesai")]
STEP_INDEX = {"baru": 0, "klarifikasi": 0, "dikonfirmasi": 1, "produksi": 2, "selesai": 3}

_MONTHS = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def now():
    return datetime.now(TZ)


def fmt_time(t):
    return f"{t.day} {_MONTHS[t.month - 1]}, {t:%H:%M}"


def orders():
    return st.session_state.setdefault("orders", [])


def get(oid):
    return next((o for o in orders() if o["id"] == oid), None)


def _next_id():
    st.session_state["seq"] = st.session_state.get("seq", 1000) + 1
    return f"FRZ-{st.session_state['seq']}"


def create_order(text, name, phone="", source="Website", mine=False, when=None, status="baru"):
    """Buat pesanan baru dan langsung jalankan ekstraksi AI. Raise ValueError bila gagal."""
    res = P.run_extract(text)
    if res is None:
        raise ValueError("Pesan tidak berisi kata.")
    form, corr = P.form_from_result(res)
    t = when or now()
    o = {
        "id": _next_id(), "created": t, "name": (name or "").strip() or "Customer",
        "phone": (phone or "").strip(), "source": source, "mine": mine,
        "status": status, "unread": status == "baru", "replied": False, "filled": [],
        "messages": [{"by": "customer", "text": text, "time": t, "spans": res["spans"]}],
        "analysis": res, "form": form, "corrections": corr, "jenis": res["jenis"],
        "summary": None,
    }
    orders().insert(0, o)
    return o


def add_customer_reply(o, text):
    """Balasan customer: ekstrak, lalu isi HANYA field yang masih kosong. Kembalikan field terisi."""
    res = P.run_extract(text)
    filled = []
    if res:
        form, _ = P.form_from_result(res)
        for k, v in form.items():
            if k == "PRODUK" and o["form"].get(k, "").strip():
                continue
            if v and not o["form"].get(k, "").strip():
                o["form"][k] = v
                filled.append(k)
                st.session_state.pop(P.field_key(o["id"], k), None)
    o["messages"].append({"by": "customer", "text": text, "time": now(),
                          "spans": res["spans"] if res else []})
    o.update(status="baru", unread=True, replied=True, filled=filled)
    return filled


def add_admin_message(o, text, status=None):
    o["messages"].append({"by": "admin", "text": text, "time": now(), "spans": []})
    if status:
        o["status"] = status


def count(*statuses):
    return sum(1 for o in orders() if o["status"] in statuses)


SEED = [
    # menit lalu, nama, no. WA, sumber, pesan, status
    (300, "Laras", "0812-3311-0921", "WhatsApp",
     "mau handuk bordir 3 pcs nama Rizky ukuran 70x140 warna cream buat tanggal 12 januari",
     "produksi"),
    (95, "Pak Hendra", "0857-2210-4432", "Website",
     'kak mau pesan hampers lebaran 10 set untuk ibu kartunya "Selamat Idul Fitri"', "baru"),
    (40, "Dewi Lestari", "0813-9087-1123", "Instagram",
     "min, sjadah bordir 2 pc nm Dewi wrn maroon tgl 5 des", "baru"),
    (12, "Rina", "0821-4455-7788", "Website",
     "halo kak, mau pesan sajadah travel 2 pcs nama Aisyah warna navy ukuran 70x140 "
     "butuh tanggal 20 november", "baru"),
]


def ensure_seed():
    """Isi beberapa pesanan contoh dari customer lain supaya dashboard admin tidak kosong."""
    if st.session_state.get("seeded"):
        return
    st.session_state["seeded"] = True
    t = now()
    for mins, name, phone, src, text, status in SEED:
        create_order(text, name, phone, src, mine=False,
                     when=t - timedelta(minutes=mins), status=status)
