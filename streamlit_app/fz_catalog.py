"""
Data tampilan katalog untuk demo (emoji, deskripsi, harga contoh).
Istilah produk diambil dari src/schema.py supaya sama dengan data latih model.
Harga hanya contoh untuk demo, bukan harga asli Firaza.
"""
from src import schema as S

CATEGORIES = {
    "sajadah": {"name": "Sajadah", "icon": "🕌"},
    "handuk": {"name": "Handuk", "icon": "🛁"},
    "hampers": {"name": "Hampers & Kado", "icon": "🎁"},
    "mukena": {"name": "Mukena", "icon": "🧕"},
    "mug": {"name": "Mug & Tumbler", "icon": "☕"},
}

_INFO = {
    "sajadah": ("🕌", "Sajadah lembut dengan bordir nama, cocok untuk hadiah.", 85000),
    "sajadah travel": ("✈️", "Ringan dan mudah dilipat, pas dibawa bepergian.", 65000),
    "sajadah anak": ("🧒", "Ukuran mungil dengan warna ceria untuk si kecil.", 55000),
    "sajadah bordir": ("🧵", "Bordir nama premium dengan pilihan warna benang.", 120000),
    "handuk": ("🧺", "Handuk katun serbaguna, bisa bordir nama.", 45000),
    "handuk mandi": ("🛁", "Tebal dan menyerap, nyaman dipakai sehari-hari.", 60000),
    "handuk bordir": ("🪡", "Handuk dengan bordir nama atau inisial.", 75000),
    "handuk kimono": ("🥋", "Kimono handuk yang bisa dipersonalisasi.", 150000),
    "handuk bayi": ("👶", "Lembut untuk kulit bayi, kado lahiran favorit.", 50000),
    "hampers": ("🎁", "Hampers custom, isi menyesuaikan budget dan acara.", 150000),
    "hampers lebaran": ("🌙", "Paket lebaran lengkap dengan kartu ucapan.", 200000),
    "hampers ramadan": ("🏮", "Hampers untuk berbuka dan ibadah di bulan Ramadan.", 175000),
    "hampers wisuda": ("🎓", "Rayakan kelulusan dengan hampers personal.", 160000),
    "kado pernikahan": ("💍", "Kado pernikahan elegan dengan nama pasangan.", 250000),
    "paket kado": ("🎀", "Paket kado siap kirim untuk berbagai acara.", 100000),
    "mukena": ("🧕", "Mukena ready stock dalam berbagai ukuran.", 135000),
    "mug": ("☕", "Mug keramik dengan cetak nama.", 40000),
    "tumbler": ("🥤", "Tumbler stainless dengan nama custom.", 70000),
}

PRODUCTS = []
for term in S.PRODUCT_TERMS:
    emoji, desc, price = _INFO.get(term, ("🎁", "Produk custom Firaza.", 50000))
    PRODUCTS.append({
        "term": term,
        "name": term.title(),
        "category": S.category_of(term),
        "emoji": emoji,
        "desc": desc,
        "price": price,
        "custom": S.PRODUCT_TERMS[term] != "Ready Stock",
    })

PRODUCT_BY_TERM = {p["term"]: p for p in PRODUCTS}


def rupiah(n: int) -> str:
    return "Rp" + f"{n:,}".replace(",", ".")


def required_for(category: str):
    """Field wajib untuk kategori (sama dengan aturan di schema)."""
    rule = S.FIELD_RULES.get(category, S.FIELD_RULES["unknown"])
    return S.ALWAYS_REQUIRED + [f for f in rule["required"] if f not in S.ALWAYS_REQUIRED]
