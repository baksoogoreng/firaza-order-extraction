"""Tampilan customer: katalog, form pesan (chat bebas), dan pelacakan pesanan."""
import streamlit as st

import fz_catalog as C
import fz_pipeline as P
import fz_store as store
import fz_ui as ui
from fz_ui import esc
from src import schema as S

PAGES = {"katalog": ":material/storefront: Katalog",
         "custom": ":material/edit_note: Tulis pesanan",
         "saya": ":material/receipt_long: Pesanan saya"}

PLACEHOLDER = ("Contoh: mau pesan sajadah travel 2 pcs, nama Aisyah warna navy "
               "ukuran 70x140, butuh tanggal 20 november")

EXAMPLES = [
    ("Hampers lebaran", 'kak mau pesan hampers lebaran 10 set untuk ibu kartunya "Selamat Idul Fitri"'),
    ("Gaya singkatan", "min, sjadah bordir 2 pc nm Dewi wrn maroon tgl 5 des"),
    ("Kado nikahan", "halo kak mau kado pernikahan 1 set nama Rizky & Salsa warna dusty pink "
                     "buat tanggal 14 februari"),
]

HERO = """
<div class="fz-hero">
  <div>
    <div class="eyebrow">Hampers · Sajadah · Handuk · Kado</div>
    <h1>Hadiah personal,<br>dibuat sepenuh hati.</h1>
    <p>Pilih produk, lalu ceritakan pesananmu seperti chat biasa: nama yang ingin dibordir,
       warna, ukuran, dan kapan dibutuhkan. Sisanya biar tim Firaza yang rapikan.</p>
    <div class="perks">
      <span class="perk">✨ Bordir &amp; cetak nama</span>
      <span class="perk">💬 Pesan cukup lewat chat</span>
      <span class="perk">📦 Bisa partai besar</span>
    </div>
  </div>
  <div class="art"><span>🕌</span><span>🎁</span><span>🛁</span><span>💍</span><span>🧕</span><span>☕</span></div>
</div>
"""


def _goto(page):
    st.session_state["cust_page"] = page


# ---------------------------------------------------------------- form pesan
def _text_key(prefix):
    return f"{prefix}_text_{st.session_state.get(prefix + '_nonce', 0)}"


def _fill(prefix, text):
    st.session_state[_text_key(prefix)] = text


def _submit(prefix, name, phone, text, term=None, personalized=None):
    o = store.create_order(text, name, phone, "Website", mine=True,
                           product_hint=term, personalized=personalized)
    st.session_state["profile"] = {"name": name.strip(), "phone": phone.strip()}
    st.session_state.pop(prefix + "_check", None)
    st.session_state[prefix + "_nonce"] = st.session_state.get(prefix + "_nonce", 0) + 1
    st.session_state["_goto_cust"] = "saya"
    st.session_state["flash"] = ("🎉", f"Pesanan {o['id']} terkirim! Admin akan segera mengecek.")
    st.rerun()


def order_form(prefix, term=None, in_dialog=False):
    ss = st.session_state
    prof = ss.get("profile", {"name": "", "phone": ""})
    p = C.PRODUCT_BY_TERM.get(term)

    pers = None                      # None = tidak ada pilihan (ditebak dari isi pesan)
    if p:
        st.html(f'<div class="fz-mini"><div class="e">{p["emoji"]}</div><div>'
                f'<div class="n">{esc(p["name"])}</div>'
                f'<div class="p">mulai {C.rupiah(p["price"])}</div></div></div>')
        if S.can_personalize(p["category"]):
            if S.always_personalized(p["term"]):
                pers = True
                st.caption("✨ Produk ini selalu dibuat dengan bordir nama.")
            else:
                choice = st.segmented_control(
                    "Mau ditambah nama (bordir/cetak)?", ["polos", "nama"], default="polos",
                    required=True, key=f"{prefix}_pers", width="stretch",
                    format_func=lambda c: "Polos saja" if c == "polos" else "✨ Pakai nama")
                pers = choice == "nama"
        need = "".join(f'<span class="fz-chip need">{esc(P.FRIENDLY[f])}</span>'
                       for f in C.required_for(p["category"], pers))
        extra = ""
        if p["category"] in S.SIZE_CATEGORIES:
            sizes = "".join(f'<span class="fz-chip">{s}</span>' for s in S.SIZE_LETTERS + S.SIZE_DIMS)
            extra = ('<div style="font-size:.78rem;color:#78716C;margin-top:.5rem">Pilihan ukuran</div>'
                     f'<div class="fz-chips">{sizes}</div>')
        st.html('<div style="font-size:.82rem;color:#57534E;margin-top:.7rem">'
                f'Biar cepat diproses, sebutkan:</div><div class="fz-chips">{need}</div>{extra}')

    c1, c2 = st.columns(2)
    name = c1.text_input("Nama kamu", value=prof["name"], key=f"{prefix}_name", placeholder="mis. Rina")
    phone = c2.text_input("No. WhatsApp", value=prof["phone"], key=f"{prefix}_phone",
                          placeholder="08xx-xxxx-xxxx")
    text = st.text_area("Pesan untuk admin", value=f"Halo kak, mau pesan {term} " if term else "",
                        key=_text_key(prefix), height=140, placeholder=PLACEHOLDER)
    st.caption("Tulis seperti chat biasa. Singkatan dan typo tidak apa-apa.")

    txt = text.strip()
    chk = ss.get(prefix + "_check")
    pending = chk is not None and (chk["text"], chk["pers"]) == (txt, pers)
    if pending:
        miss = ", ".join(f"**{P.FRIENDLY[f]}**" for f in chk["missing"])
        st.warning(f"Sepertinya kamu belum menyebutkan {miss}. Tambahkan ke pesan supaya lebih cepat "
                   "diproses, atau kirim saja dan admin akan menanyakannya.", icon=":material/lightbulb:")

    label = "Kirim apa adanya" if pending else "Kirim pesanan"
    if not st.button(label, type="primary", key=f"{prefix}_send", icon=":material/send:", width="stretch"):
        return
    if not name.strip():
        st.error("Isi nama kamu dulu ya.")
        return
    if not txt:
        st.error("Pesannya masih kosong.")
        return
    if not pending:
        try:
            d = store.prepare(txt, term, pers)
        except ValueError as e:
            st.error(str(e))
            return
        missing = P.missing_of(d["form"], d["jenis"], d["personalized"])
        if missing:
            ss[prefix + "_check"] = {"text": txt, "pers": pers, "missing": missing}
            st.rerun(scope="fragment" if in_dialog else "app")
    try:
        _submit(prefix, name, phone, txt, term, pers)
    except ValueError as e:
        st.error(str(e))


@st.dialog("Pesan produk", width="medium")
def order_dialog(term):
    order_form("dlg_" + term.replace(" ", "_"), term, in_dialog=True)


# ---------------------------------------------------------------- halaman
def page_catalog():
    st.html(HERO)
    ui.section("Katalog", "Semua produk custom bisa dipersonalisasi dengan nama atau inisial.")
    c1, c2 = st.columns([3, 1.3], vertical_alignment="center")
    with c1:
        st.session_state.setdefault("cat_filter", "semua")
        cat = st.pills("Kategori", ["semua", *C.CATEGORIES], key="cat_filter",
                       label_visibility="collapsed",
                       format_func=lambda c: "Semua" if c == "semua"
                       else f'{C.CATEGORIES[c]["icon"]} {C.CATEGORIES[c]["name"]}')
    with c2:
        q = st.text_input("Cari produk", key="cat_q", placeholder="Cari produk…",
                          label_visibility="collapsed", icon=":material/search:")

    items = [p for p in C.PRODUCTS
             if (not cat or cat == "semua" or p["category"] == cat)
             and (not q or q.lower() in p["name"].lower())]
    if not items:
        st.info("Produk tidak ditemukan. Coba kata lain, atau tulis pesanan custom.")
        return

    for row in range(0, len(items), 3):
        cols = st.columns(3, gap="medium")
        for col, p in zip(cols, items[row:row + 3]):
            with col, st.container(border=True, key=f"pcard_{p['term'].replace(' ', '_')}"):
                tag = '<span class="tag">Bisa custom</span>' if p["custom"] else '<span class="tag">Ready stock</span>'
                st.html(f'<div class="fz-tile {p["category"]}">{tag}{p["emoji"]}</div>'
                        f'<div class="fz-pname">{esc(p["name"])}</div>'
                        f'<div class="fz-pdesc">{esc(p["desc"])}</div>'
                        f'<div class="fz-price">mulai <b>{C.rupiah(p["price"])}</b></div>')
                if st.button("Pesan sekarang", key=f"buy_{p['term']}", type="primary",
                             icon=":material/shopping_bag:", width="stretch"):
                    order_dialog(p["term"])


def page_custom():
    left, right = st.columns([1, 1.35], gap="large")
    with left:
        ui.section("Punya ide hadiah sendiri?",
                   "Ceritakan saja kebutuhanmu, tidak perlu memilih produk dulu.")
        st.html(
            '<ul class="fz-tips" style="font-size:.9rem;color:#44403C;padding-left:1.1rem">'
            "<li><b>Produk</b> dan <b>jumlah</b> yang diinginkan</li>"
            "<li><b>Nama</b> yang ingin dibordir atau dicetak</li>"
            "<li><b>Warna</b> dan <b>ukuran</b> (kalau ada pilihannya)</li>"
            "<li><b>Kapan dibutuhkan</b>, untuk siapa atau acara apa</li>"
            "<li>Tulisan <b>kartu ucapan</b> dalam tanda kutip</li></ul>")
        st.caption("Coba contoh pesan:")
        for label, text in EXAMPLES:
            st.button(label, key=f"ex_{label}", on_click=_fill, args=("cf", text),
                      icon=":material/chat_bubble:", type="tertiary")
    with right, st.container(border=True, key="card_custom"):
        order_form("cf")


def _order_details(o):
    rows = []
    if o.get("jenis"):
        rows.append(("Jenis pesanan", o["jenis"]))
    cat = S.order_category(P.entities_of(o["form"]), o["jenis"])
    if S.can_personalize(cat):
        rows.append(("Personalisasi", "Ya, pakai nama" if o["personalized"] else "Polos"))
    for key, _, friendly, _ in P.LABELS:
        if o["form"].get(key, "").strip():
            rows.append((friendly[0].upper() + friendly[1:], o["form"][key]))
    body = "".join(f"<dt>{esc(a)}</dt><dd>{esc(b)}</dd>" for a, b in rows)
    return f'<dl class="fz-detail">{body}</dl>'


def page_mine():
    mine = [o for o in store.orders() if o["mine"]]
    if not mine:
        st.html('<div class="fz-empty"><div class="big">🛍️</div>'
                '<div class="t">Belum ada pesanan</div>'
                '<div>Pilih produk dari katalog atau tulis pesanan custom.</div></div>')
        _, mid, _ = st.columns([1, 1, 1])
        mid.button("Lihat katalog", on_click=_goto, args=("katalog",), type="primary",
                   icon=":material/storefront:", width="stretch")
        return

    ui.section("Pesanan saya", "Pantau status pesanan dan balas pertanyaan admin di sini.")
    for o in mine:
        with st.container(border=True, key=f"myo_{o['id']}"):
            st.html(f'<div class="fz-ohead"><div class="fz-oid">{o["id"]}'
                    f'<span class="fz-odate">{store.fmt_time(o["created"])}</span></div>'
                    f'{ui.status_badge(o["status"], "cust")}</div>')
            st.html(ui.stepper(o["status"]))
            if o["status"] == "klarifikasi":
                st.info("Admin membutuhkan sedikit info tambahan. Balas di bawah ya.",
                        icon=":material/support_agent:")
            st.html(ui.chat(o["messages"], me="customer"))
            if o["status"] == "klarifikasi":
                with st.form(f"reply_{o['id']}", clear_on_submit=True, border=False):
                    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
                    reply = c1.text_input("Balas admin", placeholder="Tulis balasan…",
                                          label_visibility="collapsed")
                    sent = c2.form_submit_button("Kirim", type="primary", icon=":material/send:",
                                                 width="stretch")
                if sent and reply.strip():
                    store.add_customer_reply(o, reply.strip())
                    st.session_state["flash"] = ("✅", "Balasan terkirim ke admin.")
                    st.rerun()
            if o["status"] in ("dikonfirmasi", "produksi", "selesai"):
                st.markdown("**Rincian pesanan**")
                st.html(_order_details(o))


def render():
    ss = st.session_state
    n_mine = sum(1 for o in store.orders() if o["mine"])
    ss.setdefault("cust_page", "katalog")
    page = st.segmented_control(
        "Menu", list(PAGES), key="cust_page", required=True, label_visibility="collapsed",
        format_func=lambda k: PAGES[k] + (f" · {n_mine}" if k == "saya" and n_mine else ""))
    if page == "katalog":
        page_catalog()
    elif page == "custom":
        page_custom()
    else:
        page_mine()
