"""Tampilan admin: kotak masuk, analisis AI, form koreksi, klarifikasi, dan status produksi."""
import pandas as pd
import streamlit as st

import fz_catalog as C
import fz_pipeline as P
import fz_store as store
import fz_ui as ui
from fz_ui import esc
from src import schema as S
from src.summarizer import summarize_order

PAGES = {"inbox": ":material/inbox: Pesanan masuk",
         "manual": ":material/content_paste: Input pesan manual",
         "katalog": ":material/menu_book: Katalog & aturan"}

FILTERS = {"semua": ("Semua", None),
           "baru": ("Perlu ditinjau", ("baru",)),
           "klarifikasi": ("Menunggu customer", ("klarifikasi",)),
           "proses": ("Diproses", ("dikonfirmasi", "produksi")),
           "selesai": ("Selesai", ("selesai",))}

SOURCES = ["WhatsApp", "Instagram", "Shopee", "Tokopedia", "Telepon"]

MANUAL_EXAMPLES = [
    "kak mau pesan sajadah 2 pcs",
    "mau mug 12 pcs buat souvenir aqiqah nama Arsyila warna putih, butuh minggu depan",
    "kak handuk bayi 5 pcs nm Kenzo wrn biru muda ukuran 60x120 bsk lusa bisa?",
]


def _jenis_key(oid):
    return f"jenis:{oid}"


def _pers_key(oid):
    return f"pers:{oid}"


def _select(oid):
    st.session_state["sel"] = oid


def _sync_from_widgets(o):
    """Salin nilai widget form (jika ada) ke data pesanan."""
    ss = st.session_state
    for key, *_ in P.LABELS:
        k = P.field_key(o["id"], key)
        if k in ss:
            o["form"][key] = ss[k]
    if _jenis_key(o["id"]) in ss:
        o["jenis"] = ss[_jenis_key(o["id"])] or None
    if _pers_key(o["id"]) in ss:
        o["personalized"] = ss[_pers_key(o["id"])]


def _revert(oid, key):
    o = store.get(oid)
    k = P.field_key(oid, key)
    value = st.session_state.get(k, o["form"].get(key, ""))
    for asli, normal in o["corrections"].get(key, []):
        value = value.replace(normal, asli)
    st.session_state[k] = value
    o["corrections"][key] = []


def _draft_clarification(o, missing):
    produk = o["form"].get("PRODUK", "").strip()
    lines = [f"Halo Kak {o['name']}, terima kasih sudah memesan{' ' + produk if produk else ''} "
             "di Firaza 😊"]
    hints = {
        "PRODUK": "Produk yang ingin dipesan",
        "JUMLAH": "Jumlah pesanan",
        "NAMA_PERSONALISASI": "Nama yang ingin dibordir/dicetak",
        "UKURAN": f"Ukuran (pilihan: {', '.join(S.SIZE_LETTERS)} atau {', '.join(S.SIZE_DIMS)} cm)",
        "WARNA": f"Warna (pilihan: {', '.join(S.COLORS)})",
        "TENGGAT": "Tanggal pesanan dibutuhkan",
    }
    if missing:
        lines.append("Supaya pesanannya bisa langsung kami proses, boleh dilengkapi info berikut?")
        lines += [f"• {hints.get(f, P.NAME[f])}" for f in missing]
    else:
        lines.append("Boleh dibantu konfirmasi ulang detail pesanannya?")
    lines.append("Terima kasih!")
    return "\n".join(lines)


@st.dialog("Minta info tambahan", width="medium")
def clarify_dialog(oid, missing):
    o = store.get(oid)
    st.caption("Draft dibuat otomatis dari field wajib yang masih kosong. Edit dulu bila perlu.")
    msg = st.text_area("Pesan ke customer", value=_draft_clarification(o, missing), height=240)
    if st.button("Kirim ke customer", type="primary", icon=":material/send:", width="stretch"):
        if msg.strip():
            store.add_admin_message(o, msg.strip(), status="klarifikasi")
            st.session_state["flash"] = ("📨", f"Pertanyaan terkirim ke {o['name']}.")
            st.rerun()


def _make_summary(o, missing):
    ents = P.entities_of(o["form"])
    with st.spinner("Menyusun ringkasan..."):
        o["summary"] = summarize_order(o["jenis"], ents, missing)


# ---------------------------------------------------------------- kotak masuk
def _inbox_card(o, selected):
    missing = P.order_missing(o)
    badges = [ui.status_badge(o["status"], "admin")]
    if missing and o["status"] in ("baru", "klarifikasi"):
        badges.append(ui.badge(f"{len(missing)} info kurang", "red"))
    if o["replied"] and o["status"] == "baru":
        badges.append(ui.badge("Customer membalas", "green"))
    produk = o["form"].get("PRODUK") or "produk belum terbaca"
    dot = '<span class="dot-new"></span>' if o["unread"] else ""
    last = o["messages"][-1]["text"]
    with st.container(border=True, key=("ibxsel_" if selected else "ibx_") + o["id"]):
        st.html(f'<div class="fz-ibx-top"><span class="fz-ibx-id">{dot}{o["id"]}</span>'
                f'<span class="fz-ibx-time">{store.fmt_time(o["created"])}</span></div>'
                f'<div class="fz-ibx-name">{esc(o["name"])} · {esc(produk)}</div>'
                f'<div class="fz-ibx-msg">{esc(last)}</div>'
                f'<div class="fz-ibx-badges">{"".join(badges)}</div>')
        st.button("Sedang dibuka" if selected else "Buka pesanan", key=f"open_{o['id']}",
                  on_click=_select, args=(o["id"],), type="tertiary", disabled=selected,
                  icon=":material/chevron_right:", icon_position="right")


def _detail(o):
    ss = st.session_state
    oid = o["id"]
    o["unread"] = False
    for key, *_ in P.LABELS:
        ss.setdefault(P.field_key(oid, key), o["form"].get(key, ""))
    ss.setdefault(_jenis_key(oid), o["jenis"] or "")
    ss.setdefault(_pers_key(oid), bool(o["personalized"]))
    a = o["analysis"]

    # ---- percakapan + analisis AI
    with st.container(border=True, key="panel_conv"):
        meta = " · ".join(x for x in [o["source"], o["phone"], store.fmt_time(o["created"])] if x)
        st.html(f'<div class="fz-dhead"><div><div class="fz-dtitle">{o["id"]} · {esc(o["name"])}</div>'
                f'<div class="fz-dmeta">{esc(meta)}</div></div>'
                f'{ui.status_badge(o["status"], "admin")}</div>'
                f'<div class="fz-ai"><span>🤖 <b>Analisis AI</b></span>'
                f'<span>Jenis: <b>{esc(a["jenis"])}</b> ({a["jenis_conf"]:.0%})</span>'
                f'<span>Keyakinan kalimat: <b>{a["seq_conf"]:.0%}</b></span>'
                f'<span>Entitas: <b>{len(a["spans"])}</b></span>'
                f'<span>Model: word_crf (BiLSTM-CRF, NumPy)</span></div>')
        st.html('<div style="font-weight:700;margin:1rem 0 .6rem">Percakapan</div>'
                + ui.chat(o["messages"], me="admin", highlight=True, customer_name=o["name"])
                + ui.legend())
        if o["replied"] and o["status"] == "baru":
            if o["filled"]:
                st.success("Balasan customer otomatis mengisi: "
                           + ", ".join(P.NAME[f] for f in o["filled"]) + ". Mohon dicek.",
                           icon=":material/auto_fix_high:")
            else:
                st.info("Customer membalas, tetapi AI tidak menemukan info baru. Baca balasannya dan "
                        "isi form secara manual.", icon=":material/info:")

    # ---- form data pesanan
    with st.container(border=True, key="panel_form"):
        st.html('<div class="fz-sec-t" style="font-size:1.15rem">Data pesanan</div>'
                '<div class="fz-sec-s" style="margin-bottom:.4rem">Diisi otomatis oleh AI. '
                'Periksa dan koreksi sebelum dikonfirmasi. Beberapa nilai dipisah titik koma (;).</div>')
        st.selectbox(f"Jenis pesanan", [""] + S.ORDER_TYPES, key=_jenis_key(oid),
                     format_func=lambda x: x or "(belum ditentukan)")
        jenis = ss[_jenis_key(oid)] or None
        form_now = {k: ss[P.field_key(oid, k)] for k, *_ in P.LABELS}
        cat = S.order_category(P.entities_of(form_now), jenis)
        pers = o["personalized"]
        if S.can_personalize(cat):
            src = ("dipilih customer" if o["pers_source"] == "customer"
                   else "tebakan awal dari isi pesan")
            st.toggle("Pesanan dipersonalisasi (bordir/cetak nama)", key=_pers_key(oid),
                      help=f"Nilai awal: {src}. Jika aktif, nama personalisasi dan tenggat menjadi wajib.")
            pers = ss[_pers_key(oid)]
        missing = P.missing_of(form_now, jenis, pers)
        low = set(a["low"])

        cols = st.columns(2)
        for i, (key, name, _, _) in enumerate(P.LABELS):
            with cols[i % 2]:
                st.text_input(name, key=P.field_key(oid, key), placeholder="(tidak ditemukan)")
                value = ss[P.field_key(oid, key)]
                notes = []
                if key in missing:
                    notes.append('<span class="red">● wajib, belum ada</span>')
                elif key == "PRODUK" and o["product_from_card"] and value == o["product_from_card"]:
                    notes.append('<span class="green">diambil dari produk yang dipilih customer '
                                 'di katalog</span>')
                elif key in low and value.strip():
                    notes.append('<span class="amber">● AI kurang yakin, mohon dicek</span>')
                fixes = [(x, y) for x, y in o["corrections"].get(key, []) if y in value]
                if fixes:
                    notes.append('<span class="green">dikoreksi otomatis: '
                                 + esc(", ".join(f"{x} → {y}" for x, y in fixes)) + "</span>")
                off = P.out_of_catalog(key, value)
                if off:
                    notes.append(f'<span class="gray">di luar katalog: {esc(", ".join(off))}</span>')
                if notes:
                    st.html(f'<div class="fz-note">{" · ".join(notes)}</div>')
                if fixes:
                    st.button("Pakai teks asli", key=f"rev_{oid}_{key}", type="tertiary",
                              on_click=_revert, args=(oid, key), icon=":material/undo:")
        _sync_from_widgets(o)

        if missing:
            st.warning("Belum lengkap: **" + ", ".join(P.NAME[f] for f in missing)
                       + "**. Lengkapi sendiri atau minta info ke customer.", icon=":material/error:")
        else:
            st.success("Semua field wajib sudah terisi.", icon=":material/check_circle:")

    # ---- tindakan
    with st.container(border=True, key="panel_act"):
        st.html('<div style="font-weight:700;margin-bottom:.2rem">Tindakan</div>')
        status = o["status"]
        c = st.columns(3)
        if status in ("baru", "klarifikasi"):
            if c[0].button("Minta info tambahan", icon=":material/forum:", key=f"ask_{oid}",
                           width="stretch"):
                clarify_dialog(oid, missing)
            if c[1].button("Konfirmasi pesanan", type="primary", icon=":material/task_alt:",
                           key=f"ok_{oid}", width="stretch", disabled=bool(missing),
                           help="Lengkapi field wajib dulu" if missing else None):
                _make_summary(o, missing)
                o["status"] = "dikonfirmasi"
                store.add_admin_message(o, f"Terima kasih Kak {o['name']}, pesanan {oid} sudah kami "
                                           "konfirmasi dan segera masuk antrean produksi 🙏")
                ss["flash"] = ("✅", f"{oid} dikonfirmasi.")
                st.rerun()
        elif status == "dikonfirmasi":
            if c[0].button("Mulai produksi", type="primary", icon=":material/precision_manufacturing:",
                           key=f"prod_{oid}", width="stretch"):
                o["status"] = "produksi"
                store.add_admin_message(o, "Pesanan kamu sedang kami produksi ya, Kak ✂️🧵")
                st.rerun()
        elif status == "produksi":
            if c[0].button("Tandai selesai", type="primary", icon=":material/inventory_2:",
                           key=f"done_{oid}", width="stretch"):
                o["status"] = "selesai"
                store.add_admin_message(o, "Pesanan sudah selesai dan siap dikirim 🎁 Terima kasih!")
                st.rerun()
        else:
            c[0].html(ui.badge("Pesanan selesai", "green"))
        if c[2].button("Perbarui ringkasan" if o["summary"] else "Buat ringkasan",
                       icon=":material/auto_awesome:", key=f"sum_{oid}", width="stretch"):
            _make_summary(o, missing)
        if o["summary"]:
            s = o["summary"]
            src = s["source"] + (f" · {s['note']}" if s.get("note") else "")
            st.html(f'<div class="fz-sheet"><div class="t">Ringkasan pesanan</div>{esc(s["summary"])}'
                    f'<div style="font-size:.72rem;color:#A8A29E;margin-top:.5rem">Sumber: {esc(src)}</div></div>')


def page_inbox():
    ss = st.session_state
    sel = store.get(ss.get("sel"))
    if sel:
        _sync_from_widgets(sel)

    labels = [("Perlu ditinjau", store.count("baru"), ":material/notifications_active:"),
              ("Menunggu customer", store.count("klarifikasi"), ":material/hourglass_top:"),
              ("Diproses", store.count("dikonfirmasi", "produksi"), ":material/precision_manufacturing:"),
              ("Selesai", store.count("selesai"), ":material/check_circle:")]
    for i, (col, (label, n, icon)) in enumerate(zip(st.columns(4), labels)):
        with col, st.container(border=True, key=f"metric_{i}"):
            st.metric(f"{icon} {label}", n)

    def fmt(k):
        name, sts = FILTERS[k]
        n = len(store.orders()) if sts is None else store.count(*sts)
        return f"{name} ({n})"

    st.session_state.setdefault("adm_filter", "semua")
    flt = st.pills("Filter", list(FILTERS), key="adm_filter",
                   format_func=fmt, label_visibility="collapsed") or "semua"
    sts = FILTERS[flt][1]
    lst = [o for o in store.orders() if sts is None or o["status"] in sts]
    if not lst:
        st.info("Tidak ada pesanan di kategori ini.", icon=":material/inbox:")
        return
    if ss.get("sel") not in {o["id"] for o in lst}:
        ss["sel"] = lst[0]["id"]

    left, right = st.columns([1, 2.1], gap="medium")
    with left, st.container(height=980, border=False):
        for o in lst:
            _inbox_card(o, o["id"] == ss["sel"])
    with right:
        _detail(store.get(ss["sel"]))


def page_manual():
    ss = st.session_state
    nonce = ss.get("man_nonce", 0)
    tkey = f"man_text_{nonce}"

    def fill(t):
        ss[tkey] = t

    left, right = st.columns([1.4, 1], gap="large")
    with left, st.container(border=True, key="card_manual"):
        ui.section("Input pesan manual",
                   "Tempel chat dari WhatsApp, Instagram, atau marketplace. AI langsung mengekstrak datanya.")
        c1, c2 = st.columns(2)
        name = c1.text_input("Nama customer", key=f"man_name_{nonce}", placeholder="mis. Bu Sari")
        src = c2.selectbox("Sumber pesan", SOURCES, key=f"man_src_{nonce}")
        text = st.text_area("Isi chat customer", key=tkey, height=150,
                            placeholder="Tempel pesan customer di sini…")
        st.caption("Contoh:")
        ec = st.columns(len(MANUAL_EXAMPLES))
        for i, (col, t) in enumerate(zip(ec, MANUAL_EXAMPLES)):
            col.button(f"Contoh {i + 1}", key=f"mex_{i}", on_click=fill, args=(t,),
                       type="secondary", width="stretch", help=t)
        if st.button("Proses dengan AI", type="primary", icon=":material/auto_awesome:", width="stretch"):
            if not text.strip():
                st.error("Isi chat customer dulu.")
            else:
                try:
                    o = store.create_order(text.strip(), name or "Customer", "", src, mine=False)
                except ValueError as e:
                    st.error(str(e))
                else:
                    ss["sel"] = o["id"]
                    ss["man_nonce"] = nonce + 1
                    ss["_goto_adm"] = "inbox"
                    ss["flash"] = ("🤖", f"{o['id']} dibuat dan diekstrak oleh AI.")
                    st.rerun()
    with right:
        ui.section("Cara kerja AI", "Yang terjadi saat pesan masuk")
        st.html("""
        <ol class="fz-tips" style="font-size:.88rem;color:#44403C;padding-left:1.2rem;line-height:1.55">
          <li><b>Tokenisasi</b> pesan menjadi kata beserta posisi karakternya.</li>
          <li><b>BiLSTM-CRF</b> (dilatih dari nol) memberi tag BIO pada tiap kata untuk 8 jenis entitas.</li>
          <li><b>Klasifier</b> TF-IDF + Logistic Regression menebak jenis pesanan.</li>
          <li><b>Normalizer</b> merapikan typo produk dan warna ke istilah katalog.</li>
          <li><b>Aturan field wajib</b> per kategori menandai info yang belum ada. Tidak ada nilai yang ditebak.</li>
          <li><b>Admin</b> memeriksa, mengoreksi, lalu mengonfirmasi. Ringkasan dibuat oleh Gemini
              (atau template bila Gemini tidak tersedia).</li>
        </ol>""")


def page_catalog():
    ui.section("Katalog & aturan", "Sumber yang sama dipakai untuk data latih model dan validasi form.")
    df = pd.DataFrame([{"Produk": p["name"], "Kategori": C.CATEGORIES[p["category"]]["name"],
                        "Jenis pesanan": S.PRODUCT_TERMS[p["term"]], "Harga contoh": C.rupiah(p["price"])}
                       for p in C.PRODUCTS])
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        st.dataframe(df, hide_index=True, width="stretch", height=670)
    with right:
        with st.container(border=True, key="card_rules"):
            st.markdown("**Field wajib**")
            names = lambda fs: ", ".join(P.NAME[f] for f in fs) or "-"
            rows = [{"Kategori": "Semua produk", "Wajib": names(S.ALWAYS_REQUIRED),
                     "+ Jika pakai nama": "-"}]
            for cat, rule in S.FIELD_RULES.items():
                name = C.CATEGORIES.get(cat, {}).get("name", "Produk tidak dikenali")
                rows.append({"Kategori": name, "Wajib": "+ " + names(rule["required"]),
                             "+ Jika pakai nama": names(rule["personal"])})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        with st.container(border=True, key="card_opts"):
            chips = lambda xs: '<div class="fz-chips">' + "".join(
                f'<span class="fz-chip">{esc(x)}</span>' for x in xs) + "</div>"
            st.html("<b>Warna</b>" + chips(S.COLORS)
                    + "<div style='margin-top:.7rem'><b>Ukuran</b></div>" + chips(S.SIZE_LETTERS + S.SIZE_DIMS)
                    + "<div style='margin-top:.7rem'><b>Satuan jumlah</b></div>" + chips(S.QTY_UNITS))
        st.caption("Katalog dan aturan adalah asumsi desain untuk demo, bukan data operasional Firaza.")


def render():
    ss = st.session_state
    ss.setdefault("adm_page", "inbox")
    n_new = store.count("baru")
    page = st.segmented_control(
        "Menu admin", list(PAGES), key="adm_page", required=True, label_visibility="collapsed",
        format_func=lambda k: PAGES[k] + (f" · {n_new}" if k == "inbox" and n_new else ""))
    if page == "inbox":
        page_inbox()
    elif page == "manual":
        page_manual()
    else:
        page_catalog()
