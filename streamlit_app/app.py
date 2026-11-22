"""
streamlit_app/app.py
Antarmuka Streamlit untuk Firaza Order Extraction.
Inferensi memakai NumPy (src/np_infer.py), tanpa PyTorch, supaya ringan untuk hosting gratis.
Jalankan lokal (dari root repo):  streamlit run streamlit_app/app.py
"""
import html
import json
import os
import sys
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Asisten Input Pesanan Firaza", page_icon="🎁", layout="wide")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402

from src import schema as S  # noqa: E402
from src.normalizer import normalize_entities  # noqa: E402
from src.np_infer import NumpyNER  # noqa: E402
from src.summarizer import summarize_order  # noqa: E402
from src.tokenizer import tokenize_with_offsets  # noqa: E402

# kunci Gemini dari Secrets (jika ada); tanpa kunci, ringkasan memakai template
try:
    if "GEMINI_API_KEY" in st.secrets:
        os.environ["GEMINI_API_KEY"] = str(st.secrets["GEMINI_API_KEY"])
except Exception:
    pass

LOW_CONF = 0.60
MAX_TOKENS = 300

LABELS = [
    ("PRODUK", "Produk", "#cfe8ff"),
    ("JUMLAH", "Jumlah", "#d7f5d0"),
    ("NAMA_PERSONALISASI", "Nama personalisasi", "#ffe0b8"),
    ("WARNA", "Warna", "#f6d1ee"),
    ("UKURAN", "Ukuran", "#e6e0ff"),
    ("TENGGAT", "Tenggat", "#ffd9d9"),
    ("PENERIMA_ACARA", "Penerima / acara", "#c9f1ee"),
    ("TEKS_KARTU", "Teks kartu", "#fff3b0"),
]
NAME = {k: n for k, n, _ in LABELS}
COLOR = {k: c for k, _, c in LABELS}
CATEGORY_NAME = {"sajadah": "Sajadah", "handuk": "Handuk", "mug": "Mug & tumbler",
                 "hampers": "Hampers & kado", "mukena": "Mukena"}
NUMBER_WORDS = ["satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan",
                "sepuluh", "sebelas", "belas", "puluh", "ratus", "lusin", "setengah"]
EXAMPLES = [
    "halo kak, mau pesan sajadah travel 2 pcs nama Aisyah warna navy ukuran 70x140 butuh tanggal 20 november",
    'kak mau pesan hampers lebaran 10 set untuk ibu kartunya "Selamat Idul Fitri"',
    "min, sjadah bordir 2 pc nm Dewi wrn maroon tgl 5 des",
    "kak mau pesan sajadah 2 pcs",
]


# ---------------------------------------------------------------- model
@st.cache_resource(show_spinner="Memuat model...")
def load_ner():
    return NumpyNER(str(ROOT / "models" / "word_crf_np.npz"))


@st.cache_resource(show_spinner="Menyiapkan klasifier...")
def load_clf():
    try:
        clf = joblib.load(ROOT / "models" / "order_clf.joblib")
        clf.predict_proba(["tes"])
        return clf
    except Exception:
        # versi scikit-learn berbeda: latih ulang dari data sintetis (beberapa detik)
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        path = ROOT / "data" / "processed" / "train.jsonl"
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        clf = Pipeline([
            ("tfidf", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(2, 5),
                                      sublinear_tf=True, min_df=2)),
            ("lr", LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced")),
        ])
        clf.fit([r["text"] for r in rows], [r["order_type"] for r in rows])
        return clf


def spans_from_tags(tags):
    """BIO -> [(label, start_token, end_token_eksklusif)]. I- tanpa B- dianggap awal span."""
    spans, cur = [], None
    for i, tag in enumerate(tags):
        if tag == "O":
            if cur:
                spans.append(tuple(cur))
                cur = None
            continue
        prefix, label = tag.split("-", 1)
        if prefix == "B" or cur is None or cur[0] != label:
            if cur:
                spans.append(tuple(cur))
            cur = [label, i, i + 1]
        else:
            cur[2] = i + 1
    if cur:
        spans.append(tuple(cur))
    return spans


def run_extract(text):
    toks = tokenize_with_offsets(text)
    if not toks:
        return None
    if len(toks) > MAX_TOKENS:
        raise ValueError(f"Maksimal {MAX_TOKENS} token.")
    path, tok_conf, seq_conf = load_ner().decode_with_conf([t for t, _, _ in toks])
    tags = [S.ID2TAG[i] for i in path]
    entities = {l: [] for l in S.ENTITY_LABELS}
    spans, low = [], []
    for label, a, b in spans_from_tags(tags):
        s_char, e_char = toks[a][1], toks[b - 1][2]
        conf = min(tok_conf[a:b])
        is_low = conf < LOW_CONF
        entities[label].append(text[s_char:e_char])
        spans.append({"label": label, "start": s_char, "end": e_char,
                      "confidence": conf, "low": is_low})
        if is_low and label not in low:
            low.append(label)
    proba = load_clf().predict_proba([text])[0]
    k = int(proba.argmax())
    return {"text": text, "entities": entities, "spans": spans, "low": low,
            "seq_conf": seq_conf, "jenis": str(load_clf().classes_[k]), "jenis_conf": float(proba[k])}


# ---------------------------------------------------------------- bantuan tampilan
def split_values(v):
    return [s.strip() for s in (v or "").split(";") if s.strip()]


def norm_size(s):
    s = "".join(s.lower().split())
    return s[:-2] if s.endswith("cm") else s


def out_of_catalog(label, value):
    """Nilai yang tidak cocok dengan katalog (hanya PRODUK, WARNA, UKURAN, JUMLAH)."""
    items = split_values(value)
    if label == "PRODUK":
        terms = [t.lower() for t in S.PRODUCT_TERMS]
        return [v for v in items
                if not any(t in v.lower() or (len(v) >= 4 and v.lower() in t) for t in terms)]
    if label == "WARNA":
        colors = [c.lower() for c in S.COLORS]
        return [v for v in items if v.lower() not in colors]
    if label == "UKURAN":
        ok = {norm_size(x) for x in S.SIZE_LETTERS + S.SIZE_DIMS}
        return [v for v in items if norm_size(v) not in ok]
    if label == "JUMLAH":
        def valid(v):
            l = v.lower()
            return (any(ch.isdigit() for ch in l) or any(w in l for w in NUMBER_WORDS)
                    or any(u in l for u in S.QTY_UNITS))
        return [v for v in items if not valid(v)]
    return []


def highlight_html(text, spans):
    parts, pos = [], 0
    for s in sorted(spans, key=lambda x: x["start"]):
        if s["start"] < pos:
            continue
        parts.append(html.escape(text[pos:s["start"]]))
        style = f"background:{COLOR[s['label']]};padding:2px 5px;border-radius:5px;color:#1a1a1a;"
        if s["low"]:
            style += "outline:2px dashed #d97706;"
        parts.append(
            f'<mark style="{style}" title="{NAME[s["label"]]} | confidence {s["confidence"]:.3f}">'
            f'{html.escape(text[s["start"]:s["end"]])}'
            f'<sup style="font-size:10px;margin-left:3px;opacity:.75">{NAME[s["label"]]}</sup></mark>')
        pos = s["end"]
    parts.append(html.escape(text[pos:]))
    return '<div style="line-height:2.1;white-space:pre-wrap">' + "".join(parts) + "</div>"


# ---------------------------------------------------------------- callback tombol
def set_example(i):
    st.session_state["text"] = EXAMPLES[i]


def do_extract():
    st.session_state["error"] = ""
    st.session_state["summary"] = None
    text = (st.session_state.get("text") or "").strip()
    if not text:
        st.session_state["result"] = None
        st.session_state["error"] = "Masukkan pesan customer terlebih dahulu."
        return
    try:
        res = run_extract(text)
    except Exception as e:
        st.session_state["result"] = None
        st.session_state["error"] = f"Gagal mengekstrak: {e}"
        return
    if res is None:
        st.session_state["result"] = None
        st.session_state["error"] = "Teks tidak berisi kata."
        return
    st.session_state["result"] = res
    norm = normalize_entities(res["entities"])
    corr = {}
    for key, _, _ in LABELS:
        items = norm.get(key, [])
        fixed = [i for i in items if i["normal"]]
        if fixed:
            st.session_state[f"f_{key}"] = "; ".join(i["normal"] or i["asli"] for i in items)
            corr[key] = [(i["asli"], i["normal"]) for i in fixed]
        else:
            st.session_state[f"f_{key}"] = "; ".join(res["entities"].get(key, []))
    st.session_state["corr"] = corr
    st.session_state["jenis"] = res["jenis"]


# ---------------------------------------------------------------- halaman
st.session_state.setdefault("text", "")
st.session_state.setdefault("error", "")
st.session_state.setdefault("result", None)
st.session_state.setdefault("summary", None)
st.session_state.setdefault("corr", {})

st.title("Asisten Input Pesanan Firaza")
st.caption("Tempel pesan customer, periksa hasil ekstraksi, lalu buat ringkasan pesanan.")

res = st.session_state["result"]
left, right = st.columns(2, gap="large")

with left:
    st.subheader("1. Pesan customer")
    st.text_area("Pesan customer", key="text", height=150, label_visibility="collapsed",
                 placeholder="Tempel pesan customer di sini...")
    c = st.columns([3, 1, 1, 1, 1])
    c[0].button("Ekstrak pesanan", type="primary", on_click=do_extract, use_container_width=True)
    for i in range(4):
        c[i + 1].button(f"#{i + 1}", key=f"ex{i}", on_click=set_example, args=(i,),
                        use_container_width=True)
    if st.session_state["error"]:
        st.error(st.session_state["error"])
    if res:
        st.markdown("**Teks dengan sorotan entitas**")
        st.markdown(highlight_html(res["text"], res["spans"]), unsafe_allow_html=True)
        st.caption(f"Garis putus-putus = model kurang yakin, mohon dicek. "
                   f"Model: word_crf (BiLSTM-CRF) | confidence kalimat: {res['seq_conf']:.4f}")

with right:
    st.subheader("2. Form pesanan (bisa diedit)")
    if not res:
        st.info("Hasil ekstraksi akan muncul di sini.")
    else:
        st.selectbox(f"Jenis pesanan (keyakinan {res['jenis_conf']:.4f})", [""] + S.ORDER_TYPES,
                     key="jenis", format_func=lambda x: x or "(belum ditentukan)")
        jenis = st.session_state.get("jenis") or None
        ents_now = {k: split_values(st.session_state.get(f"f_{k}", "")) for k, _, _ in LABELS}
        missing_now = S.missing_fields(ents_now, jenis)
        low = set(res["low"])
        corr = st.session_state["corr"]

        for key, name, _ in LABELS:
            st.text_input(name, key=f"f_{key}", placeholder="(tidak ditemukan)")
            value = st.session_state.get(f"f_{key}", "")
            notes = []
            if key in missing_now:
                notes.append(":red[wajib, kosong]")
            elif key in low and value.strip():
                notes.append(":orange[cek: model kurang yakin]")
            fixes = corr.get(key, [])
            if fixes and all(b in value for _, b in fixes):
                notes.append(":green[dikoreksi otomatis: " + ", ".join(f"{a} → {b}" for a, b in fixes) + "]")
            off = out_of_catalog(key, value)
            if off:
                notes.append(":gray[di luar katalog: " + ", ".join(off) + "]")
            if notes:
                st.caption(" · ".join(notes))
        st.caption("Beberapa nilai pada satu field dipisah titik koma (;).")

        if st.button("Buat ringkasan pesanan", type="primary"):
            with st.spinner("Membuat ringkasan..."):
                st.session_state["summary"] = summarize_order(jenis, ents_now, missing_now)
        out = st.session_state["summary"]
        if out:
            st.info(out["summary"])
            st.caption(f"Sumber: {out['source']}" + (f" | {out['note']}" if out.get("note") else ""))

with st.expander("Katalog tersedia (contoh, asumsi desain)"):
    cats = {}
    for term in S.PRODUCT_TERMS:
        cats.setdefault(S.category_of(term), []).append(term)
    for cat, terms in cats.items():
        st.markdown(f"**{CATEGORY_NAME.get(cat, cat)}**: " + ", ".join(terms))
    st.markdown("**Warna:** " + ", ".join(S.COLORS))
    st.markdown("**Ukuran:** " + ", ".join(S.SIZE_LETTERS + S.SIZE_DIMS)
                + " (berlaku untuk sajadah, handuk, dan mukena)")
    st.markdown("**Satuan jumlah:** " + ", ".join(S.QTY_UNITS))
    st.markdown("**Field wajib:** produk dan jumlah untuk semua pesanan, ditambah: " + "; ".join(
        f"{CATEGORY_NAME.get(cat, cat)}: " + ", ".join(NAME[f] for f in rule["required"])
        for cat, rule in S.FIELD_RULES.items() if cat != "unknown"))