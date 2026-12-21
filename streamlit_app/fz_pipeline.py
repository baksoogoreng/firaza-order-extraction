"""
Pipeline AI: tokenizer -> BiLSTM-CRF (NumPy) -> span entitas, klasifier jenis pesanan,
normalisasi ke katalog, dan cek field wajib. Tanpa PyTorch.
"""
import html
import json
from pathlib import Path

import joblib
import streamlit as st

from src import schema as S
from src.normalizer import normalize_entities
from src.np_infer import NumpyNER
from src.tokenizer import tokenize_with_offsets

ROOT = Path(__file__).resolve().parent.parent
LOW_CONF = 0.60
MAX_TOKENS = 300

# (label, nama untuk admin, nama ramah untuk customer, warna sorotan)
LABELS = [
    ("PRODUK", "Produk", "produk", "#cfe8ff"),
    ("JUMLAH", "Jumlah", "jumlah pesanan", "#d7f5d0"),
    ("NAMA_PERSONALISASI", "Nama personalisasi", "nama yang ingin dibordir/dicetak", "#ffe0b8"),
    ("WARNA", "Warna", "warna", "#f6d1ee"),
    ("UKURAN", "Ukuran", "ukuran", "#e6e0ff"),
    ("TENGGAT", "Tenggat", "tanggal dibutuhkan", "#ffd9d9"),
    ("PENERIMA_ACARA", "Penerima / acara", "penerima atau acara", "#c9f1ee"),
    ("TEKS_KARTU", "Teks kartu", "tulisan kartu ucapan", "#fff3b0"),
]
NAME = {k: n for k, n, _, _ in LABELS}
FRIENDLY = {k: f for k, _, f, _ in LABELS}
COLOR = {k: c for k, _, _, c in LABELS}

NUMBER_WORDS = ["satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan",
                "sepuluh", "sebelas", "belas", "puluh", "ratus", "lusin", "setengah"]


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
    """Ekstraksi lengkap satu pesan. None jika teks tidak berisi kata."""
    toks = tokenize_with_offsets(text)
    if not toks:
        return None
    if len(toks) > MAX_TOKENS:
        raise ValueError(f"Pesan terlalu panjang (maksimal {MAX_TOKENS} kata).")
    path, tok_conf, seq_conf = load_ner().decode_with_conf([t for t, _, _ in toks])
    tags = [S.ID2TAG[i] for i in path]
    entities = {l: [] for l in S.ENTITY_LABELS}
    spans, low = [], []
    for label, a, b in spans_from_tags(tags):
        s_char, e_char = toks[a][1], toks[b - 1][2]
        conf = min(tok_conf[a:b])          # konservatif: token paling ragu
        is_low = conf < LOW_CONF
        entities[label].append(text[s_char:e_char])
        spans.append({"label": label, "start": s_char, "end": e_char,
                      "confidence": conf, "low": is_low})
        if is_low and label not in low:
            low.append(label)
    clf = load_clf()
    proba = clf.predict_proba([text])[0]
    k = int(proba.argmax())
    return {"text": text, "entities": entities, "spans": spans, "low": low,
            "seq_conf": seq_conf, "jenis": str(clf.classes_[k]), "jenis_conf": float(proba[k])}


def form_from_result(res):
    """Isi awal form dari hasil ekstraksi (nilai yang dinormalisasi ke katalog dipakai)."""
    norm = normalize_entities(res["entities"])
    form, corr = {}, {}
    for key, _, _, _ in LABELS:
        items = norm.get(key, [])
        fixed = [i for i in items if i["normal"]]
        if fixed:
            form[key] = "; ".join(i["normal"] or i["asli"] for i in items)
            corr[key] = [(i["asli"], i["normal"]) for i in fixed]
        else:
            form[key] = "; ".join(res["entities"].get(key, []))
    return form, corr


# ---------------------------------------------------------------- aturan
def split_values(v):
    return [s.strip() for s in (v or "").split(";") if s.strip()]


def entities_of(form):
    return {k: split_values(form.get(k, "")) for k, _, _, _ in LABELS}


def missing_of(form, jenis, personalized=None):
    return S.missing_fields(entities_of(form), jenis or None, personalized)


def order_missing(o):
    return missing_of(o["form"], o["jenis"], o["personalized"])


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
    """Teks pesan dengan sorotan entitas (HTML aman)."""
    parts, pos = [], 0
    for s in sorted(spans, key=lambda x: x["start"]):
        if s["start"] < pos:
            continue
        parts.append(html.escape(text[pos:s["start"]]))
        cls = "fz-hl low" if s["low"] else "fz-hl"
        parts.append(
            f'<mark class="{cls}" style="background:{COLOR[s["label"]]}" '
            f'title="{NAME[s["label"]]} | confidence {s["confidence"]:.3f}">'
            f'{html.escape(text[s["start"]:s["end"]])}<sup>{NAME[s["label"]]}</sup></mark>')
        pos = s["end"]
    parts.append(html.escape(text[pos:]))
    return "".join(parts)


def field_key(oid, label):
    """Kunci widget form admin per pesanan."""
    return f"form:{oid}:{label}"
