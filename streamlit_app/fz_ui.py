"""Komponen tampilan (HTML + CSS) yang dipakai kedua peran."""
import html
from pathlib import Path

import streamlit as st

import fz_pipeline as P
import fz_store as store

CSS_PATH = Path(__file__).with_name("style.css")


def inject_css():
    st.html(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>")


def esc(s):
    return html.escape(str(s or ""))


def brand():
    return (
        '<div class="fz-brand">'
        '<div class="fz-logo">F</div>'
        '<div><div class="fz-name">Firaza</div>'
        '<div class="fz-tag">Hampers &amp; Personalized Gifts</div></div>'
        '</div>'
    )


def badge(label, color):
    return f'<span class="fz-b {color}">{esc(label)}</span>'


def status_badge(status, side):
    s = store.STATUS[status]
    return badge(s[side], s["color"])


def stepper(status):
    idx = store.STEP_INDEX[status]
    items = []
    for i, (_, label) in enumerate(store.STEPS):
        done = i < idx or (i == idx and status == "selesai")
        cls = "done" if done else ("cur" if i == idx else "")
        dot = "✓" if done else str(i + 1)
        items.append(f'<div class="fz-step {cls}"><span class="dot">{dot}</span>'
                     f'<span class="lbl">{label}</span></div>')
    return f'<div class="fz-steps">{"".join(items)}</div>'


def chat(messages, me, highlight=False, customer_name="Customer"):
    """Gelembung percakapan. me = 'customer' atau 'admin' (pesan milik 'me' di kanan)."""
    out = []
    for m in messages:
        mine = m["by"] == me
        who = "Kamu" if mine else ("Admin Firaza" if m["by"] == "admin" else customer_name)
        if highlight and m["by"] == "customer" and m.get("spans") is not None:
            body = P.highlight_html(m["text"], m["spans"])
        else:
            body = esc(m["text"])
        cls = "me" if mine else "them"
        out.append(f'<div class="fz-msg {cls}"><div class="fz-bubble {m["by"]}">{body}</div>'
                   f'<div class="fz-meta">{esc(who)} · {store.fmt_time(m["time"])}</div></div>')
    return f'<div class="fz-chat">{"".join(out)}</div>'


def legend():
    items = "".join(f'<span class="fz-leg"><i style="background:{c}"></i>{n}</span>'
                    for _, n, _, c in P.LABELS)
    return (f'<div class="fz-legend">{items}'
            '<span class="fz-leg"><i class="dash"></i>kurang yakin</span></div>')


def section(title, sub=None):
    s = f'<div class="fz-sec"><div class="fz-sec-t">{esc(title)}</div>'
    if sub:
        s += f'<div class="fz-sec-s">{esc(sub)}</div>'
    st.html(s + "</div>")


def footer():
    st.html(
        '<div class="fz-foot">Demo Capstone Dicoding · Tim DB15-I021 · '
        'Katalog, harga, dan pesanan di halaman ini adalah contoh untuk demo.</div>')
