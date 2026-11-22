"""Jalankan:  python export_numpy.py [models/word_crf.pt]
Mengekspor bobot BiLSTM-CRF ke .npz, lalu membandingkan keluarannya dengan versi PyTorch."""
import json
import sys

import numpy as np
import torch

from src.model import load_checkpoint
from src.np_infer import NumpyNER
from src.preprocess import make_batch
from src.tokenizer import tokenize

src_path = sys.argv[1] if len(sys.argv) > 1 else "models/word_crf.pt"
out_path = src_path.replace(".pt", "_np.npz")

model, wv, cv = load_checkpoint(src_path, "cpu")
cfg = torch.load(src_path, map_location="cpu", weights_only=False)["config"]
assert not cfg["use_char"] and cfg["use_crf"], "Hanya model word + CRF (tanpa CharCNN) yang didukung"
assert "<DIM>" not in wv.itos, "Vocab memakai <DIM>: normalisasi di np_infer.py harus disesuaikan"

sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
np.savez_compressed(
    out_path, words=np.array(wv.itos), word_emb=sd["word_emb.weight"],
    w_ih_f=sd["lstm.weight_ih_l0"], w_hh_f=sd["lstm.weight_hh_l0"],
    b_f=sd["lstm.bias_ih_l0"] + sd["lstm.bias_hh_l0"],
    w_ih_b=sd["lstm.weight_ih_l0_reverse"], w_hh_b=sd["lstm.weight_hh_l0_reverse"],
    b_b=sd["lstm.bias_ih_l0_reverse"] + sd["lstm.bias_hh_l0_reverse"],
    fc_w=sd["fc.weight"], fc_b=sd["fc.bias"],
    crf_start=sd["crf.start_transitions"], crf_end=sd["crf.end_transitions"],
    crf_trans=sd["crf.transitions"],
)
print("Tersimpan:", out_path)

ner = NumpyNER(out_path)
sentences = [
    "halo kak, mau pesan sajadah travel 2 pcs nama Aisyah warna navy ukuran 70x140 butuh tanggal 20 november",
    'kak mau pesan hampers lebaran 10 set untuk ibu kartunya "Selamat Idul Fitri"',
    "min, sjadah bordir 2 pc nm Dewi wrn maroon tgl 5 des",
    "kk aku minta handuk custom nama Asya gitu kak. handuknya kecil aja 20x40cm warna biru dongker",
]
sentences += [json.loads(l)["text"] for l in open("data/processed/test.jsonl", encoding="utf-8")][:300]

same_tags, max_tok, max_seq = 0, 0.0, 0.0
for s in sentences:
    toks = tokenize(s)
    paths, tc, sc = model.decode_with_conf(make_batch([toks], wv, cv))
    p2, tc2, sc2 = ner.decode_with_conf(toks)
    same_tags += int(paths[0] == p2)
    max_tok = max(max_tok, max(abs(a - b) for a, b in zip(tc[0], tc2)))
    max_seq = max(max_seq, abs(sc[0] - sc2))

print(f"tag identik: {same_tags}/{len(sentences)}")
print(f"selisih maks confidence token: {max_tok:.2e} | kalimat: {max_seq:.2e}")
print("LOLOS" if same_tags == len(sentences) and max_tok < 1e-4 and max_seq < 1e-4 else "TIDAK LOLOS")