"""
src/np_infer.py
Inferensi BiLSTM-CRF hanya dengan NumPy (tanpa PyTorch) untuk deploy yang ringan.
Bobot diekspor dari model PyTorch hasil training (export_numpy.py); hasilnya diverifikasi identik.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

PAD, UNK, NUM = "<PAD>", "<UNK>", "<NUM>"


def normalize_word(tok: str) -> str:
    """Harus SAMA dengan normalisasi saat training: lowercase; angka murni -> <NUM>."""
    t = tok.lower()
    return NUM if t.isdigit() else t


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _lstm_direction(x, w_ih, w_hh, b, reverse):
    """Satu arah LSTM (urutan gerbang PyTorch: input, forget, cell, output)."""
    T, H = x.shape[0], w_hh.shape[1]
    proj = x @ w_ih.T + b
    h, c = np.zeros(H), np.zeros(H)
    out = np.zeros((T, H))
    for t in (range(T - 1, -1, -1) if reverse else range(T)):
        g = proj[t] + w_hh @ h
        i, f, gg, o = g[:H], g[H:2 * H], g[2 * H:3 * H], g[3 * H:]
        c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(gg)
        h = _sigmoid(o) * np.tanh(c)
        out[t] = h
    return out


def _logsumexp(x, axis):
    m = x.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)


class NumpyNER:
    def __init__(self, path: str):
        d = np.load(path, allow_pickle=False)
        self.words = [str(w) for w in d["words"]]
        self.stoi = {w: i for i, w in enumerate(self.words)}
        self.unk = self.stoi[UNK]
        f = lambda k: d[k].astype(np.float64)
        self.emb = f("word_emb")
        self.w_ih_f, self.w_hh_f, self.b_f = f("w_ih_f"), f("w_hh_f"), f("b_f")
        self.w_ih_b, self.w_hh_b, self.b_b = f("w_ih_b"), f("w_hh_b"), f("b_b")
        self.fc_w, self.fc_b = f("fc_w"), f("fc_b")
        self.start, self.end, self.trans = f("crf_start"), f("crf_end"), f("crf_trans")

    def emissions(self, tokens: List[str]) -> np.ndarray:
        ids = [self.stoi.get(normalize_word(t), self.unk) for t in tokens]
        x = self.emb[ids]
        fwd = _lstm_direction(x, self.w_ih_f, self.w_hh_f, self.b_f, reverse=False)
        bwd = _lstm_direction(x, self.w_ih_b, self.w_hh_b, self.b_b, reverse=True)
        return np.concatenate([fwd, bwd], axis=1) @ self.fc_w.T + self.fc_b

    def _viterbi(self, em):
        T = em.shape[0]
        score = self.start + em[0]
        back = []
        for t in range(1, T):
            cand = score[:, None] + self.trans + em[t][None, :]
            back.append(cand.argmax(axis=0))
            score = cand.max(axis=0)
        score = score + self.end
        best = [int(score.argmax())]
        for bp in reversed(back):
            best.append(int(bp[best[-1]]))
        return best[::-1]

    def _path_logprob(self, em, path):
        s = self.start[path[0]] + em[0, path[0]]
        for t in range(1, len(path)):
            s += self.trans[path[t - 1], path[t]] + em[t, path[t]]
        s += self.end[path[-1]]
        alpha = self.start + em[0]
        for t in range(1, em.shape[0]):
            alpha = _logsumexp(alpha[:, None] + self.trans + em[t][None, :], axis=0)
        return s - _logsumexp(alpha + self.end, axis=0)

    def decode_with_conf(self, tokens: List[str]) -> Tuple[List[int], List[float], float]:
        """(id tag, confidence per token = softmax emission, confidence kalimat = P(jalur Viterbi))."""
        em = self.emissions(tokens)
        path = self._viterbi(em)
        e = np.exp(em - em.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1, keepdims=True)
        tok_conf = [float(probs[t, p]) for t, p in enumerate(path)]
        return path, tok_conf, float(np.exp(self._path_logprob(em, path)))