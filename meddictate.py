#!/usr/bin/env python3
"""MedDictate - local medical dictation using Google MedASR.

This file is the shared engine (model, language model, text cleanup, word fixes)
and the macOS menu-bar app. The Windows tray app is meddictate_win.py.

Tap the hotkey (Mac: Right Option, Windows: Right Ctrl) to start recording, tap again
to stop. The transcript is copied to the clipboard automatically and shown in a small
floating window with a Copy button. Audio never leaves the computer.

  python meddictate.py --selftest   transcribe Google's sample clip and report speed/mode
"""
import os
import sys
import re
import json
import math
import time
import heapq
import logging
import platform
import threading
from math import gcd
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import warnings
warnings.filterwarnings("ignore")

import numpy as np

APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = APP_DIR / "config.json"
FIXES_PATH = APP_DIR / "word_fixes.json"
LOG_PATH = APP_DIR / "meddictate.log"
LOCAL_MODEL_DIR = APP_DIR / "models" / "medasr"
MODEL_ID = "google/medasr"
SR = 16000


def resolve_model_source():
    """Return (model_path_or_id, is_local) preferring bundled/downloaded models/medasr."""
    if (LOCAL_MODEL_DIR / "config.json").is_file():
        return str(LOCAL_MODEL_DIR), True
    return MODEL_ID, False


def resolve_model_file(filename):
    """Return path to a model file from local models/medasr (or APP_DIR), else Hugging Face."""
    for base in (LOCAL_MODEL_DIR, APP_DIR):
        p = base / filename
        if p.is_file():
            return str(p)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(MODEL_ID, filename=filename)

DEFAULT_CONFIG = {
    "hotkey": "right_option",      # right_option | right_command | right_control | right_shift | fn
    "device": "auto",              # auto (cuda > mlx > mps > cpu) | cuda | mlx | mps | cpu
    "precision": "auto",           # auto (bf16 on GPU/Apple Silicon, fp32 on CPU) | fp32 | bf16 | fp16
    "use_onnx_cpu": True,          # CPU only: use cached lossless medasr_fp32.onnx when available
    "stream_while_recording": True,  # pre-encode completed 20s chunks in background while speaking
    "auto_copy": True,
    "show_window": True,
    "sounds": True,
    "chunk_length_s": 20,
    "stride_length_s": 2,
    "use_language_model": True,    # Google's 6-gram medical LM + beam search (~30% fewer word errors)
    "beam_width": "auto",          # auto: 32 on an NVIDIA GPU, 8 otherwise; or a number
    "remove_fillers": True,        # drop "uh", "um", "uhm", "hmm"
    "spoken_punctuation": False,   # also convert plain words like "comma" (off: avoids "postoperative period" -> ".")
    "max_minutes": 15,
    "log_transcripts": False,      # keep PHI out of the log file
}

# keyCode, device-specific modifier mask
HOTKEYS = {
    "right_option": (61, 0x40),
    "right_command": (54, 0x10),
    "right_control": (62, 0x2000),
    "right_shift": (60, 0x04),
    "fn": (63, 1 << 23),
}
HOTKEY_LABEL = {
    "right_option": "Right ⌥", "right_command": "Right ⌘", "right_control": "Right ⌃",
    "right_shift": "Right ⇧", "fn": "fn",
}

logging.basicConfig(
    filename=str(LOG_PATH), level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("meddictate")
for _noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

DEFAULT_FIXES = {
    "_comment": "Word fixes applied after every dictation. Left = what MedASR wrote, right = what you want. Case-insensitive, whole words/phrases.",
    "levothyroxin": "levothyroxine",
    "metformine": "metformin",
    "zempic": "Ozempic",
    "ozemic": "Ozempic",
    "ozempik": "Ozempic",
    "ozempic": "Ozempic",
    "lantus": "Lantus",
    "type one diabetes": "type 1 diabetes",
    "type two diabetes": "type 2 diabetes",
}

_fixes_cache = {"sig": None, "compiled": []}


def load_fixes():
    if not FIXES_PATH.exists():
        FIXES_PATH.write_text(json.dumps(DEFAULT_FIXES, indent=2))
    try:
        st = FIXES_PATH.stat()
        sig = (st.st_mtime_ns, st.st_size)
        if _fixes_cache["sig"] == sig:
            return _fixes_cache["compiled"]
        data = json.loads(FIXES_PATH.read_text())
    except Exception as e:  # noqa: BLE001
        log.warning("Bad word_fixes.json (%s)", e)
        return []
    compiled = [
        (re.compile(r"(?<!\w)" + re.escape(k) + r"(?!\w)", re.IGNORECASE), v)
        for k, v in data.items() if not k.startswith("_") and k.strip()
    ]
    _fixes_cache["sig"] = sig
    _fixes_cache["compiled"] = compiled
    return compiled


def apply_fixes(text, fixes):
    for pat, repl in fixes:
        text = pat.sub(repl, text)
    return text


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        try:
            cfg.update(json.loads(CONFIG_PATH.read_text()))
        except Exception as e:  # noqa: BLE001
            log.warning("Bad config.json (%s); using defaults", e)
    else:
        CONFIG_PATH.write_text(json.dumps(DEFAULT_CONFIG, indent=2))
    return cfg


# ---------------------------------------------------------------- text cleanup
PUNCT = {
    "period": ".", "full stop": ".", "dot": ".", "comma": ",", "colon": ":",
    "semicolon": ";", "semi colon": ";", "question mark": "?",
    "exclamation mark": "!", "exclamation point": "!", "hyphen": "-",
    "dash": " - ", "slash": "/", "open paren": "(", "open parenthesis": "(",
    "close paren": ")", "close parenthesis": ")", "left paren": "(",
    "right paren": ")", "new line": "\n", "next line": "\n", "newline": "\n",
    "new paragraph": "\n\n", "next paragraph": "\n\n", "paragraph": "\n\n",
    "percent": "%", "quote": '"', "unquote": '"', "end quote": '"',
}
SPOKEN_RE = re.compile(
    r"\b(" + "|".join(sorted((re.escape(k) for k in PUNCT), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

FILLER_RE = re.compile(r"(?<!\w)(?:u+h+m*|u+m+|h+m+|m{2,}|e+r+m+)(?!\w)[,.]?", re.IGNORECASE)
_SPECIAL_RE = re.compile(r"</?s>|<pad>|<unk>|<extra_id_\d+>|<epsilon>")
_BRACE_RE = re.compile(r"\{([^}]*)\}")
_SECTION_RE = re.compile(r"\s*\[([A-Za-z][A-Za-z0-9 /&-]*)\]\s*:?\s*")
_WS_RE = re.compile(r"[ \t]+")
_NL_WS_RE = re.compile(r" *\n *")
_SPACE_BEFORE_PUNCT_RE = re.compile(r" +([.,:;?!%)])")
_OPEN_PAREN_RE = re.compile(r"\( +")
_SPACE_AFTER_PUNCT_RE = re.compile(r"([.,:;?!])(?=[^\s\d.,:;?!)\"])")
_DUP_PUNCT_RE = re.compile(r"([.,:;?!])\1+")
_ORPHAN_COMMA_RE = re.compile(r"([.?!:;])\s*[,;]+")
_COMMA_BEFORE_END_RE = re.compile(r",\s*([.?!])")
_LEAD_PUNCT_RE = re.compile(r"^[\s,;:.]+")
_CAP_RE = re.compile(r"(^|[.?!]\s+|\n\s*)([a-z])")


def _brace_repl(m):
    key = m.group(1).strip().lower().replace("_", " ")
    return f" {PUNCT[key]} " if key in PUNCT else f" {m.group(1)} "


def _section_repl(m):
    return f"\n\n{m.group(1).strip().upper()}: "


def _spoken_repl(m):
    return f" {PUNCT[m.group(1).lower()]} "


def _cap_repl(m):
    return m.group(1) + m.group(2).upper()


def postprocess(text, spoken_punctuation=False, remove_fillers=True):
    t = _SPECIAL_RE.sub(" ", text)
    if remove_fillers:
        t = FILLER_RE.sub(" ", t)
    t = _BRACE_RE.sub(_brace_repl, t)
    # section headers like "[FINDINGS] :" -> new paragraph "FINDINGS:"
    t = _SECTION_RE.sub(_section_repl, t)
    if spoken_punctuation:
        t = SPOKEN_RE.sub(_spoken_repl, t)
    # whitespace (keep newlines)
    t = _WS_RE.sub(" ", t)
    t = _NL_WS_RE.sub("\n", t)
    t = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", t)
    t = _OPEN_PAREN_RE.sub("(", t)
    t = _SPACE_AFTER_PUNCT_RE.sub(r"\1 ", t)
    t = _DUP_PUNCT_RE.sub(r"\1", t)
    t = _ORPHAN_COMMA_RE.sub(r"\1", t)      # orphan comma left by a removed filler
    t = _COMMA_BEFORE_END_RE.sub(r"\1", t)
    t = _LEAD_PUNCT_RE.sub("", t.strip())
    # capitalise sentence starts
    return _CAP_RE.sub(_cap_repl, t)


# ---------------------------------------------------------------- audio
class Recorder:
    def __init__(self):
        import sounddevice as sd
        self.sd = sd
        self.stream = None
        self.frames = []
        self.rate = SR
        self.started = 0.0
        self._on_chunk = None

    def open_rate(self):
        try:
            self.rate = int(self.sd.query_devices(kind="input")["default_samplerate"])
        except Exception:  # noqa: BLE001
            self.rate = 48000
        return self.rate

    def start(self, on_chunk=None):
        self.frames = []
        self._on_chunk = on_chunk
        self.open_rate()
        self.stream = self.sd.InputStream(
            samplerate=self.rate, channels=1, dtype="float32", callback=self._cb)
        self.stream.start()
        self.started = time.time()

    def _cb(self, indata, frames, t, status):  # noqa: ARG002
        chunk = indata[:, 0].copy()
        cb = self._on_chunk
        if cb is not None:
            cb(chunk)
        else:
            self.frames.append(chunk)

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self._on_chunk = None
        if not self.frames:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(self.frames)
        self.frames = []
        return resample(audio, self.rate, SR)

    def stop_raw(self):
        """Stop capture immediately without blocking the UI thread on resampling."""
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self._on_chunk = None
        frames, self.frames = self.frames, []
        return frames, self.rate


_resample_poly = None


def resample(audio, src, dst):
    if src == dst or audio.size == 0:
        return np.asarray(audio, dtype=np.float32)
    global _resample_poly
    if _resample_poly is None:
        from scipy.signal import resample_poly
        _resample_poly = resample_poly
    g = gcd(src, dst)
    return _resample_poly(audio, dst // g, src // g).astype(np.float32, copy=False)


# ---------------------------------------------------------------- model
_LOG10_TO_LN = 1.0 / math.log10(math.e)  # 2.302585092994046


def _log_sum_exp(a: float, b: float) -> float:
    return (a + math.log1p(math.exp(b - a))) if a > b else (b + math.log1p(math.exp(a - b)))


def _fuse_conv_bn_inplace(model):
    """Mathematically fold BatchNorm1d into preceding depthwise Conv1d (zero accuracy loss)."""
    import torch
    import torch.nn as nn

    fused = 0
    for m in model.modules():
        if hasattr(m, "depthwise_conv") and hasattr(m, "norm") and isinstance(m.norm, nn.BatchNorm1d):
            conv = m.depthwise_conv
            bn = m.norm
            with torch.no_grad():
                w = conv.weight
                b = conv.bias if conv.bias is not None else torch.zeros(
                    w.size(0), device=w.device, dtype=w.dtype)
                scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                conv.weight.copy_(w * scale.view(-1, 1, 1))
                new_b = (b - bn.running_mean) * scale + bn.bias
                if conv.bias is None:
                    conv.bias = nn.Parameter(new_b)
                else:
                    conv.bias.copy_(new_b)
                m.norm = nn.Identity()
                fused += 1
    return fused


class FastCTCDecoder:
    """Lossless CTC prefix beam search with direct KenLM scoring.

    Mathematically equivalent to pyctcdecode's beam search (alpha=0.5, beta=1.5,
    unk_score_offset=-10.0, score_boundary=True, beam_prune_logp=-10.0,
    token_min_logp=-5.0), but 7-8x faster by eliminating per-frame dataclass
    allocations, unused frame-timestamp copying, and redundant consecutive
    blank-only frames.
    """

    def __init__(self, tokenizer, kenlm_path, alpha=0.5, beta=1.5,
                 unk_offset=-10.0, score_boundary=True):
        import kenlm

        self._kenlm = kenlm
        self.km = kenlm.Model(kenlm_path)
        self.alpha_ln = alpha * _LOG10_TO_LN
        self.beta = beta
        self.unk_offset = unk_offset
        self.score_boundary = score_boundary

        vocab = [None] * tokenizer.vocab_size
        for k, v in tokenizer.vocab.items():
            if v < tokenizer.vocab_size:
                vocab[v] = k
        vocab[0] = ""  # CTC blank
        for i in range(1, len(vocab)):
            piece = vocab[i]
            if not piece.startswith("<") and not piece.endswith(">"):
                piece = "\u2581" + piece.replace("\u2581", "#")
            vocab[i] = piece

        # Pre-parse token kinds: 0=blank, 1=bpe_start, 2=bpe_both, 4=normal
        bpe = "\u2581"
        n = len(vocab)
        self.tok_kind = [0] * n
        self.tok_clean = [""] * n
        self.tok_raw = vocab
        for i, ch in enumerate(vocab):
            if ch == "":
                self.tok_kind[i] = 0
            elif ch[0] == bpe:
                if len(ch) > 1 and ch[-1] == bpe:
                    self.tok_kind[i] = 2
                    self.tok_clean[i] = ch[1:-1]
                elif ch == bpe:
                    self.tok_kind[i] = 2
                    self.tok_clean[i] = ""
                else:
                    self.tok_kind[i] = 1
                    self.tok_clean[i] = ch[1:]
            else:
                self.tok_kind[i] = 4
                self.tok_clean[i] = ch

    def decode(self, logits: np.ndarray, beam_width: int = 32,
               beam_prune_logp: float = -10.0, token_min_logp: float = -5.0) -> str:
        if logits.shape[0] == 0:
            return ""
        m = np.max(logits, axis=-1, keepdims=True)
        shifted = logits - m
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))

        argmax_idx = np.argmax(log_probs, axis=-1)
        above_mask = log_probs >= token_min_logp
        n_frames = log_probs.shape[0]

        km = self.km
        base_score = km.BaseScore
        km_contains = km.__contains__
        state_cls = self._kenlm.State
        alpha_ln = self.alpha_ln
        beta = self.beta
        unk_offset = self.unk_offset
        score_boundary = self.score_boundary
        tok_kind = self.tok_kind
        tok_clean = self.tok_clean
        tok_raw = self.tok_raw

        start_state = state_cls()
        if score_boundary:
            km.BeginSentenceWrite(start_state)
        else:
            km.NullContextWrite(start_state)

        cached_lm = {("", False): (0.0, start_state)}
        cached_partial = {}
        # Beam tuple: (text, next_word, partial_word, last_char, logit_score)
        beams = [("", "", "", None, 0.0)]
        all_last_blank = False
        force_next_break = False

        for t in range(n_frames):
            row = log_probs[t]
            max_i = int(argmax_idx[t])
            idxs = np.flatnonzero(above_mask[t])
            if idxs.size == 0:
                idx_list = (max_i,)
            elif idxs.size == 1:
                i0 = int(idxs[0])
                idx_list = (i0,) if i0 == max_i else (i0, max_i)
            else:
                idx_list = idxs.tolist()
                if not above_mask[t, max_i]:
                    idx_list.append(max_i)

            # Consecutive blank-only frames shift every beam by the same constant -> exact no-op
            if len(idx_list) == 1 and idx_list[0] == 0:
                if all_last_blank:
                    continue
                p_blank = float(row[0])
                merged = {}
                for text, nw, pw, _lc, ls in beams:
                    key = (text, nw, pw, "")
                    ns = ls + p_blank
                    prev = merged.get(key)
                    merged[key] = ns if prev is None else _log_sum_exp(prev, ns)
                if len(merged) == len(beams):
                    beams = [(k[0], k[1], k[2], "", s) for k, s in merged.items()]
                    all_last_blank = True
                    continue
                new_beams = merged
            else:
                all_last_blank = False
                new_beams = {}
                for idx_c in idx_list:
                    p_char = float(row[idx_c])
                    kind = tok_kind[idx_c]
                    raw_c = tok_raw[idx_c]
                    clean_c = tok_clean[idx_c]
                    for text, nw, pw, lc, ls in beams:
                        ns = ls + p_char
                        if kind == 0 or lc == raw_c:
                            key = (text, nw, pw, raw_c)
                        elif kind == 1 or kind == 2 or force_next_break:
                            force_next_break = (kind == 2)
                            key = (text, pw, clean_c, raw_c)
                        else:
                            key = (text, nw, pw + raw_c, raw_c)
                        prev = new_beams.get(key)
                        new_beams[key] = ns if prev is None else _log_sum_exp(prev, ns)

            scored = []
            max_lm = -1e30
            for (text, nw, pw, lc), ls in new_beams.items():
                new_text = (f"{text} {nw}" if text else nw) if nw else text
                ck = (new_text, False)
                entry = cached_lm.get(ck)
                if entry is None:
                    prev_lm, st = cached_lm[(text, False)]
                    end_st = state_cls()
                    sc = base_score(st, nw, end_st)
                    if not km_contains(nw):
                        sc += unk_offset
                    raw_lm = prev_lm + alpha_ln * sc + beta
                    cached_lm[ck] = (raw_lm, end_st)
                else:
                    raw_lm = entry[0]
                tot = ls + raw_lm
                if pw:
                    ps = cached_partial.get(pw)
                    if ps is None:
                        plen = len(pw)
                        ps = unk_offset * (plen / 6.0) if plen > 6 else unk_offset
                        cached_partial[pw] = ps
                    tot += ps
                if tot > max_lm:
                    max_lm = tot
                scored.append((tot, new_text, pw, lc, ls))

            cutoff = max_lm + beam_prune_logp
            scored = [b for b in scored if b[0] >= cutoff]
            if len(scored) > beam_width:
                scored = heapq.nlargest(beam_width, scored, key=lambda x: x[0])
            beams = [(b[1], "", b[2], b[3], b[4]) for b in scored]

        # Finalize (EOS)
        final_dict = {}
        for text, _, pw, _, ls in beams:
            key = (text, pw)
            prev = final_dict.get(key)
            final_dict[key] = ls if prev is None else _log_sum_exp(prev, ls)

        best_score = -1e30
        best_text = ""
        for (text, nw), ls in final_dict.items():
            new_text = (f"{text} {nw}" if text else nw) if nw else text
            ck = (new_text, True)
            entry = cached_lm.get(ck)
            if entry is None:
                prev_lm, st = cached_lm[(text, False)]
                end_st = state_cls()
                sc = base_score(st, nw, end_st)
                if not km_contains(nw):
                    sc += unk_offset
                if score_boundary:
                    eos_st = state_cls()
                    sc += base_score(end_st, "</s>", eos_st)
                raw_lm = prev_lm + alpha_ln * sc + beta
                cached_lm[ck] = (raw_lm, end_st)
            else:
                raw_lm = entry[0]
            tot = ls + raw_lm
            if tot > best_score:
                best_score = tot
                best_text = new_text

        return best_text.replace(" ", "").replace("#", " ").replace("</s>", "").strip()


class StreamingSession:
    """Pre-encodes completed 20s chunks on a background thread while recording.

    Produces the exact same chunk boundaries and logits as offline chunking, so
    accuracy is 100% identical while post-stop latency only pays for the final
    tail chunk (<= 20s) + fast CTC decoding.
    """

    def __init__(self, transcriber, sample_rate, initial_frames=None, enabled=True):
        self.tr = transcriber
        self.rate = int(sample_rate)
        self.enabled = bool(enabled)
        self._lock = threading.Lock()
        self._chunks = []
        self._base_sample = 0      # raw sample index of _chunks[0][0]
        self._total_samples = 0    # total raw samples appended so far
        self._encoded = []         # list of (trimmed_logits) for completed chunks
        self._next_chunk_idx = 0
        self._stopped = False
        self._cancelled = False
        self._error = None
        self._wake = threading.Event()

        chunk_len_16k, stride_16k, step_16k = transcriber._chunk_geometry()
        self._chunk_len_16k = chunk_len_16k
        self._stride_16k = stride_16k
        self._step_16k = step_16k
        self._scale = self.rate / SR
        # Wait 0.1s past chunk end so the subsequent tail always exceeds stride_left
        self._margin_raw = max(1, int(0.1 * self.rate))

        if initial_frames:
            for f in initial_frames:
                if f.size:
                    self._chunks.append(f)
                    self._total_samples += f.size

        self._worker = None
        if self.enabled:
            self._worker = threading.Thread(target=self._run, daemon=True)
            self._worker.start()

    @property
    def duration_s(self):
        return self._total_samples / self.rate if self.rate else 0.0

    def feed(self, chunk):
        """Called from the audio capture callback: O(1), non-blocking."""
        if chunk.size == 0:
            return
        with self._lock:
            if self._stopped or self._cancelled:
                return
            self._chunks.append(chunk)
            self._total_samples += chunk.size
            if self.enabled:
                next_end_16k = self._next_chunk_idx * self._step_16k + self._chunk_len_16k
                if self._total_samples >= int(round(next_end_16k * self._scale)) + self._margin_raw:
                    self._wake.set()

    def _slice_raw_locked(self, start_raw, end_raw):
        """Extract raw samples [start_raw, end_raw) from buffered chunks (caller holds _lock)."""
        need_start = max(start_raw, self._base_sample)
        need_end = min(end_raw, self._total_samples)
        if need_end <= need_start:
            return np.zeros(0, dtype=np.float32)
        parts = []
        cursor = self._base_sample
        for arr in self._chunks:
            arr_end = cursor + arr.size
            if arr_end > need_start and cursor < need_end:
                s = max(0, need_start - cursor)
                e = min(arr.size, need_end - cursor)
                parts.append(arr[s:e])
            cursor = arr_end
            if cursor >= need_end:
                break
        return np.concatenate(parts) if len(parts) > 1 else (parts[0] if parts else np.zeros(0, dtype=np.float32))

    def _drop_before_locked(self, keep_from_raw):
        """Discard raw chunks strictly before keep_from_raw to keep memory flat on long notes."""
        while self._chunks and self._base_sample + self._chunks[0].size <= keep_from_raw:
            self._base_sample += self._chunks.pop(0).size

    def _run(self):
        try:
            while True:
                self._wake.wait(timeout=0.5)
                self._wake.clear()
                while True:
                    with self._lock:
                        if self._cancelled:
                            return
                        idx = self._next_chunk_idx
                        start_16k = idx * self._step_16k
                        end_16k = start_16k + self._chunk_len_16k
                        start_raw = int(round(start_16k * self._scale))
                        end_raw = int(round(end_16k * self._scale))
                        if self._total_samples < end_raw + self._margin_raw:
                            if self._stopped:
                                return
                            break
                        raw_slice = self._slice_raw_locked(start_raw, end_raw)
                        self._next_chunk_idx = idx + 1
                        next_start_raw = int(round((idx + 1) * self._step_16k * self._scale))
                        self._drop_before_locked(next_start_raw)
                    chunk_16k = resample(raw_slice, self.rate, SR)
                    left_s = 0 if idx == 0 else self._stride_16k
                    logits = self.tr.encode_chunk(chunk_16k, left_s, self._stride_16k)
                    self._encoded.append(logits)
        except Exception as e:  # noqa: BLE001
            self._error = e
            log.exception("background streaming chunk failed")

    def cancel(self):
        with self._lock:
            self._cancelled = True
            self._stopped = True
            self._chunks.clear()
        self._wake.set()

    def finish(self):
        """Stop waiting for new audio, encode only the remaining tail, and decode."""
        with self._lock:
            self._stopped = True
            total_samples = self._total_samples
        self._wake.set()
        if self._worker is not None:
            self._worker.join()
        if self._error is not None:
            raise self._error

        dur_s = total_samples / self.rate if self.rate else 0.0
        if not self.enabled or not self._encoded:
            with self._lock:
                raw_all = self._slice_raw_locked(0, total_samples)
                self._chunks.clear()
            audio_16k = resample(raw_all, self.rate, SR)
            return self.tr.transcribe(audio_16k), dur_s

        # Encode any remaining tail chunk(s) starting at _next_chunk_idx
        pieces = list(self._encoded)
        idx = self._next_chunk_idx
        while True:
            start_16k = idx * self._step_16k
            end_16k = start_16k + self._chunk_len_16k
            start_raw = int(round(start_16k * self._scale))
            if start_raw >= total_samples:
                break
            end_raw = min(int(round(end_16k * self._scale)), total_samples)
            is_last = end_raw >= total_samples
            with self._lock:
                raw_slice = self._slice_raw_locked(start_raw, end_raw)
            chunk_16k = resample(raw_slice, self.rate, SR)
            left_s = 0 if idx == 0 else self._stride_16k
            right_s = 0 if is_last else self._stride_16k
            if chunk_16k.size > left_s:
                pieces.append(self.tr.encode_chunk(chunk_16k, left_s, right_s))
            if is_last:
                break
            idx += 1

        with self._lock:
            self._chunks.clear()
        if not pieces:
            return "", dur_s
        full_logits = np.concatenate(pieces, axis=0)
        return self.tr.decode_logits(full_logits), dur_s


class Transcriber:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model = None
        self.mlx_model = None
        self.ort_sess = None
        self.fe = None
        self.tokenizer = None
        self.decoder = None
        self.device = "cpu"
        self.dtype = None
        self.precision_label = "fp32"
        self.align_to = 640
        self.lock = threading.Lock()
        self.lm = False

    def _chunk_geometry(self):
        chunk_s = self.cfg.get("chunk_length_s", 20)
        stride_s = self.cfg.get("stride_length_s", 2)
        a = self.align_to
        chunk_len = int(round(chunk_s * SR / a) * a)
        stride_n = int(round(stride_s * SR / a) * a)
        step = max(a, chunk_len - 2 * stride_n)
        return chunk_len, stride_n, step

    def _beam_width(self):
        bw = self.cfg.get("beam_width", "auto")
        if bw == "auto":
            return 32 if self.device in ("cuda", "mlx") else 8
        return int(bw)

    @staticmethod
    def _pick_torch_dtype(torch, dev, pref):
        if pref == "fp32":
            return torch.float32, "fp32"
        if pref == "bf16":
            return torch.bfloat16, "bf16"
        if pref == "fp16":
            return torch.float16, "fp16"
        # auto: MedASR was trained on TPU BF16; pure FP16 overflows the subsampler on real speech.
        # Use BF16 on CUDA/MPS hardware that supports it, otherwise lossless FP32.
        if dev == "cuda":
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16, "bf16"
            return torch.float32, "fp32"
        if dev == "mps":
            return torch.bfloat16, "bf16"
        return torch.float32, "fp32"

    @staticmethod
    def _warmup_audio():
        # Realistic speech-level signal catches precision overflow (zeros alone can hide it)
        t = np.arange(SR * 2, dtype=np.float32) / SR
        return (0.15 * np.sin(2.0 * math.pi * 220.0 * t)
                + 0.10 * np.sin(2.0 * math.pi * 880.0 * t)).astype(np.float32)

    def _load_onnx_cpu(self):
        """Optional lossless FP32 ONNX Runtime accelerator on CPU when a cached model exists."""
        onnx_path = None
        for cand in (LOCAL_MODEL_DIR / "medasr_fp32.onnx", APP_DIR / "medasr_fp32.onnx"):
            if cand.is_file():
                onnx_path = cand
                break
        if onnx_path is None:
            return None
        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = 0  # auto-select physical cores (avoids HT oversubscription)
            opts.inter_op_num_threads = 1
            return ort.InferenceSession(str(onnx_path), sess_options=opts,
                                        providers=["CPUExecutionProvider"])
        except Exception as e:  # noqa: BLE001
            log.warning("ONNX Runtime CPU skipped: %s", e)
            return None

    def load(self):
        import transformers

        # Pre-import scipy resampler off the UI thread so the first dictation never stalls
        try:
            global _resample_poly
            if _resample_poly is None:
                from scipy.signal import resample_poly
                _resample_poly = resample_poly
        except Exception:  # noqa: BLE001
            pass

        model_src, is_local = resolve_model_source()
        fe = transformers.LasrFeatureExtractor.from_pretrained(model_src, local_files_only=is_local)
        tokenizer = transformers.AutoTokenizer.from_pretrained(model_src, local_files_only=is_local)

        # Load optional 6-gram KenLM decoder once
        decoder = None
        use_lm = False
        if self.cfg.get("use_language_model", True):
            try:
                lm_path = resolve_model_file("lm_6.kenlm")
                decoder = FastCTCDecoder(tokenizer, lm_path)
                use_lm = True
            except Exception as e:  # noqa: BLE001
                log.warning("KenLM unavailable (%s); falling back to greedy decoding", e)

        want = str(self.cfg.get("device", "auto")).lower()
        is_apple_silicon = (sys.platform == "darwin" and platform.machine() == "arm64")
        if want == "auto":
            order = ["mlx", "mps", "cpu"] if is_apple_silicon else ["cuda", "mps", "cpu"]
        elif want == "mlx":
            order = ["mlx", "mps", "cpu"] if is_apple_silicon else ["mlx", "cpu"]
        else:
            order = [want, "cpu"] if want != "cpu" else ["cpu"]

        pref_prec = str(self.cfg.get("precision", "auto")).lower()
        warm_audio = self._warmup_audio()
        torch_mod = None
        last_err = None

        for dev in order:
            # ---- Native Apple Silicon MLX backend (no PyTorch import needed)
            if dev == "mlx":
                mlx_precs = ["bf16", "fp32"] if pref_prec == "auto" else (
                    [pref_prec, "fp32"] if pref_prec != "fp32" else ["fp32"]
                )
                for try_label in mlx_precs:
                    try:
                        t0 = time.time()
                        from medasr_mlx import MedASRMLX

                        mlx_model = MedASRMLX.from_pretrained(model_src, precision=try_label)
                        self.fe = fe
                        self.tokenizer = tokenizer
                        self.decoder = decoder
                        self.lm = use_lm
                        self.device = "mlx"
                        self.dtype = None
                        self.precision_label = try_label
                        self.model = None
                        self.ort_sess = None
                        self.mlx_model = mlx_model
                        self.align_to = getattr(fe, "hop_length", 160) * (mlx_model.subsampling_stride ** 2)

                        warm = self.encode_chunk(warm_audio, 0, 0)
                        if not np.isfinite(warm).all():
                            raise RuntimeError(f"Non-finite logits with MLX {try_label}")
                        self.decode_logits(warm)
                        log.info("MedASR loaded on mlx (%s, %s) in %.1fs", try_label,
                                 "language model" if use_lm else "greedy", time.time() - t0)
                        return
                    except Exception as e:  # noqa: BLE001
                        last_err = e
                        self.mlx_model = None
                        log.warning("Could not load on mlx (%s): %s", try_label, e)
                continue

            # ---- CPU lossless ONNX Runtime path (also avoids loading PyTorch weights when cached)
            if dev == "cpu" and self.cfg.get("use_onnx_cpu", True):
                sess = self._load_onnx_cpu()
                if sess is not None:
                    try:
                        t0 = time.time()
                        self.fe = fe
                        self.tokenizer = tokenizer
                        self.decoder = decoder
                        self.lm = use_lm
                        self.device = "cpu"
                        self.dtype = None
                        self.precision_label = "onnx-fp32"
                        self.model = None
                        self.mlx_model = None
                        self.ort_sess = sess
                        self.align_to = getattr(fe, "hop_length", 160) * 4

                        warm = self.encode_chunk(warm_audio, 0, 0)
                        if not np.isfinite(warm).all():
                            raise RuntimeError("Non-finite logits from ONNX Runtime")
                        self.decode_logits(warm)
                        log.info("MedASR loaded on cpu (ONNX FP32, %s) in %.1fs",
                                 "language model" if use_lm else "greedy", time.time() - t0)
                        return
                    except Exception as e:  # noqa: BLE001
                        last_err = e
                        self.ort_sess = None
                        log.warning("ONNX Runtime CPU failed (%s); falling back to PyTorch CPU", e)

            # ---- PyTorch path (CUDA / MPS / CPU)
            if torch_mod is None:
                import torch as torch_mod
            if dev == "mps" and not torch_mod.backends.mps.is_available():
                continue
            if dev == "cuda" and not torch_mod.cuda.is_available():
                continue

            dt, dt_label = self._pick_torch_dtype(torch_mod, dev, pref_prec)
            dtypes_to_try = [(dt, dt_label)]
            if dt != torch_mod.float32:
                dtypes_to_try.append((torch_mod.float32, "fp32"))

            for try_dtype, try_label in dtypes_to_try:
                try:
                    t0 = time.time()
                    self.fe = fe
                    self.tokenizer = tokenizer
                    self.decoder = decoder
                    self.lm = use_lm
                    self.device = dev
                    self.dtype = try_dtype
                    self.precision_label = try_label
                    self.mlx_model = None
                    self.ort_sess = None

                    model = transformers.AutoModelForCTC.from_pretrained(model_src, local_files_only=is_local)
                    model.eval()
                    _fuse_conv_bn_inplace(model)
                    model.to(device=dev, dtype=try_dtype)
                    self.model = model
                    enc_cfg = getattr(model.config, "encoder_config", model.config)
                    sub_stride = getattr(enc_cfg, "subsampling_conv_stride", 2)
                    self.align_to = getattr(fe, "hop_length", 160) * (sub_stride ** 2)

                    # Warmup + numerical sanity check (falls back to fp32 if half precision overflows)
                    warm = self.encode_chunk(warm_audio, 0, 0)
                    if not np.isfinite(warm).all():
                        raise RuntimeError(f"Non-finite logits with {try_label} on {dev}")
                    self.decode_logits(warm)
                    log.info("MedASR loaded on %s (%s, %s) in %.1fs", dev, try_label,
                             "language model" if use_lm else "greedy", time.time() - t0)
                    return
                except Exception as e:  # noqa: BLE001
                    last_err = e
                    self.model = None
                    log.warning("Could not load on %s (%s): %s", dev, try_label, e)
        raise RuntimeError(f"Could not load MedASR: {last_err}")

    @property
    def mode(self):
        prec = f" {self.precision_label.upper()}" if self.precision_label != "fp32" else ""
        return f"{self.device.upper()}{prec}{' + LM' if self.lm else ''}"

    def _feature_tensor_type(self):
        return "np" if (self.mlx_model is not None or self.ort_sess is not None) else "pt"

    def _forward_features(self, input_features):
        """Run encoder on a batch [B, T_mel, 128] and return float32 numpy logits."""
        if self.mlx_model is not None:
            x_np = input_features.numpy() if hasattr(input_features, "numpy") else input_features
            return self.mlx_model.forward_numpy(x_np)
        if self.ort_sess is not None:
            x_np = input_features.numpy() if hasattr(input_features, "numpy") else input_features
            return self.ort_sess.run(None, {"input_features": x_np})[0]
        import torch
        x = input_features.to(device=self.device, dtype=self.dtype)
        with torch.inference_mode():
            logits = self.model(input_features=x).logits
        return logits.float().cpu().numpy()

    def _trim_logits(self, logits_2d, chunk_samples, left_s, right_s):
        ratio = 1.0 / self.align_to
        token_n = int(round(chunk_samples * ratio))
        left_n = int(round(left_s / chunk_samples * token_n)) if chunk_samples else 0
        right_n = int(round(right_s / chunk_samples * token_n)) if chunk_samples else 0
        end_n = max(left_n, token_n - right_n)
        return logits_2d[left_n:end_n]

    def encode_chunk(self, audio_16k, left_s=0, right_s=0):
        """Encode a single 16 kHz audio chunk and trim its overlap margins."""
        if audio_16k.size == 0:
            return np.zeros((0, 512), dtype=np.float32)
        feats = self.fe(audio_16k, sampling_rate=SR, return_tensors=self._feature_tensor_type())
        with self.lock:
            logits = self._forward_features(feats["input_features"])[0]
        return self._trim_logits(logits, audio_16k.size, left_s, right_s)

    def decode_logits(self, logits):
        if logits.shape[0] == 0:
            return ""
        if self.lm and self.decoder is not None:
            return self.decoder.decode(logits, beam_width=self._beam_width())
        ids = np.argmax(logits, axis=-1)
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def new_stream(self, sample_rate, initial_frames=None):
        """Create a StreamingSession that pre-encodes chunks while recording."""
        return StreamingSession(
            self, sample_rate, initial_frames=initial_frames,
            enabled=bool(self.cfg.get("stream_while_recording", True)),
        )

    def transcribe(self, audio):
        if audio.size == 0:
            return ""
        chunk_len, stride_n, step = self._chunk_geometry()
        n = audio.size
        # Collect chunk specs: (start, end, left_s, right_s)
        specs = []
        pos = 0
        while pos < n:
            end = min(pos + chunk_len, n)
            is_last = end >= n
            left_s = 0 if pos == 0 else stride_n
            right_s = 0 if is_last else stride_n
            if end - pos > left_s:
                specs.append((pos, end, left_s, right_s))
            if is_last:
                break
            pos += step

        if not specs:
            return ""

        pieces = []
        # On GPU/Apple Silicon, batch equal-length full chunks in a single forward pass (zero padding)
        if self.device in ("cuda", "mps", "mlx") and len(specs) > 1:
            full_specs = [sp for sp in specs if (sp[1] - sp[0]) == chunk_len]
            tail_specs = [sp for sp in specs if (sp[1] - sp[0]) != chunk_len]
            if len(full_specs) > 1:
                batch_audio = [audio[s:e] for s, e, _, _ in full_specs]
                feats = self.fe(batch_audio, sampling_rate=SR, return_tensors=self._feature_tensor_type())
                with self.lock:
                    batch_logits = self._forward_features(feats["input_features"])
                for idx, (s, e, ls, rs) in enumerate(full_specs):
                    pieces.append(self._trim_logits(batch_logits[idx], e - s, ls, rs))
                for s, e, ls, rs in tail_specs:
                    pieces.append(self.encode_chunk(audio[s:e], ls, rs))
            else:
                for s, e, ls, rs in specs:
                    pieces.append(self.encode_chunk(audio[s:e], ls, rs))
        else:
            for s, e, ls, rs in specs:
                pieces.append(self.encode_chunk(audio[s:e], ls, rs))

        full_logits = np.concatenate(pieces, axis=0) if len(pieces) > 1 else pieces[0]
        return self.decode_logits(full_logits)


# ---------------------------------------------------------------- self-test (no GUI)
def selftest():
    cfg = load_config()
    from scipy.io import wavfile

    print("Loading MedASR...", flush=True)
    tr = Transcriber(cfg)
    tr.load()
    print(f"Loaded: {tr.mode}", flush=True)
    path = resolve_model_file("test_audio.wav")
    rate, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    audio = data.astype(np.float32)
    if data.dtype == np.int16:
        audio /= 32768.0
    audio = resample(audio, rate, SR)
    t0 = time.time()
    raw = tr.transcribe(audio)
    dt = time.time() - t0
    out = (f"mode={tr.mode}\naudio_seconds={len(audio)/SR:.1f}\n"
           f"transcribe_seconds={dt:.2f}\n\nRAW:\n{raw}\n\nCLEANED:\n"
           f"{apply_fixes(postprocess(raw, cfg['spoken_punctuation'], cfg['remove_fillers']), load_fixes())}\n")
    (APP_DIR / "selftest.txt").write_text(out)
    print(out)
    print("SELFTEST OK")


# ---------------------------------------------------------------- GUI
def run_app():
    import objc
    import rumps
    from AppKit import (
        NSApplication, NSPanel, NSScrollView, NSTextView, NSButton, NSTextField,
        NSMakeRect, NSBackingStoreBuffered, NSPasteboard, NSPasteboardTypeString,
        NSEvent, NSFont, NSFloatingWindowLevel, NSSound, NSScreen,
    )
    from Foundation import NSObject
    from PyObjCTools import AppHelper

    TITLED, CLOSABLE, RESIZABLE = 1 << 0, 1 << 1, 1 << 3
    UTILITY, NONACTIVATING = 1 << 4, 1 << 7
    MASK_FLAGS, MASK_KEYDOWN = 1 << 12, 1 << 10
    W_SIZABLE, H_SIZABLE, MIN_X_MARGIN, MAX_Y_MARGIN = 2, 16, 1, 32

    cfg = load_config()
    hk_code, hk_mask = HOTKEYS.get(cfg["hotkey"], HOTKEYS["right_option"])
    hk_label = HOTKEY_LABEL.get(cfg["hotkey"], "Right ⌥")

    def set_clipboard(text):
        pb = NSPasteboard.generalPasteboard()
        pb.clearContents()
        pb.setString_forType_(text, NSPasteboardTypeString)

    def play(name):
        if cfg["sounds"]:
            s = NSSound.soundNamed_(name)
            if s:
                s.play()

    class Panel(NSObject):
        def initWithApp_(self, app):
            self = objc.super(Panel, self).init()
            if self is None:
                return None
            self.app = app
            style = TITLED | CLOSABLE | RESIZABLE | UTILITY | NONACTIVATING
            p = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
                NSMakeRect(0, 0, 480, 260), style, NSBackingStoreBuffered, False)
            p.setTitle_("MedDictate")
            p.setLevel_(NSFloatingWindowLevel)
            p.setFloatingPanel_(True)
            p.setHidesOnDeactivate_(False)
            p.setReleasedWhenClosed_(False)
            p.setBecomesKeyOnlyIfNeeded_(True)
            cv = p.contentView()

            scroll = NSScrollView.alloc().initWithFrame_(NSMakeRect(12, 52, 456, 196))
            scroll.setHasVerticalScroller_(True)
            scroll.setAutoresizingMask_(W_SIZABLE | H_SIZABLE)
            tv = NSTextView.alloc().initWithFrame_(NSMakeRect(0, 0, 456, 196))
            tv.setRichText_(False)
            tv.setFont_(NSFont.systemFontOfSize_(14))
            tv.setAutoresizingMask_(W_SIZABLE)
            tv.setAllowsUndo_(True)
            scroll.setDocumentView_(tv)
            cv.addSubview_(scroll)

            status = NSTextField.labelWithString_(f"Tap {hk_label} to dictate")
            status.setFrame_(NSMakeRect(12, 16, 150, 20))
            status.setTextColor_(objc.lookUpClass("NSColor").secondaryLabelColor())
            cv.addSubview_(status)

            recb = NSButton.alloc().initWithFrame_(NSMakeRect(166, 10, 104, 32))
            recb.setTitle_("● Start")
            recb.setBezelStyle_(1)
            recb.setTarget_(self)
            recb.setAction_("toggleRec:")
            recb.setAutoresizingMask_(MIN_X_MARGIN | MAX_Y_MARGIN)
            cv.addSubview_(recb)
            self.recb = recb

            clear = NSButton.alloc().initWithFrame_(NSMakeRect(274, 10, 86, 32))
            clear.setTitle_("Clear")
            clear.setBezelStyle_(1)
            clear.setTarget_(self)
            clear.setAction_("clearText:")
            clear.setAutoresizingMask_(MIN_X_MARGIN | MAX_Y_MARGIN)
            cv.addSubview_(clear)

            copyb = NSButton.alloc().initWithFrame_(NSMakeRect(364, 10, 104, 32))
            copyb.setTitle_("Copy")
            copyb.setBezelStyle_(1)
            copyb.setKeyEquivalent_("\r")
            copyb.setTarget_(self)
            copyb.setAction_("copyText:")
            copyb.setAutoresizingMask_(MIN_X_MARGIN | MAX_Y_MARGIN)
            cv.addSubview_(copyb)

            vf = NSScreen.mainScreen().visibleFrame()
            p.setFrameOrigin_((vf.origin.x + vf.size.width - 500,
                               vf.origin.y + vf.size.height - 290))
            self.panel, self.tv, self.status = p, tv, status
            return self

        def toggleRec_(self, sender):  # noqa: ARG002
            self.app.toggle()

        def setRecording_(self, on):
            self.recb.setTitle_("■ Stop" if on else "● Start")

        def copyText_(self, sender):  # noqa: ARG002
            text = self.tv.string()
            if text:
                set_clipboard(text)
                self.setStatus_("Copied to clipboard ✓")
                play("Tink")

        def clearText_(self, sender):  # noqa: ARG002
            self.tv.setString_("")
            self.setStatus_(f"Tap {hk_label} to dictate")

        def setStatus_(self, msg):
            self.status.setStringValue_(msg)

        def showText_(self, text):
            self.tv.setString_(text)
            self.show()

        def show(self):
            self.panel.orderFrontRegardless()

    class App(rumps.App):
        def __init__(self):
            super().__init__("MedDictate", title="⏳", quit_button=None)
            self.state = "loading"
            self.recorder = Recorder()
            self.tr = Transcriber(cfg)
            self._stream = None
            self.panel = None
            self.history = []
            self._armed = False
            self._down_at = 0.0
            self.monitors = []
            self.toggle_item = rumps.MenuItem(f"Start dictation ({hk_label})", callback=self.menu_toggle)
            self.status_item = rumps.MenuItem("Loading MedASR…")
            self.recent = rumps.MenuItem("Recent")
            self.recent.add(rumps.MenuItem("(none yet)"))
            self.menu = [
                self.status_item, None, self.toggle_item,
                rumps.MenuItem("Show window", callback=self.show_window),
                self.recent, None,
                rumps.MenuItem("Open config file", callback=self.open_config),
                rumps.MenuItem("Quit MedDictate", callback=self.quit_app),
            ]
            self.timer = rumps.Timer(self.tick, 0.5)
            self.boot_timer = rumps.Timer(self.boot, 0.3)
            self.boot_timer.start()

        # ---- startup (runs on main thread once the run loop is up)
        def boot(self, timer):
            timer.stop()
            try:
                NSApplication.sharedApplication().setActivationPolicy_(1)  # accessory: no Dock icon
            except Exception:  # noqa: BLE001
                pass
            self.panel = Panel.alloc().initWithApp_(self)
            self.install_hotkey()
            threading.Thread(target=self.load_model, daemon=True).start()

        def install_hotkey(self):
            try:
                from ApplicationServices import AXIsProcessTrustedWithOptions, kAXTrustedCheckOptionPrompt
                trusted = AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True})
            except Exception:  # noqa: BLE001
                trusted = None
            log.info("Accessibility trusted: %s", trusted)
            if trusted is False:
                self.panel.setStatus_("Allow Accessibility, then restart")

            def on_flags(event):
                try:
                    if event.keyCode() != hk_code:
                        self._armed = False
                        return
                    if event.modifierFlags() & hk_mask:
                        self._armed = True
                        self._down_at = time.time()
                    else:
                        if self._armed and time.time() - self._down_at < 0.6:
                            self.toggle()
                        self._armed = False
                except Exception as e:  # noqa: BLE001
                    log.exception("hotkey error: %s", e)

            def on_key(event):  # another key while holding = a chord, not a tap
                self._armed = False

            def local_flags(event):
                on_flags(event)
                return event

            def local_key(event):
                on_key(event)
                return event

            self.monitors = [
                NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(MASK_FLAGS, on_flags),
                NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(MASK_KEYDOWN, on_key),
                NSEvent.addLocalMonitorForEventsMatchingMask_handler_(MASK_FLAGS, local_flags),
                NSEvent.addLocalMonitorForEventsMatchingMask_handler_(MASK_KEYDOWN, local_key),
            ]

        def load_model(self):
            try:
                self.tr.load()
                AppHelper.callAfter(self.ready)
            except Exception as e:  # noqa: BLE001
                log.exception("model load failed")
                AppHelper.callAfter(self.fail, str(e))

        def ready(self):
            self.state = "idle"
            self.title = "🎙"
            self.status_item.title = f"Ready · MedASR on {self.tr.mode}"

        def fail(self, msg):
            self.state = "error"
            self.title = "⚠️"
            self.status_item.title = "Model failed to load (see log)"
            if self.panel:
                self.panel.setStatus_("Model failed to load: " + msg[:60])
                self.panel.show()

        # ---- dictation
        def menu_toggle(self, _):
            self.toggle()

        def toggle(self):
            if self.state == "idle":
                self.start_rec()
            elif self.state == "recording":
                self.stop_rec()
            elif self.state == "loading":
                self.status_item.title = "Still loading MedASR…"

        def start_rec(self):
            stream = None
            try:
                rate = self.recorder.open_rate()
                stream = self.tr.new_stream(rate)
                self.recorder.start(on_chunk=stream.feed)
            except Exception as e:  # noqa: BLE001
                if stream is not None:
                    stream.cancel()
                log.exception("mic error")
                self.panel.setStatus_(f"Microphone error: {e}"[:70])
                self.panel.show()
                return
            self._stream = stream
            self.state = "recording"
            self.title = "🔴 0:00"
            self.toggle_item.title = f"Stop dictation ({hk_label})"
            if self.panel:
                self.panel.setStatus_("🔴 Recording…")
                self.panel.setRecording_(True)
                if cfg["show_window"]:
                    self.panel.show()
            play("Pop")
            self.timer.start()

        def tick(self, _):
            if self.state != "recording":
                return
            secs = int(time.time() - self.recorder.started)
            self.title = f"🔴 {secs // 60}:{secs % 60:02d}"
            if secs >= cfg["max_minutes"] * 60:
                self.stop_rec()

        def stop_rec(self):
            self.timer.stop()
            self.recorder.stop_raw()
            stream, self._stream = self._stream, None
            play("Bottle")
            self.toggle_item.title = f"Start dictation ({hk_label})"
            self.panel.setRecording_(False)
            if stream is None or stream.duration_s < 0.4:
                if stream is not None:
                    stream.cancel()
                self.state = "idle"
                self.title = "🎙"
                self.panel.setStatus_("Too short - nothing recorded")
                return
            self.state = "transcribing"
            self.title = "✍️"
            self.panel.setStatus_("Transcribing…")
            threading.Thread(target=self.work, args=(stream,), daemon=True).start()

        def work(self, stream):
            try:
                t0 = time.time()
                raw, dur_s = stream.finish()
                text = apply_fixes(postprocess(raw, cfg["spoken_punctuation"], cfg["remove_fillers"]), load_fixes())
                log.info("Transcribed %.1fs audio in %.2fs", dur_s, time.time() - t0)
                if cfg["log_transcripts"]:
                    log.info("RAW: %s", raw)
                AppHelper.callAfter(self.done, text)
            except Exception as e:  # noqa: BLE001
                log.exception("transcription failed")
                AppHelper.callAfter(self.done_error, str(e))

        def done(self, text):
            self.state = "idle"
            self.title = "🎙"
            if not text:
                self.panel.setStatus_("No speech detected")
                return
            if cfg["auto_copy"]:
                set_clipboard(text)
            self.panel.tv.setString_(text)
            self.panel.setStatus_("Copied to clipboard ✓  (⌘V to paste)" if cfg["auto_copy"] else "Done")
            if cfg["show_window"]:
                self.panel.show()
            play("Glass")
            self.add_recent(text)

        def done_error(self, msg):
            self.state = "idle"
            self.title = "🎙"
            self.panel.setStatus_("Error: " + msg[:60])
            self.panel.show()

        def add_recent(self, text):
            self.history.insert(0, text)
            self.history = self.history[:10]
            self.recent.clear()
            for t in self.history:
                label = t.replace("\n", " ")
                label = label[:60] + ("…" if len(label) > 60 else "")
                self.recent.add(rumps.MenuItem(label, callback=lambda _, t=t: self.copy_recent(t)))

        def copy_recent(self, text):
            set_clipboard(text)
            self.panel.tv.setString_(text)
            self.panel.setStatus_("Copied to clipboard ✓")
            self.panel.show()

        def show_window(self, _):
            if self.panel:
                self.panel.show()

        def open_config(self, _):
            os.system(f'open -t "{CONFIG_PATH}"')

        def quit_app(self, _):
            if self._stream is not None:
                self._stream.cancel()
                self._stream = None
            for m in self.monitors:
                if m is not None:
                    NSEvent.removeMonitor_(m)
            rumps.quit_application()

    log.info("Starting MedDictate (hotkey=%s)", cfg["hotkey"])
    App().run()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        try:
            selftest()
        except Exception:  # noqa: BLE001
            log.exception("selftest failed")
            raise
    elif "--export-onnx" in sys.argv:
        try:
            from tools.export_onnx import export_medasr_onnx
            export_medasr_onnx(force="--force" in sys.argv)
        except Exception:  # noqa: BLE001
            log.exception("ONNX export failed")
            raise
    else:
        run_app()
