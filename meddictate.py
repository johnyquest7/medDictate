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
import time
import logging
import threading
from math import gcd
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import warnings
warnings.filterwarnings("ignore")

import numpy as np

APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = APP_DIR / "config.json"
FIXES_PATH = APP_DIR / "word_fixes.json"
LOG_PATH = APP_DIR / "meddictate.log"
MODEL_ID = "google/medasr"
SR = 16000

DEFAULT_CONFIG = {
    "hotkey": "right_option",      # right_option | right_command | right_control | right_shift | fn
    "device": "auto",              # auto (cuda > mps > cpu) | cuda | mps | cpu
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


def load_fixes():
    if not FIXES_PATH.exists():
        FIXES_PATH.write_text(json.dumps(DEFAULT_FIXES, indent=2))
    try:
        data = json.loads(FIXES_PATH.read_text())
    except Exception as e:  # noqa: BLE001
        log.warning("Bad word_fixes.json (%s)", e)
        return []
    return [(re.compile(r"(?<!\w)" + re.escape(k) + r"(?!\w)", re.IGNORECASE), v)
            for k, v in data.items() if not k.startswith("_") and k.strip()]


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


def postprocess(text, spoken_punctuation=False, remove_fillers=True):
    t = re.sub(r"</?s>|<pad>|<unk>|<extra_id_\d+>|<epsilon>", " ", text)
    if remove_fillers:
        t = FILLER_RE.sub(" ", t)

    def brace(m):
        key = m.group(1).strip().lower().replace("_", " ")
        return f" {PUNCT[key]} " if key in PUNCT else f" {m.group(1)} "

    t = re.sub(r"\{([^}]*)\}", brace, t)
    # section headers like "[FINDINGS] :" -> new paragraph "FINDINGS:"
    t = re.sub(r"\s*\[([A-Za-z][A-Za-z0-9 /&-]*)\]\s*:?\s*",
               lambda m: f"\n\n{m.group(1).strip().upper()}: ", t)
    if spoken_punctuation:
        t = SPOKEN_RE.sub(lambda m: f" {PUNCT[m.group(1).lower()]} ", t)
    # whitespace (keep newlines)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" *\n *", "\n", t)
    t = re.sub(r" +([.,:;?!%)])", r"\1", t)
    t = re.sub(r"\( +", "(", t)
    t = re.sub(r"([.,:;?!])(?=[^\s\d.,:;?!)\"])", r"\1 ", t)
    t = re.sub(r"([.,:;?!])\1+", r"\1", t)
    t = re.sub(r"([.?!:;])\s*[,;]+", r"\1", t)      # orphan comma left by a removed filler
    t = re.sub(r",\s*([.?!])", r"\1", t)
    t = t.strip()
    t = re.sub(r"^[\s,;:.]+", "", t)

    # capitalise sentence starts
    def cap(m):
        return m.group(1) + m.group(2).upper()

    t = re.sub(r"(^|[.?!]\s+|\n\s*)([a-z])", cap, t)
    return t


# ---------------------------------------------------------------- audio
class Recorder:
    def __init__(self):
        import sounddevice as sd
        self.sd = sd
        self.stream = None
        self.frames = []
        self.rate = SR
        self.started = 0.0

    def start(self):
        self.frames = []
        try:
            self.rate = int(self.sd.query_devices(kind="input")["default_samplerate"])
        except Exception:  # noqa: BLE001
            self.rate = 48000
        self.stream = self.sd.InputStream(
            samplerate=self.rate, channels=1, dtype="float32", callback=self._cb)
        self.stream.start()
        self.started = time.time()

    def _cb(self, indata, frames, t, status):  # noqa: ARG002
        self.frames.append(indata[:, 0].copy())

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        if not self.frames:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(self.frames)
        return resample(audio, self.rate, SR)


def resample(audio, src, dst):
    if src == dst or audio.size == 0:
        return audio.astype(np.float32)
    from scipy.signal import resample_poly
    g = gcd(src, dst)
    return resample_poly(audio, dst // g, src // g).astype(np.float32)


# ---------------------------------------------------------------- model
class Transcriber:
    def __init__(self, cfg):
        self.cfg = cfg
        self.pipe = None
        self.device = "cpu"
        self.lock = threading.Lock()

        self.lm = False

    @staticmethod
    def _lm_pipeline(dev):
        """Beam search + Google's 6-gram KenLM (recipe from the MedASR quick-start notebook)."""
        import dataclasses
        import pyctcdecode
        import transformers
        from huggingface_hub import hf_hub_download

        def restore(text):
            return text.replace(" ", "").replace("#", " ").replace("</s>", "").strip()

        class LasrCtcBeamSearchDecoder:
            def __init__(self, tokenizer, kenlm_model_path=None, **kwargs):
                vocab = [None] * tokenizer.vocab_size
                for k, v in tokenizer.vocab.items():
                    if v < tokenizer.vocab_size:
                        vocab[v] = k
                vocab[0] = ""  # CTC blank
                for i in range(1, len(vocab)):
                    piece = vocab[i]
                    if not piece.startswith("<") and not piece.endswith(">"):
                        piece = "▁" + piece.replace("▁", "#")
                    vocab[i] = piece
                self._decoder = pyctcdecode.build_ctcdecoder(vocab, kenlm_model_path, **kwargs)

            def decode_beams(self, *args, **kwargs):
                beams = self._decoder.decode_beams(*args, **kwargs)
                return [dataclasses.replace(b, text=restore(b.text)) for b in beams]

        lm_path = hf_hub_download(MODEL_ID, filename="lm_6.kenlm")
        fe = transformers.LasrFeatureExtractor.from_pretrained(MODEL_ID)
        fe._processor_class = "LasrProcessorWithLM"
        pipe = transformers.pipeline(
            task="automatic-speech-recognition", model=MODEL_ID, feature_extractor=fe,
            decoder=LasrCtcBeamSearchDecoder(transformers.AutoTokenizer.from_pretrained(MODEL_ID), lm_path),
            device=dev,
        )
        if pipe.type != "ctc_with_lm":
            raise RuntimeError(f"pipeline type is {pipe.type}, not ctc_with_lm")
        return pipe

    def _kwargs(self):
        kw = dict(chunk_length_s=self.cfg["chunk_length_s"], stride_length_s=self.cfg["stride_length_s"])
        if self.lm:
            bw = self.cfg.get("beam_width", "auto")
            if bw == "auto":
                bw = 32 if self.device == "cuda" else 8
            kw["decoder_kwargs"] = dict(beam_width=int(bw))
        return kw

    def load(self):
        import torch
        from transformers import pipeline

        want = self.cfg.get("device", "auto")
        order = ["cuda", "mps", "cpu"] if want == "auto" else [want, "cpu"]
        modes = [True, False] if self.cfg.get("use_language_model", True) else [False]
        last_err = None
        for use_lm in modes:
            for dev in order:
                if dev == "mps" and not torch.backends.mps.is_available():
                    continue
                if dev == "cuda" and not torch.cuda.is_available():
                    continue
                try:
                    t0 = time.time()
                    if use_lm:
                        pipe = self._lm_pipeline(dev)
                    else:
                        pipe = pipeline("automatic-speech-recognition", model=MODEL_ID, device=dev)
                    self.pipe, self.device, self.lm = pipe, dev, use_lm
                    pipe({"raw": np.zeros(SR * 2, dtype=np.float32), "sampling_rate": SR}, **self._kwargs())
                    log.info("MedASR loaded on %s (%s) in %.1fs", dev,
                             "language model" if use_lm else "greedy", time.time() - t0)
                    return
                except Exception as e:  # noqa: BLE001
                    last_err = e
                    log.warning("Could not load on %s (lm=%s): %s", dev, use_lm, e)
        raise RuntimeError(f"Could not load MedASR: {last_err}")

    @property
    def mode(self):
        return f"{self.device.upper()}{' + LM' if self.lm else ''}"

    def transcribe(self, audio):
        with self.lock:
            r = self.pipe({"raw": audio, "sampling_rate": SR}, **self._kwargs())
        return r["text"] if isinstance(r, dict) else str(r)


# ---------------------------------------------------------------- self-test (no GUI)
def selftest():
    cfg = load_config()
    from huggingface_hub import hf_hub_download
    from scipy.io import wavfile

    print("Loading MedASR (first run downloads ~420 MB)...", flush=True)
    tr = Transcriber(cfg)
    tr.load()
    print(f"Loaded: {tr.mode}", flush=True)
    path = hf_hub_download(MODEL_ID, "test_audio.wav")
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
            try:
                self.recorder.start()
            except Exception as e:  # noqa: BLE001
                log.exception("mic error")
                self.panel.setStatus_(f"Microphone error: {e}"[:70])
                self.panel.show()
                return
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
            audio = self.recorder.stop()
            play("Bottle")
            self.toggle_item.title = f"Start dictation ({hk_label})"
            self.panel.setRecording_(False)
            if audio.size < SR * 0.4:
                self.state = "idle"
                self.title = "🎙"
                self.panel.setStatus_("Too short - nothing recorded")
                return
            self.state = "transcribing"
            self.title = "✍️"
            self.panel.setStatus_("Transcribing…")
            threading.Thread(target=self.work, args=(audio,), daemon=True).start()

        def work(self, audio):
            try:
                t0 = time.time()
                raw = self.tr.transcribe(audio)
                text = apply_fixes(postprocess(raw, cfg["spoken_punctuation"], cfg["remove_fillers"]), load_fixes())
                log.info("Transcribed %.1fs audio in %.2fs", audio.size / SR, time.time() - t0)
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
            for m in self.monitors:
                if m is not None:
                    NSEvent.removeMonitor_(m)
            rumps.quit_application()

    log.info("Starting MedDictate (hotkey=%s)", cfg["hotkey"])
    App().run()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        run_app()
