"""MedDictate for Windows - local medical dictation with Google MedASR.

Tap the hotkey (default: Right Ctrl) to start recording, tap again to stop.
The transcript is copied to the clipboard and shown in a small always-on-top
window with Start/Stop, Clear and Copy. Audio never leaves the PC.
Shares its engine (MedASR + language model, cleanup, word fixes) with meddictate.py.
"""
import os
import sys
import time
import queue
import ctypes
import threading
import subprocess

# Once the installer has downloaded MedASR locally, the tray app never contacts
# Hugging Face (fully offline).
from pathlib import Path as _P
_local_medasr = _P(__file__).resolve().parent / "models" / "medasr" / "config.json"
_hub = _P(os.environ.get("HF_HUB_CACHE") or _P(os.environ.get("HF_HOME") or _P.home() / ".cache" / "huggingface") / "hub")
if _local_medasr.is_file() or (_hub / "models--google--medasr" / "snapshots").is_dir():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from meddictate import (  # shared engine
    APP_DIR, CONFIG_PATH, FIXES_PATH, SR, log,
    load_config, load_fixes, apply_fixes, postprocess, Transcriber, resample,
)
import collections
import numpy as np

import tkinter as tk
from tkinter import font as tkfont
import pyperclip
import pystray
from PIL import Image
from pynput import keyboard

# --------------------------------------------------------------- single instance
_mutex = ctypes.windll.kernel32.CreateMutexW(None, False, "MedDictate_SingleInstance")
if ctypes.windll.kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
    ctypes.windll.user32.MessageBoxW(None, "MedDictate is already running (see the system tray).",
                                     "MedDictate", 0x40)
    sys.exit(0)

try:  # crisp text on high-DPI screens
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:  # noqa: BLE001
    pass

K = keyboard.Key
WIN_HOTKEYS = {
    "right_ctrl": ({K.ctrl_r}, "Right Ctrl"),
    "right_alt": ({K.alt_r, K.alt_gr}, "Right Alt"),
    "right_shift": ({K.shift_r}, "Right Shift"),
    "scroll_lock": ({K.scroll_lock}, "Scroll Lock"),
    "pause": ({K.pause}, "Pause"),
    **{f"f{i}": ({getattr(K, f'f{i}')}, f"F{i}") for i in range(1, 25) if hasattr(K, f"f{i}")},
}

cfg = load_config()
if "hotkey_windows" not in cfg:  # make the Windows hotkey visible in config.json
    import json
    _c = json.loads(CONFIG_PATH.read_text())
    _c["hotkey_windows"] = "right_ctrl"
    _c["_hotkey_windows_options"] = "right_ctrl | right_alt | right_shift | scroll_lock | pause | f1..f24"
    CONFIG_PATH.write_text(json.dumps(_c, indent=2))
    cfg["hotkey_windows"] = "right_ctrl"
_hk_name = cfg.get("hotkey_windows") or cfg.get("hotkey")
if _hk_name not in WIN_HOTKEYS:
    _hk_name = "right_ctrl"
HK_KEYS, HK_LABEL = WIN_HOTKEYS[_hk_name]

SW_HIDE, SW_SHOWNOACTIVATE = 0, 4
HWND_TOPMOST = -1
SWP_NOMOVE, SWP_NOSIZE, SWP_NOACTIVATE = 0x2, 0x1, 0x10


def play(kind):
    if not cfg["sounds"]:
        return
    try:
        import winsound
        alias = {"start": "SystemAsterisk", "stop": "SystemExclamation", "done": "SystemDefault"}[kind]
        winsound.PlaySound(alias, winsound.SND_ALIAS | winsound.SND_ASYNC)
    except Exception:  # noqa: BLE001
        pass


class WarmRecorder:
    """Keeps the microphone stream open and always holds the last ~0.6 s of audio.

    Opening a Windows audio stream on the hotkey takes 0.3-1 s (longer on Bluetooth
    headsets), which clipped the first words. Now the stream is already running, and the
    pre-roll buffer is prepended so speech that starts with the key press is kept.
    The stream is reopened after each dictation, and on the next tap if it has stopped.
    """

    def __init__(self, preroll_s=0.6):
        import sounddevice as sd
        self.sd = sd
        self.preroll_s = preroll_s
        self.lock = threading.Lock()
        self.open_lock = threading.Lock()
        self.stream = None
        self.recording = False
        self.frames = []
        self.ring = collections.deque()
        self.ring_len = 0
        self.rate = SR
        self._on_chunk = None
        self.open()

    def open(self):
        with self.open_lock:
            self._open()

    def _open(self):
        self.close()
        try:
            self.rate = int(self.sd.query_devices(kind="input")["default_samplerate"])
        except Exception:  # noqa: BLE001
            self.rate = 48000
        with self.lock:
            self.ring.clear()
            self.ring_len = 0
        self.stream = self.sd.InputStream(samplerate=self.rate, channels=1, dtype="float32",
                                          latency="low", callback=self._cb)
        self.stream.start()
        log.info("Microphone open at %d Hz (warm)", self.rate)

    def close(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:  # noqa: BLE001
                pass
            self.stream = None

    def _cb(self, indata, frames, t, status):  # noqa: ARG002
        chunk = indata[:, 0].copy()
        cb = None
        with self.lock:
            if self.recording:
                if self._on_chunk is not None:
                    cb = self._on_chunk
                else:
                    self.frames.append(chunk)
            else:
                self.ring.append(chunk)
                self.ring_len += chunk.size
                limit = int(self.rate * self.preroll_s)
                while self.ring and self.ring_len - self.ring[0].size >= limit:
                    self.ring_len -= self.ring.popleft().size
        if cb is not None:
            cb(chunk)

    def start(self, stream_factory=None):
        with self.open_lock:  # waits if a reopen is in progress
            if self.stream is None or not self.stream.active:
                self._open()  # mic was unplugged or stream died
        with self.lock:
            preroll = list(self.ring)
            self.ring.clear()
            self.ring_len = 0
            if stream_factory is not None:
                stream = stream_factory(self.rate, preroll)
                self._on_chunk = stream.feed
                self.frames = []
                self.recording = True
                return stream
            self._on_chunk = None
            self.frames = preroll
            self.recording = True
            return None

    def stop(self):
        with self.lock:
            self.recording = False
            self._on_chunk = None
            frames, self.frames = self.frames, []
        threading.Thread(target=self._reopen, daemon=True).start()
        if not frames:
            return np.zeros(0, dtype=np.float32)
        return resample(np.concatenate(frames), self.rate, SR)

    def stop_stream(self):
        """Stop forwarding chunks to the StreamingSession without blocking the UI thread."""
        with self.lock:
            self.recording = False
            self._on_chunk = None
            self.frames = []
        threading.Thread(target=self._reopen, daemon=True).start()

    def _reopen(self):
        try:
            self.open()
        except Exception:  # noqa: BLE001
            log.exception("could not reopen microphone")


class Indicator:
    """Tiny always-on-top pill at the bottom of the screen: Listening / Transcribing / Copied.

    Plain Tk labels updated a few times a second: no images, no extra threads.
    It never takes keyboard focus, so typing in the EHR is not interrupted.
    """

    BG, FG = "#202124", "#ffffff"

    def __init__(self, root):
        self.root = root
        self.win = tk.Toplevel(root)
        self.win.withdraw()
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        try:
            self.win.attributes("-alpha", 0.92)
        except tk.TclError:
            pass
        self.win.configure(bg=self.BG)
        f = tkfont.nametofont("TkDefaultFont").actual()["family"]
        self.dot = tk.Label(self.win, text="●", font=(f, 14), bg=self.BG, fg="#ea4335")
        self.dot.pack(side="left", padx=(14, 6), pady=6)
        self.label = tk.Label(self.win, text="", font=(f, 11, "bold"), bg=self.BG, fg=self.FG)
        self.label.pack(side="left", padx=(0, 16), pady=6)
        self.mode = None
        self.frame = 0
        self._hide_job = None
        self.root.update_idletasks()
        try:  # no taskbar button, never activated (keeps focus in the EHR)
            hwnd = ctypes.windll.user32.GetParent(self.win.winfo_id())
            GWL_EXSTYLE, WS_EX_TOOLWINDOW, WS_EX_NOACTIVATE = -20, 0x80, 0x08000000
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE,
                                                style | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE)
        except Exception:  # noqa: BLE001
            pass

    def _place(self):
        self.win.update_idletasks()
        w, h = self.win.winfo_reqwidth(), self.win.winfo_reqheight()
        sw, sh = self.win.winfo_screenwidth(), self.win.winfo_screenheight()
        self.win.geometry(f"+{(sw - w) // 2}+{sh - h - 90}")  # bottom centre, above the taskbar

    def _show(self):
        if self._hide_job:
            self.root.after_cancel(self._hide_job)
            self._hide_job = None
        self._place()
        self.win.deiconify()
        self.win.lift()

    def listening(self, secs):
        if self.mode != "listening":
            self.mode, self.frame = "listening", 0
            self.dot.config(text="●", fg="#ea4335")
        self.label.config(text=f"Listening  {secs // 60}:{secs % 60:02d}   ({HK_LABEL} to stop)")
        self._show()

    def transcribing(self):
        self.mode, self.frame = "transcribing", 0
        self.dot.config(text="✍", fg="#fbbc04")
        self.label.config(text="Transcribing")
        self._show()

    def animate(self):
        """Called every 250 ms: blink the red dot, or cycle the dots after Transcribing."""
        self.frame += 1
        if self.mode == "listening":
            self.dot.config(fg="#ea4335" if self.frame % 4 < 2 else self.BG)
        elif self.mode == "transcribing":
            self.label.config(text="Transcribing" + "." * (self.frame % 4))

    def flash(self, text, ok=True, ms=1500):
        self.mode = None
        self.dot.config(text="✓" if ok else "!", fg="#34a853" if ok else "#fbbc04")
        self.label.config(text=text)
        self._show()
        self._hide_job = self.root.after(ms, self.hide)

    def hide(self):
        self.mode, self._hide_job = None, None
        self.win.withdraw()


class App:
    def __init__(self):
        self.q = queue.Queue()
        self.state = "loading"
        self.recorder = None  # opened in load_model, off the UI thread
        self.tr = Transcriber(cfg)
        self._stream = None
        self.history = []
        self._down = False
        self._armed = False
        self._down_at = 0.0
        self._rec_started = 0.0

        # ---- window
        self.root = tk.Tk()
        self.root.title("MedDictate")
        self.root.geometry("500x290")
        self.root.attributes("-topmost", True)
        self.root.protocol("WM_DELETE_WINDOW", self.hide)
        ico = APP_DIR / "icon.ico"
        if ico.exists():
            self.root.iconbitmap(str(ico))
        base = tkfont.nametofont("TkDefaultFont").actual()["family"]
        self.text = tk.Text(self.root, wrap="word", font=(base, 11), undo=True, height=10)
        self.text.pack(fill="both", expand=True, padx=10, pady=(10, 6))
        bar = tk.Frame(self.root)
        bar.pack(fill="x", padx=10, pady=(0, 10))
        self.status = tk.Label(bar, text="Loading MedASR…", anchor="w", fg="#555")
        self.status.pack(side="left", fill="x", expand=True)
        tk.Button(bar, text="Copy", width=9, command=self.copy_text).pack(side="right", padx=(6, 0))
        tk.Button(bar, text="Clear", width=8, command=self.clear_text).pack(side="right", padx=(6, 0))
        self.recb = tk.Button(bar, text="● Start", width=9, command=self.toggle)
        self.recb.pack(side="right")
        self.root.update_idletasks()
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        self.root.geometry(f"+{sw - 540}+{sh - 380}")
        self.hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
        self.visible = True
        self.ind = Indicator(self.root) if cfg.get("show_indicator", True) else None

        # ---- tray
        img = Image.open(APP_DIR / "icon.png") if (APP_DIR / "icon.png").exists() else Image.new("RGB", (64, 64), "teal")
        self.tray = pystray.Icon("MedDictate", img, "MedDictate", menu=pystray.Menu(
            pystray.MenuItem(lambda _: "Stop dictation" if self.state == "recording" else f"Start dictation ({HK_LABEL})",
                             lambda: self.q.put(("toggle",)), default=True),
            pystray.MenuItem("Show window", lambda: self.q.put(("show",))),
            pystray.MenuItem("Recent", pystray.Menu(lambda: self._recent_items())),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Edit word fixes", lambda: os.startfile(FIXES_PATH)),
            pystray.MenuItem("Open settings", lambda: os.startfile(CONFIG_PATH)),
            pystray.MenuItem("Quit MedDictate", lambda: self.q.put(("quit",))),
        ))
        self.tray.run_detached()

        # ---- hotkey
        self.listener = keyboard.Listener(on_press=self.on_press, on_release=self.on_release)
        self.listener.daemon = True
        self.listener.start()

        load_fixes()  # creates word_fixes.json on first run
        threading.Thread(target=self.load_model, daemon=True).start()
        self.root.after(15, self.pump)
        self.root.after(500, self.tick)
        self.root.after(250, self.animate)

    # ---------------------------------------------------------- window helpers
    def show(self):
        try:
            ctypes.windll.user32.ShowWindow(self.hwnd, SW_SHOWNOACTIVATE)  # don't steal focus from the EHR
            ctypes.windll.user32.SetWindowPos(self.hwnd, HWND_TOPMOST, 0, 0, 0, 0,
                                              SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
        except Exception:  # noqa: BLE001
            self.root.deiconify()
        self.visible = True

    def hide(self):
        ctypes.windll.user32.ShowWindow(self.hwnd, SW_HIDE)
        self.visible = False

    def set_status(self, msg):
        self.status.config(text=msg)
        self.tray.title = f"MedDictate - {msg}"

    def copy_text(self):
        t = self.text.get("1.0", "end").strip()
        if t:
            pyperclip.copy(t)
            self.set_status("Copied to clipboard ✓")

    def clear_text(self):
        self.text.delete("1.0", "end")
        self.set_status(f"Tap {HK_LABEL} to dictate")

    def _recent_items(self):
        if not self.history:
            return [pystray.MenuItem("(none yet)", None, enabled=False)]
        items = []
        for t in self.history:
            label = t.replace("\n", " ")
            label = label[:60] + ("…" if len(label) > 60 else "")
            items.append(pystray.MenuItem(label, (lambda t: lambda: self.q.put(("recent", t)))(t)))
        return items

    # ---------------------------------------------------------- hotkey (listener thread)
    def on_press(self, key):
        if key in HK_KEYS:
            if not self._down:
                self._down, self._armed, self._down_at = True, True, time.time()
        else:
            self._armed = False  # chord like Ctrl+C: not a tap

    def on_release(self, key):
        if key in HK_KEYS:
            if self._armed and time.time() - self._down_at < 0.6:
                self.q.put(("toggle",))
            self._down = self._armed = False

    # ---------------------------------------------------------- main-thread event pump
    def pump(self):
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[0]
                if kind == "toggle":
                    self.toggle()
                elif kind == "show":
                    self.show()
                elif kind == "recent":
                    pyperclip.copy(msg[1])
                    self.text.delete("1.0", "end")
                    self.text.insert("1.0", msg[1])
                    self.set_status("Copied to clipboard ✓")
                    self.show()
                elif kind == "ready":
                    self.state = "idle"
                    self.set_status(f"Ready ({self.tr.mode}) · tap {HK_LABEL}")
                    self.hide()
                elif kind == "fail":
                    self.state = "error"
                    self.set_status("Model failed to load - see meddictate.log")
                    self.show()
                elif kind == "done":
                    self.done(msg[1])
                elif kind == "error":
                    self.state = "idle"
                    self.set_status("Error: " + msg[1][:60])
                    if self.ind:
                        self.ind.flash("Transcription error - see window", ok=False, ms=3000)
                    self.show()
                elif kind == "quit":
                    self.quit()
                    return
        except queue.Empty:
            pass
        self.root.after(15, self.pump)

    def animate(self):
        if self.ind:
            self.ind.animate()
        self.root.after(250, self.animate)

    def tick(self):
        if self.state == "recording":
            secs = int(time.time() - self._rec_started)
            self.set_status(f"🔴 Recording {secs // 60}:{secs % 60:02d}")
            if self.ind:
                self.ind.listening(secs)
            if secs >= cfg["max_minutes"] * 60:
                self.stop_rec()
        self.root.after(500, self.tick)

    # ---------------------------------------------------------- dictation
    def load_model(self):
        try:
            self.recorder = WarmRecorder(cfg.get("preroll_seconds", 0.6))
        except Exception:  # noqa: BLE001
            log.exception("mic open failed at startup; will retry on first dictation")
        try:
            self.tr.load()
            self.q.put(("ready",))
        except Exception as e:  # noqa: BLE001
            log.exception("model load failed")
            self.q.put(("fail", str(e)))

    def toggle(self):
        if self.state == "idle":
            self.start_rec()
        elif self.state == "recording":
            self.stop_rec()
        elif self.state == "loading":
            self.set_status("Still loading MedASR…")
            self.show()

    def start_rec(self):
        try:
            if self.recorder is None:
                self.recorder = WarmRecorder(cfg.get("preroll_seconds", 0.6))
            self._stream = self.recorder.start(
                stream_factory=lambda rate, preroll: self.tr.new_stream(rate, initial_frames=preroll)
            )
        except Exception as e:  # noqa: BLE001
            log.exception("mic error")
            self.set_status(f"Microphone error: {e}"[:70])
            self.show()
            return
        self.state = "recording"
        self._rec_started = time.time()
        self.recb.config(text="■ Stop")
        self.set_status("🔴 Recording 0:00")
        if self.ind:
            self.ind.listening(0)
        play("start")
        if cfg["show_window"]:
            self.show()
        self.tray.update_menu()

    def stop_rec(self):
        self.recorder.stop_stream()
        stream, self._stream = self._stream, None
        play("stop")
        self.recb.config(text="● Start")
        if stream is None or stream.duration_s < 0.4:
            if stream is not None:
                stream.cancel()
            self.state = "idle"
            self.set_status("Too short - nothing recorded")
            if self.ind:
                self.ind.flash("Too short - nothing recorded", ok=False)
            return
        self.state = "transcribing"
        self.set_status("✍️ Transcribing…")
        if self.ind:
            self.ind.transcribing()
        self.tray.update_menu()
        threading.Thread(target=self.work, args=(stream,), daemon=True).start()

    def work(self, stream):
        try:
            t0 = time.time()
            raw, dur_s = stream.finish()
            text = apply_fixes(postprocess(raw, cfg["spoken_punctuation"], cfg["remove_fillers"]), load_fixes())
            log.info("Transcribed %.1fs audio in %.2fs", dur_s, time.time() - t0)
            if cfg["log_transcripts"]:
                log.info("RAW: %s", raw)
            self.q.put(("done", text))
        except Exception as e:  # noqa: BLE001
            log.exception("transcription failed")
            self.q.put(("error", str(e)))

    def done(self, text):
        self.state = "idle"
        self.tray.update_menu()
        if not text:
            self.set_status("No speech detected")
            if self.ind:
                self.ind.flash("No speech detected", ok=False)
            return
        inserted = False
        already_copied = False
        if cfg.get("insert_at_cursor", True):
            inserted = self.insert_at_cursor(text)
            already_copied = inserted and cfg.get("insert_method", "paste") != "type"
        if (cfg["auto_copy"] or inserted) and not already_copied:
            pyperclip.copy(text)  # stays on the clipboard so Ctrl+V works again
        self.text.delete("1.0", "end")
        self.text.insert("1.0", text)
        if inserted:
            msg, short = "Inserted at cursor ✓  (also on clipboard)", "Inserted at cursor"
        elif cfg["auto_copy"]:
            msg, short = "Copied ✓  (Ctrl+V to paste)", "Copied - Ctrl+V to paste"
        else:
            msg, short = "Done", "Done"
        self.set_status(msg)
        if self.ind:
            self.ind.flash(short)
        if cfg["show_window"]:
            self.show()
        play("done")
        self.history = ([text] + self.history)[:10]

    def insert_at_cursor(self, text):
        """Put the text where the cursor is in whatever app has focus (EHR, Word, browser...).

        insert_method "paste" (default): clipboard + Ctrl+V, instant and keeps formatting of
        line breaks. "type": types the characters one by one, for apps that block pasting.
        Returns False (text stays on the clipboard only) if MedDictate itself has focus.
        """
        try:
            fg = ctypes.windll.user32.GetForegroundWindow()
            if not fg or fg == self.hwnd:
                return False
            kb = keyboard.Controller()
            for k in (K.ctrl_l, K.ctrl_r, K.shift, K.alt_l, K.alt_r):  # no stuck modifiers
                kb.release(k)
            if cfg.get("insert_method", "paste") == "type":
                kb.type(text)
            else:
                pyperclip.copy(text)
                time.sleep(0.05)
                with kb.pressed(K.ctrl_l):
                    kb.press("v")
                    kb.release("v")
            return True
        except Exception:  # noqa: BLE001
            log.exception("insert at cursor failed")
            return False

    def quit(self):
        try:
            if self._stream is not None:
                self._stream.cancel()
                self._stream = None
            self.listener.stop()
            self.tray.stop()
            if self.recorder:
                self.recorder.close()
        finally:
            self.root.destroy()

    def run(self):
        log.info("Starting MedDictate for Windows (hotkey=%s)", _hk_name)
        self.root.mainloop()


if __name__ == "__main__":
    App().run()
