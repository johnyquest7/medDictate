"""MedDictate for Windows - local medical dictation with Google MedASR.

Tap the hotkey (default: Right Ctrl) to start recording, tap again to stop.
Supports three persistent output modes (saved to config.json):
  - cursor:    Insert directly at the current cursor position
  - shortcut:  Press a configurable shortcut (default: Alt+S), pause briefly, then insert
  - clipboard: Copy to the clipboard only (text-at-cursor deactivated)

Audio never leaves the PC.
Shares its engine (MedASR + language model, cleanup, word fixes) with meddictate.py.
"""
import os
import sys
import json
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

K = keyboard.Key
WIN_HOTKEYS = {
    "right_ctrl": ({K.ctrl_r}, "Right Ctrl"),
    "right_alt": ({K.alt_r, K.alt_gr}, "Right Alt"),
    "right_shift": ({K.shift_r}, "Right Shift"),
    "scroll_lock": ({K.scroll_lock}, "Scroll Lock"),
    "pause": ({K.pause}, "Pause"),
    **{f"f{i}": ({getattr(K, f'f{i}')}, f"F{i}") for i in range(1, 25) if hasattr(K, f"f{i}")},
}

OUTPUT_MODES = ("cursor", "shortcut", "clipboard")
DEFAULT_FOCUS_SHORTCUT = "alt+s"
DEFAULT_FOCUS_SHORTCUT_DELAY_MS = 250
_MAX_SHORTCUT_DELAY_MS = 5000

_MODIFIER_MAP = {
    "alt": ("alt_l", "Alt"),
    "alt_l": ("alt_l", "Alt"),
    "left_alt": ("alt_l", "Alt"),
    "option": ("alt_l", "Alt"),
    "opt": ("alt_l", "Alt"),
    "alt_r": ("alt_r", "Right Alt"),
    "right_alt": ("alt_r", "Right Alt"),
    "alt_gr": ("alt_gr", "AltGr"),
    "altgr": ("alt_gr", "AltGr"),
    "ctrl": ("ctrl_l", "Ctrl"),
    "control": ("ctrl_l", "Ctrl"),
    "ctrl_l": ("ctrl_l", "Ctrl"),
    "left_ctrl": ("ctrl_l", "Ctrl"),
    "left_control": ("ctrl_l", "Ctrl"),
    "ctrl_r": ("ctrl_r", "Right Ctrl"),
    "right_ctrl": ("ctrl_r", "Right Ctrl"),
    "right_control": ("ctrl_r", "Right Ctrl"),
    "shift": ("shift_l", "Shift"),
    "shift_l": ("shift_l", "Shift"),
    "left_shift": ("shift_l", "Shift"),
    "shift_r": ("shift_r", "Right Shift"),
    "right_shift": ("shift_r", "Right Shift"),
    "win": ("cmd_l", "Win"),
    "windows": ("cmd_l", "Win"),
    "win_l": ("cmd_l", "Win"),
    "left_win": ("cmd_l", "Win"),
    "cmd": ("cmd_l", "Win"),
    "cmd_l": ("cmd_l", "Win"),
    "super": ("cmd_l", "Win"),
    "meta": ("cmd_l", "Win"),
    "win_r": ("cmd_r", "Right Win"),
    "right_win": ("cmd_r", "Right Win"),
    "cmd_r": ("cmd_r", "Right Win"),
}

_SPECIAL_KEY_MAP = {
    "enter": ("enter", "Enter"),
    "return": ("enter", "Enter"),
    "tab": ("tab", "Tab"),
    "space": ("space", "Space"),
    "spacebar": ("space", "Space"),
    "esc": ("esc", "Esc"),
    "escape": ("esc", "Esc"),
    "backspace": ("backspace", "Backspace"),
    "bs": ("backspace", "Backspace"),
    "delete": ("delete", "Del"),
    "del": ("delete", "Del"),
    "insert": ("insert", "Ins"),
    "ins": ("insert", "Ins"),
    "home": ("home", "Home"),
    "end": ("end", "End"),
    "page_up": ("page_up", "PgUp"),
    "pageup": ("page_up", "PgUp"),
    "pgup": ("page_up", "PgUp"),
    "page_down": ("page_down", "PgDn"),
    "pagedown": ("page_down", "PgDn"),
    "pgdn": ("page_down", "PgDn"),
    "up": ("up", "Up"),
    "arrow_up": ("up", "Up"),
    "down": ("down", "Down"),
    "arrow_down": ("down", "Down"),
    "left": ("left", "Left"),
    "arrow_left": ("left", "Left"),
    "right": ("right", "Right"),
    "arrow_right": ("right", "Right"),
    **{f"f{i}": (f"f{i}", f"F{i}") for i in range(1, 25)},
}

_CHAR_KEY_ALIASES = {
    "plus": "+",
    "minus": "-",
    "dash": "-",
    "comma": ",",
    "period": ".",
    "dot": ".",
    "slash": "/",
    "backslash": "\\",
}

_ALL_MODIFIER_ATTRS = (
    "ctrl_l", "ctrl_r", "shift", "shift_l", "shift_r",
    "alt_l", "alt_r", "alt_gr", "cmd_l", "cmd_r",
)

_RELOADABLE_CONFIG_KEYS = (
    "output_mode", "insert_at_cursor", "focus_shortcut", "focus_shortcut_delay_ms",
    "insert_method", "auto_copy", "show_window", "sounds",
    "remove_fillers", "spoken_punctuation", "log_transcripts",
)


def _split_shortcut_tokens(combo_str):
    if not isinstance(combo_str, str):
        raise ValueError("Shortcut must be a string")
    s = combo_str.strip()
    if not s:
        raise ValueError("Shortcut cannot be empty")
    if s == "+":
        return ["plus"]
    trailing_plus = False
    if s.endswith("+"):
        head = s[:-1].rstrip()
        if head.endswith("+"):
            s = head[:-1].rstrip()
            trailing_plus = True
        else:
            raise ValueError(f"Incomplete shortcut: {combo_str!r}")
    parts = [p.strip() for p in s.split("+")]
    if trailing_plus:
        parts.append("plus")
    if any(not p for p in parts):
        raise ValueError(f"Empty key token in shortcut: {combo_str!r}")
    return parts


def parse_shortcut(combo_str):
    """Parse a shortcut string like 'alt+s', 'ctrl+shift+f5', or 'f6'.

    Returns a dict with keys:
      modifiers: list of pynput.keyboard.Key attribute names (e.g. ['alt_l'])
      key_kind:  'char' or 'special'
      key_val:   lowercase char (e.g. 's') or Key attribute name (e.g. 'f6')
      label:     normalized human-readable label (e.g. 'Alt+S')
    Raises ValueError if the combination is invalid.
    """
    parts = _split_shortcut_tokens(combo_str)
    mod_attrs = []
    labels = []

    for tok in parts[:-1]:
        norm = tok.lower().replace("-", "_").replace(" ", "_")
        if norm not in _MODIFIER_MAP:
            raise ValueError(f"Unknown modifier {tok!r} in shortcut {combo_str!r}")
        attr, lbl = _MODIFIER_MAP[norm]
        if attr not in mod_attrs:
            mod_attrs.append(attr)
            labels.append(lbl)

    last_raw = parts[-1]
    norm_last = last_raw.lower().replace("-", "_").replace(" ", "_") if len(last_raw) > 1 else last_raw.lower()
    if norm_last in _MODIFIER_MAP:
        raise ValueError(f"Shortcut must end with a non-modifier key: {combo_str!r}")

    if norm_last in _SPECIAL_KEY_MAP:
        key_kind = "special"
        key_val, key_label = _SPECIAL_KEY_MAP[norm_last]
    elif norm_last in _CHAR_KEY_ALIASES:
        key_kind = "char"
        key_val = _CHAR_KEY_ALIASES[norm_last]
        key_label = key_val
    elif len(last_raw) == 1 and last_raw.isprintable() and not last_raw.isspace():
        key_kind = "char"
        key_val = last_raw.lower()
        key_label = key_val.upper() if key_val.isalpha() else key_val
    else:
        raise ValueError(f"Unknown key {last_raw!r} in shortcut {combo_str!r}")

    labels.append(key_label)
    return {
        "modifiers": mod_attrs,
        "key_kind": key_kind,
        "key_val": key_val,
        "label": "+".join(labels),
    }


def format_shortcut(combo_str, fallback="Alt+S"):
    """Return a clean display label like 'Alt+S' for a configured shortcut string."""
    try:
        return parse_shortcut(combo_str)["label"]
    except ValueError:
        cleaned = str(combo_str).strip() if combo_str is not None else ""
        return cleaned or fallback


def clamp_shortcut_delay_ms(value):
    """Return a safe non-negative delay in milliseconds for focus_shortcut_delay_ms."""
    try:
        ms = int(value)
    except (TypeError, ValueError):
        return DEFAULT_FOCUS_SHORTCUT_DELAY_MS
    return max(0, min(_MAX_SHORTCUT_DELAY_MS, ms))


def resolve_output_mode(config):
    """Resolve output_mode ('cursor' | 'shortcut' | 'clipboard') with backward compatibility."""
    mode = str(config.get("output_mode", "")).strip().lower()
    if mode in OUTPUT_MODES:
        return mode
    return "cursor" if config.get("insert_at_cursor", True) else "clipboard"


def _file_sig(path):
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _write_json_atomic(path, data):
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def ensure_windows_config(config, config_path=CONFIG_PATH):
    """Ensure Windows hotkey and output-mode settings are present and visible in config.json."""
    disk_data = {}
    if config_path.is_file():
        try:
            loaded = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                disk_data = loaded
        except Exception as e:  # noqa: BLE001
            log.warning("Could not read config.json (%s)", e)
            disk_data = dict(config)
    else:
        disk_data = dict(config)

    resolved_mode = resolve_output_mode(config)
    defaults = {
        "hotkey_windows": "right_ctrl",
        "_hotkey_windows_options": "right_ctrl | right_alt | right_shift | scroll_lock | pause | f1..f24",
        "output_mode": resolved_mode,
        "_output_mode_options": "cursor | shortcut | clipboard",
        "insert_at_cursor": resolved_mode != "clipboard",
        "focus_shortcut": DEFAULT_FOCUS_SHORTCUT,
        "_focus_shortcut_help": "Key combo pressed before inserting in shortcut mode, e.g. alt+s, ctrl+alt+n, ctrl+shift+f, f6",
        "focus_shortcut_delay_ms": DEFAULT_FOCUS_SHORTCUT_DELAY_MS,
    }
    changed = False
    for k, v in defaults.items():
        if k not in disk_data:
            disk_data[k] = v
            changed = True
        if k not in config:
            config[k] = disk_data[k]

    config["output_mode"] = resolve_output_mode(config)
    config["insert_at_cursor"] = config["output_mode"] != "clipboard"
    config["focus_shortcut"] = str(config.get("focus_shortcut") or DEFAULT_FOCUS_SHORTCUT)
    config["focus_shortcut_delay_ms"] = clamp_shortcut_delay_ms(
        config.get("focus_shortcut_delay_ms", DEFAULT_FOCUS_SHORTCUT_DELAY_MS)
    )

    if changed:
        try:
            _write_json_atomic(config_path, disk_data)
        except Exception as e:  # noqa: BLE001
            log.warning("Could not write Windows defaults to config.json (%s)", e)
    return config


def save_output_mode(mode, config_path=CONFIG_PATH):
    """Persist the user's chosen output_mode to config.json as the new default."""
    if mode not in OUTPUT_MODES:
        raise ValueError(f"Unsupported output_mode: {mode!r}")
    data = {}
    if config_path.is_file():
        try:
            loaded = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except Exception as e:  # noqa: BLE001
            log.warning("Could not parse config.json before saving output_mode (%s)", e)
    data["output_mode"] = mode
    data["insert_at_cursor"] = (mode != "clipboard")
    _write_json_atomic(config_path, data)
    return data


def release_modifiers(kb, key_ns=K):
    """Release modifier keys so no stuck modifier interferes with simulated input."""
    for attr in _ALL_MODIFIER_ATTRS:
        key_obj = getattr(key_ns, attr, None)
        if key_obj is not None:
            try:
                kb.release(key_obj)
            except Exception:  # noqa: BLE001
                pass


def press_shortcut(kb, shortcut_spec, key_ns=K, key_delay=0.02):
    """Programmatically press and release a parsed shortcut (e.g. Alt+S)."""
    mod_keys = []
    for attr in shortcut_spec["modifiers"]:
        mod_obj = getattr(key_ns, attr, None)
        if mod_obj is None:
            raise ValueError(f"Unsupported modifier key: {attr}")
        mod_keys.append(mod_obj)

    if shortcut_spec["key_kind"] == "special":
        main_key = getattr(key_ns, shortcut_spec["key_val"], None)
        if main_key is None:
            raise ValueError(f"Unsupported special key: {shortcut_spec['key_val']}")
    else:
        main_key = shortcut_spec["key_val"]

    pressed_mods = []
    try:
        for mk in mod_keys:
            kb.press(mk)
            pressed_mods.append(mk)
            if key_delay > 0:
                time.sleep(key_delay)
        kb.press(main_key)
        if key_delay > 0:
            time.sleep(key_delay)
        kb.release(main_key)
        if key_delay > 0:
            time.sleep(key_delay)
    finally:
        for mk in reversed(pressed_mods):
            try:
                kb.release(mk)
            except Exception:  # noqa: BLE001
                pass


cfg = {}
_hk_name = "right_ctrl"
HK_KEYS, HK_LABEL = WIN_HOTKEYS[_hk_name]
_mutex = None


def init_runtime():
    """Initialize Windows single-instance mutex, DPI awareness, and configuration."""
    global cfg, _hk_name, HK_KEYS, HK_LABEL, _mutex
    _mutex = ctypes.windll.kernel32.CreateMutexW(None, False, "MedDictate_SingleInstance")
    if ctypes.windll.kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
        ctypes.windll.user32.MessageBoxW(None, "MedDictate is already running (see the system tray).",
                                         "MedDictate", 0x40)
        sys.exit(0)

    try:  # crisp text on high-DPI screens
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # noqa: BLE001
        pass

    cfg = ensure_windows_config(load_config(), CONFIG_PATH)
    _hk_name = cfg.get("hotkey_windows") or cfg.get("hotkey")
    if _hk_name not in WIN_HOTKEYS:
        _hk_name = "right_ctrl"
    HK_KEYS, HK_LABEL = WIN_HOTKEYS[_hk_name]

SW_HIDE, SW_SHOWNOACTIVATE = 0, 4
HWND_TOPMOST = -1
SWP_NOMOVE, SWP_NOSIZE, SWP_NOACTIVATE = 0x2, 0x1, 0x10


def play(kind):
    if not cfg.get("sounds", True):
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
        self._sending_keys = False
        self.output_mode = resolve_output_mode(cfg)
        self._config_sig = _file_sig(CONFIG_PATH)

        # ---- window
        self.root = tk.Tk()
        self.root.title("MedDictate")
        self.root.attributes("-topmost", True)
        self.root.protocol("WM_DELETE_WINDOW", self.hide)
        ico = APP_DIR / "icon.ico"
        if ico.exists():
            self.root.iconbitmap(str(ico))
        base = tkfont.nametofont("TkDefaultFont").actual()["family"]

        # Pack fixed toolbars BEFORE the expanding text box so high-DPI text height
        # can never push the output options or action buttons off the bottom.
        mode_bar = tk.Frame(self.root)
        mode_bar.pack(side="top", fill="x", padx=10, pady=(8, 4))
        tk.Label(mode_bar, text="Output:", fg="#555").pack(side="left", padx=(0, 6))
        self.mode_var = tk.StringVar(value=self.output_mode)
        tk.Radiobutton(
            mode_bar, text="Insert at cursor", variable=self.mode_var, value="cursor",
            command=self._on_mode_radio,
        ).pack(side="left", padx=(0, 8))
        self.shortcut_radio = tk.Radiobutton(
            mode_bar, text=f"{self.shortcut_label()} → Insert", variable=self.mode_var, value="shortcut",
            command=self._on_mode_radio,
        )
        self.shortcut_radio.pack(side="left", padx=(0, 8))
        tk.Radiobutton(
            mode_bar, text="Clipboard only", variable=self.mode_var, value="clipboard",
            command=self._on_mode_radio,
        ).pack(side="left")

        bar = tk.Frame(self.root)
        bar.pack(side="bottom", fill="x", padx=10, pady=(4, 10))
        self.status = tk.Label(bar, text="Loading MedASR…", anchor="w", fg="#555")
        self.status.pack(side="left", fill="x", expand=True)
        tk.Button(bar, text="Copy", width=9, command=self.copy_text).pack(side="right", padx=(6, 0))
        tk.Button(bar, text="Clear", width=8, command=self.clear_text).pack(side="right", padx=(6, 0))
        self.recb = tk.Button(bar, text="● Start", width=9, command=self.toggle)
        self.recb.pack(side="right")

        self.text = tk.Text(self.root, wrap="word", font=(base, 11), undo=True, width=40, height=2)
        self.text.pack(side="top", fill="both", expand=True, padx=10, pady=(2, 4))

        self.root.update_idletasks()
        try:
            dpi_scale = max(1.0, float(self.root.winfo_fpixels("1i")) / 96.0)
        except Exception:  # noqa: BLE001
            dpi_scale = 1.0
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        req_w = self.root.winfo_reqwidth()
        req_h = self.root.winfo_reqheight()
        pad = int(round(24 * dpi_scale))
        win_w = min(sw - 40, max(int(round(540 * dpi_scale)), req_w + pad))
        win_h = min(sh - 100, max(int(round(145 * dpi_scale)), req_h + int(round(12 * dpi_scale))))
        min_w = min(win_w, max(req_w + int(round(12 * dpi_scale)), int(round(420 * dpi_scale))))
        min_h = min(win_h, max(req_h, int(round(130 * dpi_scale))))
        self.root.minsize(min_w, min_h)
        pos_x = max(20, sw - win_w - int(round(40 * dpi_scale)))
        pos_y = max(20, sh - win_h - int(round(90 * dpi_scale)))
        self.root.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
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
            pystray.MenuItem(
                "Insert at cursor",
                lambda: self.q.put(("set_mode", "cursor")),
                checked=lambda _: self.output_mode == "cursor",
                radio=True,
            ),
            pystray.MenuItem(
                lambda _: f"Press {self.shortcut_label()}, then insert",
                lambda: self.q.put(("set_mode", "shortcut")),
                checked=lambda _: self.output_mode == "shortcut",
                radio=True,
            ),
            pystray.MenuItem(
                "Clipboard only (cursor off)",
                lambda: self.q.put(("set_mode", "clipboard")),
                checked=lambda _: self.output_mode == "clipboard",
                radio=True,
            ),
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

    # ---------------------------------------------------------- output mode helpers
    def shortcut_label(self):
        return format_shortcut(cfg.get("focus_shortcut", DEFAULT_FOCUS_SHORTCUT))

    def _on_mode_radio(self):
        self.set_output_mode(self.mode_var.get())

    def _refresh_mode_ui(self):
        self.mode_var.set(self.output_mode)
        self.shortcut_radio.config(text=f"{self.shortcut_label()} → Insert")
        try:
            self.tray.update_menu()
        except Exception:  # noqa: BLE001
            pass

    def set_output_mode(self, mode, persist=True):
        if mode not in OUTPUT_MODES:
            return
        self.output_mode = mode
        cfg["output_mode"] = mode
        cfg["insert_at_cursor"] = (mode != "clipboard")
        if persist:
            try:
                save_output_mode(mode, CONFIG_PATH)
                self._config_sig = _file_sig(CONFIG_PATH)
            except Exception as e:  # noqa: BLE001
                log.warning("Could not persist output_mode to config.json (%s)", e)
        self._refresh_mode_ui()
        if self.state == "idle":
            sc = self.shortcut_label()
            labels = {
                "cursor": ("Default: Insert at cursor", "Mode: Insert at cursor"),
                "shortcut": (f"Default: Press {sc}, then insert", f"Mode: {sc} → Insert"),
                "clipboard": ("Default: Clipboard only (cursor off)", "Mode: Clipboard only"),
            }
            msg, short = labels[mode]
            self.set_status(msg)
            if self.ind:
                self.ind.flash(short, ok=True, ms=1200)
        log.info("Output mode set to %s (saved=%s)", mode, persist)

    def sync_config_if_changed(self):
        """Reload editable settings (such as focus_shortcut) when config.json changes on disk."""
        sig = _file_sig(CONFIG_PATH)
        if sig is None or sig == self._config_sig:
            return False
        self._config_sig = sig
        try:
            disk = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if not isinstance(disk, dict):
                return False
        except Exception as e:  # noqa: BLE001
            log.warning("Could not reload config.json (%s)", e)
            return False

        old_label = self.shortcut_label()
        old_mode = self.output_mode
        for k in _RELOADABLE_CONFIG_KEYS:
            if k in disk:
                cfg[k] = disk[k]
        cfg["focus_shortcut"] = str(cfg.get("focus_shortcut") or DEFAULT_FOCUS_SHORTCUT)
        cfg["focus_shortcut_delay_ms"] = clamp_shortcut_delay_ms(
            cfg.get("focus_shortcut_delay_ms", DEFAULT_FOCUS_SHORTCUT_DELAY_MS)
        )
        new_mode = resolve_output_mode(disk if ("output_mode" in disk or "insert_at_cursor" in disk) else cfg)
        cfg["output_mode"] = new_mode
        cfg["insert_at_cursor"] = (new_mode != "clipboard")
        self.output_mode = new_mode

        if new_mode != old_mode or self.shortcut_label() != old_label:
            self._refresh_mode_ui()
        return True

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
        if self._sending_keys:
            return
        if key in HK_KEYS:
            if not self._down:
                self._down, self._armed, self._down_at = True, True, time.time()
        else:
            self._armed = False  # chord like Ctrl+C: not a tap

    def on_release(self, key):
        if self._sending_keys:
            return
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
                elif kind == "set_mode":
                    self.set_output_mode(msg[1])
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
        self.sync_config_if_changed()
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
        self.sync_config_if_changed()
        self.state = "idle"
        self.tray.update_menu()
        if not text:
            self.set_status("No speech detected")
            if self.ind:
                self.ind.flash("No speech detected", ok=False)
            return

        mode = self.output_mode
        inserted = False
        already_copied = False
        shortcut_error = None
        shortcut_spec = None

        if mode == "shortcut":
            raw_shortcut = cfg.get("focus_shortcut", DEFAULT_FOCUS_SHORTCUT)
            try:
                shortcut_spec = parse_shortcut(raw_shortcut)
            except ValueError as e:
                shortcut_error = str(e)
                log.warning("Invalid focus_shortcut in config.json (%s)", e)
            else:
                inserted = self.insert_at_cursor(text, use_shortcut=True, shortcut_spec=shortcut_spec)
                already_copied = inserted and cfg.get("insert_method", "paste") != "type"
        elif mode == "cursor":
            inserted = self.insert_at_cursor(text, use_shortcut=False)
            already_copied = inserted and cfg.get("insert_method", "paste") != "type"

        if (cfg.get("auto_copy", True) or inserted or mode == "clipboard") and not already_copied:
            pyperclip.copy(text)  # stays on the clipboard so Ctrl+V works again

        self.text.delete("1.0", "end")
        self.text.insert("1.0", text)

        ok_flash = True
        if shortcut_error is not None:
            msg = "Invalid focus_shortcut in config.json — copied ✓"
            short = "Invalid shortcut - copied"
            ok_flash = False
        elif inserted and mode == "shortcut":
            sc = shortcut_spec["label"]
            msg = f"Sent {sc} & inserted ✓  (also on clipboard)"
            short = f"{sc} → Inserted"
        elif inserted:
            msg, short = "Inserted at cursor ✓  (also on clipboard)", "Inserted at cursor"
        elif mode == "shortcut":
            sc = shortcut_spec["label"] if shortcut_spec else self.shortcut_label()
            msg = f"Copied ✓  (focus target app for {sc})"
            short = "Copied - Ctrl+V to paste"
        elif cfg.get("auto_copy", True) or mode == "clipboard":
            msg, short = "Copied ✓  (Ctrl+V to paste)", "Copied - Ctrl+V to paste"
        else:
            msg, short = "Done", "Done"

        self.set_status(msg)
        if self.ind:
            self.ind.flash(short, ok=ok_flash)
        if cfg.get("show_window", True):
            self.show()
        play("done")
        self.history = ([text] + self.history)[:10]

    def insert_at_cursor(self, text, use_shortcut=False, shortcut_spec=None):
        """Put the text into whatever app has focus (EHR, Word, browser...).

        When use_shortcut is True, programmatically presses shortcut_spec (e.g. Alt+S)
        and waits focus_shortcut_delay_ms for the target field to focus before inserting.
        insert_method "paste" (default): clipboard + Ctrl+V, instant and keeps formatting of
        line breaks. "type": types the characters one by one, for apps that block pasting.
        Returns False (text stays on the clipboard only) if MedDictate itself has focus.
        """
        try:
            fg = ctypes.windll.user32.GetForegroundWindow()
            if not fg or fg == self.hwnd:
                return False
            kb = keyboard.Controller()
            method = cfg.get("insert_method", "paste")
            self._sending_keys = True
            try:
                release_modifiers(kb, K)
                if use_shortcut and shortcut_spec is not None:
                    press_shortcut(kb, shortcut_spec, K)
                    delay_s = clamp_shortcut_delay_ms(
                        cfg.get("focus_shortcut_delay_ms", DEFAULT_FOCUS_SHORTCUT_DELAY_MS)
                    ) / 1000.0
                    if delay_s > 0:
                        time.sleep(delay_s)
                if method == "type":
                    kb.type(text)
                else:
                    pyperclip.copy(text)
                    time.sleep(0.05)
                    with kb.pressed(K.ctrl_l):
                        kb.press("v")
                        kb.release("v")
            finally:
                self._sending_keys = False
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
        log.info("Starting MedDictate for Windows (hotkey=%s, output_mode=%s, focus_shortcut=%s)",
                 _hk_name, self.output_mode, cfg.get("focus_shortcut", DEFAULT_FOCUS_SHORTCUT))
        self.root.mainloop()


def main():
    init_runtime()
    App().run()


if __name__ == "__main__":
    main()
