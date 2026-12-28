"""Unit tests for Windows output modes, configurable shortcuts, and config persistence."""
import contextlib
import json
import logging
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent


def _install_stubs():
    """Install lightweight stubs for Windows-only / GUI dependencies so meddictate_win imports cleanly on any OS."""
    # Fake pynput.keyboard
    class FakeKey:
        ctrl_l = "Key.ctrl_l"
        ctrl_r = "Key.ctrl_r"
        alt_l = "Key.alt_l"
        alt_r = "Key.alt_r"
        alt_gr = "Key.alt_gr"
        shift = "Key.shift"
        shift_l = "Key.shift_l"
        shift_r = "Key.shift_r"
        cmd_l = "Key.cmd_l"
        cmd_r = "Key.cmd_r"
        scroll_lock = "Key.scroll_lock"
        pause = "Key.pause"
        enter = "Key.enter"
        tab = "Key.tab"
        space = "Key.space"
        esc = "Key.esc"
        backspace = "Key.backspace"
        delete = "Key.delete"
        insert = "Key.insert"
        home = "Key.home"
        end = "Key.end"
        page_up = "Key.page_up"
        page_down = "Key.page_down"
        up = "Key.up"
        down = "Key.down"
        left = "Key.left"
        right = "Key.right"

    for i in range(1, 25):
        setattr(FakeKey, f"f{i}", f"Key.f{i}")

    class RecordingController:
        instances = []

        def __init__(self):
            self.events = []
            RecordingController.instances.append(self)

        def press(self, key):
            self.events.append(("press", key))

        def release(self, key):
            self.events.append(("release", key))

        def type(self, text):
            self.events.append(("type", text))

        @contextlib.contextmanager
        def pressed(self, key):
            self.press(key)
            try:
                yield
            finally:
                self.release(key)

    class FakeListener:
        def __init__(self, on_press=None, on_release=None):
            self.on_press = on_press
            self.on_release = on_release
            self.daemon = False

        def start(self):
            pass

        def stop(self):
            pass

    kb_mod = types.ModuleType("pynput.keyboard")
    kb_mod.Key = FakeKey
    kb_mod.Controller = RecordingController
    kb_mod.Listener = FakeListener

    pynput_mod = types.ModuleType("pynput")
    pynput_mod.keyboard = kb_mod

    # Fake pyperclip
    pyperclip_mod = types.ModuleType("pyperclip")
    pyperclip_mod._clip = ""
    pyperclip_mod.copy_calls = []

    def _copy(text):
        pyperclip_mod._clip = text
        pyperclip_mod.copy_calls.append(text)

    pyperclip_mod.copy = _copy

    # Fake pystray
    pystray_mod = types.ModuleType("pystray")

    class FakeMenuItem:
        def __init__(self, text, action=None, **kwargs):
            self.text = text
            self.action = action
            self.kwargs = kwargs

    class FakeMenu:
        SEPARATOR = object()

        def __init__(self, *items):
            self.items = items

    class FakeIcon:
        def __init__(self, name, icon, title, menu=None):
            self.name = name
            self.title = title
            self.menu = menu
            self.update_count = 0

        def run_detached(self):
            pass

        def update_menu(self):
            self.update_count += 1

        def stop(self):
            pass

    pystray_mod.Menu = FakeMenu
    pystray_mod.MenuItem = FakeMenuItem
    pystray_mod.Icon = FakeIcon

    # Fake PIL
    pil_mod = types.ModuleType("PIL")
    pil_img_mod = types.ModuleType("PIL.Image")
    pil_img_mod.open = lambda *a, **kw: object()
    pil_img_mod.new = lambda *a, **kw: object()
    pil_mod.Image = pil_img_mod

    # Fake tkinter
    tk_mod = types.ModuleType("tkinter")
    tkfont_mod = types.ModuleType("tkinter.font")
    tkfont_mod.nametofont = lambda *a, **kw: types.SimpleNamespace(actual=lambda: {"family": "Segoe UI"})
    tk_mod.font = tkfont_mod
    tk_mod.TclError = RuntimeError

    class FakeWidget:
        def __init__(self, master=None, *args, **kwargs):
            self.master = master
            self.kwargs = dict(kwargs)
            self._text = kwargs.get("text", "")
            self.pack_kwargs = None

        def pack(self, *args, **kwargs):
            self.pack_kwargs = dict(kwargs)
            if isinstance(self.master, FakeTk):
                self.master.packed_children.append((self, dict(kwargs)))
            return self

        def config(self, **kwargs):
            self.kwargs.update(kwargs)
            if "text" in kwargs:
                self._text = kwargs["text"]

    class FakeText(FakeWidget):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.content = ""

        def delete(self, *_args):
            self.content = ""

        def insert(self, _idx, text):
            self.content = text

        def get(self, *_args):
            return self.content

    class FakeStringVar:
        def __init__(self, value=""):
            self._val = value

        def get(self):
            return self._val

        def set(self, val):
            self._val = val

    class FakeTk(FakeWidget):
        dpi = 96.0
        req_w = 480
        req_h = 260
        screen_w = 1920
        screen_h = 1080

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.packed_children = []
            self.geometries = []
            self.minsize_val = None

        def title(self, *_a):
            pass

        def geometry(self, spec=None):
            if spec is not None:
                self.geometries.append(spec)

        def minsize(self, w, h):
            self.minsize_val = (w, h)

        def attributes(self, *_a):
            pass

        def protocol(self, *_a):
            pass

        def iconbitmap(self, *_a):
            pass

        def update_idletasks(self):
            pass

        def winfo_fpixels(self, _val):
            return self.dpi

        def winfo_reqwidth(self):
            return self.req_w

        def winfo_reqheight(self):
            return self.req_h

        def winfo_screenwidth(self):
            return self.screen_w

        def winfo_screenheight(self):
            return self.screen_h

        def winfo_id(self):
            return 100

        def deiconify(self):
            pass

        def withdraw(self):
            pass

        def destroy(self):
            pass

        def after(self, *_a):
            return 1

        def after_cancel(self, *_a):
            pass

        def mainloop(self):
            pass

    tk_mod.Tk = FakeTk
    tk_mod.Toplevel = FakeTk
    tk_mod.Frame = FakeWidget
    tk_mod.Label = FakeWidget
    tk_mod.Button = FakeWidget
    tk_mod.Radiobutton = FakeWidget
    tk_mod.Text = FakeText
    tk_mod.StringVar = FakeStringVar

    # Fake numpy and meddictate
    numpy_mod = types.ModuleType("numpy")
    med_mod = types.ModuleType("meddictate")
    med_mod.APP_DIR = REPO_ROOT
    med_mod.CONFIG_PATH = REPO_ROOT / "config.json"
    med_mod.FIXES_PATH = REPO_ROOT / "word_fixes.json"
    med_mod.SR = 16000
    med_mod.log = logging.getLogger("test_meddictate")
    med_mod.load_config = lambda: {}
    med_mod.load_fixes = lambda: []
    med_mod.apply_fixes = lambda text, _fixes: text
    med_mod.postprocess = lambda text, *_a: text
    med_mod.Transcriber = lambda cfg: types.SimpleNamespace(mode="CPU", load=lambda: None)
    med_mod.resample = lambda audio, *_a: audio

    for name, mod in {
        "numpy": numpy_mod,
        "meddictate": med_mod,
        "tkinter": tk_mod,
        "tkinter.font": tkfont_mod,
        "pyperclip": pyperclip_mod,
        "pystray": pystray_mod,
        "PIL": pil_mod,
        "PIL.Image": pil_img_mod,
        "pynput": pynput_mod,
        "pynput.keyboard": kb_mod,
    }.items():
        sys.modules[name] = mod

    return RecordingController, pyperclip_mod


RecordingController, _pyperclip = _install_stubs()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import meddictate_win as mw  # noqa: E402


class ShortcutParsingTests(unittest.TestCase):
    def test_default_alt_s_variants(self):
        for raw in ("alt+s", "ALT+S", "Alt + s", "  left_alt + S  "):
            spec = mw.parse_shortcut(raw)
            self.assertEqual(spec["modifiers"], ["alt_l"])
            self.assertEqual(spec["key_kind"], "char")
            self.assertEqual(spec["key_val"], "s")
            self.assertEqual(spec["label"], "Alt+S")

    def test_multi_modifier_and_special_keys(self):
        spec = mw.parse_shortcut("ctrl+shift+f5")
        self.assertEqual(spec["modifiers"], ["ctrl_l", "shift_l"])
        self.assertEqual(spec["key_kind"], "special")
        self.assertEqual(spec["key_val"], "f5")
        self.assertEqual(spec["label"], "Ctrl+Shift+F5")

        spec2 = mw.parse_shortcut("win+alt+tab")
        self.assertEqual(spec2["modifiers"], ["cmd_l", "alt_l"])
        self.assertEqual(spec2["key_kind"], "special")
        self.assertEqual(spec2["key_val"], "tab")
        self.assertEqual(spec2["label"], "Win+Alt+Tab")

        spec3 = mw.parse_shortcut("right_alt+n")
        self.assertEqual(spec3["modifiers"], ["alt_r"])
        self.assertEqual(spec3["key_val"], "n")
        self.assertEqual(spec3["label"], "Right Alt+N")

    def test_single_keys_and_symbols(self):
        spec_f6 = mw.parse_shortcut("f6")
        self.assertEqual(spec_f6["modifiers"], [])
        self.assertEqual(spec_f6["key_kind"], "special")
        self.assertEqual(spec_f6["key_val"], "f6")
        self.assertEqual(spec_f6["label"], "F6")

        spec_plus = mw.parse_shortcut("ctrl++")
        self.assertEqual(spec_plus["modifiers"], ["ctrl_l"])
        self.assertEqual(spec_plus["key_val"], "+")
        self.assertEqual(spec_plus["label"], "Ctrl++")

        spec_minus = mw.parse_shortcut("alt+-")
        self.assertEqual(spec_minus["modifiers"], ["alt_l"])
        self.assertEqual(spec_minus["key_val"], "-")
        self.assertEqual(spec_minus["label"], "Alt+-")

        spec_dup = mw.parse_shortcut("alt+alt+s")
        self.assertEqual(spec_dup["modifiers"], ["alt_l"])
        self.assertEqual(spec_dup["label"], "Alt+S")

    def test_invalid_shortcuts_raise(self):
        for bad in ("", "   ", "alt+", "alt++s", "alt", "ctrl+shift", "alt+unknownkey", None, 123):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad!r}"):
                mw.parse_shortcut(bad)

    def test_format_shortcut_and_delay_clamp(self):
        self.assertEqual(mw.format_shortcut("ctrl + alt + n"), "Ctrl+Alt+N")
        self.assertEqual(mw.format_shortcut("bad+key+here"), "bad+key+here")
        self.assertEqual(mw.format_shortcut(""), "Alt+S")
        self.assertEqual(mw.clamp_shortcut_delay_ms(300), 300)
        self.assertEqual(mw.clamp_shortcut_delay_ms(-50), 0)
        self.assertEqual(mw.clamp_shortcut_delay_ms(99999), 5000)
        self.assertEqual(mw.clamp_shortcut_delay_ms("invalid"), mw.DEFAULT_FOCUS_SHORTCUT_DELAY_MS)


class ConfigPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg_path = Path(self.tmp.name) / "config.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_resolve_output_mode_backcompat(self):
        self.assertEqual(mw.resolve_output_mode({}), "cursor")
        self.assertEqual(mw.resolve_output_mode({"insert_at_cursor": False}), "clipboard")
        self.assertEqual(mw.resolve_output_mode({"insert_at_cursor": True}), "cursor")
        self.assertEqual(mw.resolve_output_mode({"output_mode": "shortcut", "insert_at_cursor": False}), "shortcut")
        self.assertEqual(mw.resolve_output_mode({"output_mode": "CLIPBOARD"}), "clipboard")

    def test_ensure_windows_config_preserves_existing_overrides(self):
        self.cfg_path.write_text(json.dumps({
            "insert_at_cursor": False,
            "focus_shortcut": "ctrl+alt+n",
            "custom_flag": 42,
        }), encoding="utf-8")
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        mw.ensure_windows_config(cfg, self.cfg_path)

        self.assertEqual(cfg["output_mode"], "clipboard")
        self.assertFalse(cfg["insert_at_cursor"])
        self.assertEqual(cfg["focus_shortcut"], "ctrl+alt+n")
        self.assertEqual(cfg["focus_shortcut_delay_ms"], 250)

        saved = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["output_mode"], "clipboard")
        self.assertEqual(saved["focus_shortcut"], "ctrl+alt+n")
        self.assertEqual(saved["custom_flag"], 42)
        self.assertIn("_output_mode_options", saved)
        self.assertIn("_focus_shortcut_help", saved)

    def test_save_output_mode_persists_as_default(self):
        self.cfg_path.write_text(json.dumps({
            "hotkey_windows": "right_ctrl",
            "focus_shortcut": "alt+s",
            "output_mode": "cursor",
        }), encoding="utf-8")

        mw.save_output_mode("shortcut", self.cfg_path)
        reloaded = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(reloaded["output_mode"], "shortcut")
        self.assertTrue(reloaded["insert_at_cursor"])
        self.assertEqual(reloaded["focus_shortcut"], "alt+s")
        self.assertEqual(reloaded["hotkey_windows"], "right_ctrl")

        mw.save_output_mode("clipboard", self.cfg_path)
        reloaded2 = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(reloaded2["output_mode"], "clipboard")
        self.assertFalse(reloaded2["insert_at_cursor"])


class PressShortcutTests(unittest.TestCase):
    def test_press_shortcut_order(self):
        kb = RecordingController()
        spec = mw.parse_shortcut("ctrl+alt+s")
        mw.press_shortcut(kb, spec, mw.K, key_delay=0)
        self.assertEqual(kb.events, [
            ("press", "Key.ctrl_l"),
            ("press", "Key.alt_l"),
            ("press", "s"),
            ("release", "s"),
            ("release", "Key.alt_l"),
            ("release", "Key.ctrl_l"),
        ])

    def test_press_shortcut_releases_modifiers_on_error(self):
        class FailingKB(RecordingController):
            def press(self, key):
                if key == "s":
                    raise RuntimeError("boom")
                super().press(key)

        kb = FailingKB()
        spec = mw.parse_shortcut("alt+s")
        with self.assertRaises(RuntimeError):
            mw.press_shortcut(kb, spec, mw.K, key_delay=0)
        self.assertEqual(kb.events, [
            ("press", "Key.alt_l"),
            ("release", "Key.alt_l"),
        ])


class AppWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg_path = Path(self.tmp.name) / "config.json"
        self.orig_cfg_path = mw.CONFIG_PATH
        self.orig_cfg = mw.cfg
        self.orig_windll = getattr(mw.ctypes, "windll", None)

        self.cfg_path.write_text(json.dumps({
            "hotkey_windows": "right_ctrl",
            "output_mode": "cursor",
            "insert_at_cursor": True,
            "focus_shortcut": "alt+s",
            "focus_shortcut_delay_ms": 200,
            "insert_method": "paste",
            "auto_copy": True,
            "show_window": False,
            "show_indicator": False,
            "sounds": False,
        }), encoding="utf-8")

        mw.CONFIG_PATH = self.cfg_path
        mw.cfg = mw.ensure_windows_config(json.loads(self.cfg_path.read_text(encoding="utf-8")), self.cfg_path)

        self.fg_hwnd = 999  # simulates EHR window (different from App.hwnd=100)
        user32 = types.SimpleNamespace(
            GetParent=lambda wid: wid,
            GetForegroundWindow=lambda: self.fg_hwnd,
            ShowWindow=lambda *a: None,
            SetWindowPos=lambda *a: None,
        )
        mw.ctypes.windll = types.SimpleNamespace(user32=user32)

        RecordingController.instances.clear()
        _pyperclip.copy_calls.clear()
        _pyperclip._clip = ""

        # Prevent background load_model thread from spawning in tests
        self._thread_patch = mock.patch.object(mw.threading, "Thread", return_value=mock.MagicMock())
        self._thread_patch.start()
        self.app = mw.App()
        self.app.state = "idle"
        self.app.ind = mock.MagicMock()

    def tearDown(self):
        self._thread_patch.stop()
        mw.CONFIG_PATH = self.orig_cfg_path
        mw.cfg = self.orig_cfg
        if self.orig_windll is None:
            if hasattr(mw.ctypes, "windll"):
                delattr(mw.ctypes, "windll")
        else:
            mw.ctypes.windll = self.orig_windll
        self.tmp.cleanup()

    def test_set_output_mode_persists_and_updates_ui(self):
        self.app.set_output_mode("shortcut")
        self.assertEqual(self.app.output_mode, "shortcut")
        self.assertEqual(self.app.mode_var.get(), "shortcut")
        saved = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["output_mode"], "shortcut")
        self.assertTrue(saved["insert_at_cursor"])
        self.app.ind.flash.assert_called_with("Mode: Alt+S → Insert", ok=True, ms=1200)

        self.app.set_output_mode("clipboard")
        saved2 = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(saved2["output_mode"], "clipboard")
        self.assertFalse(saved2["insert_at_cursor"])

    def test_done_in_shortcut_mode_sends_alt_s_waits_then_pastes(self):
        self.app.set_output_mode("shortcut")
        sleeps = []
        with mock.patch.object(mw.time, "sleep", side_effect=sleeps.append):
            self.app.done("Patient denies chest pain.")

        kb = RecordingController.instances[-1]
        # After releasing modifiers, expect Alt+S, then Ctrl+V
        non_release_idx = next(i for i, ev in enumerate(kb.events) if ev[0] == "press")
        self.assertEqual(kb.events[non_release_idx:], [
            ("press", "Key.alt_l"),
            ("press", "s"),
            ("release", "s"),
            ("release", "Key.alt_l"),
            ("press", "Key.ctrl_l"),
            ("press", "v"),
            ("release", "v"),
            ("release", "Key.ctrl_l"),
        ])
        self.assertIn(0.2, sleeps)
        self.assertEqual(_pyperclip._clip, "Patient denies chest pain.")
        self.assertIn("Sent Alt+S & inserted", self.app.status._text)
        self.app.ind.flash.assert_called_with("Alt+S → Inserted", ok=True)

    def test_done_in_shortcut_mode_type_method(self):
        mw.cfg["insert_method"] = "type"
        self.app.set_output_mode("shortcut")
        with mock.patch.object(mw.time, "sleep"):
            self.app.done("BP 120/80.")

        kb = RecordingController.instances[-1]
        non_release_idx = next(i for i, ev in enumerate(kb.events) if ev[0] == "press")
        self.assertEqual(kb.events[non_release_idx:], [
            ("press", "Key.alt_l"),
            ("press", "s"),
            ("release", "s"),
            ("release", "Key.alt_l"),
            ("type", "BP 120/80."),
        ])
        self.assertEqual(_pyperclip._clip, "BP 120/80.")

    def test_done_in_cursor_mode_pastes_without_shortcut(self):
        self.app.set_output_mode("cursor")
        with mock.patch.object(mw.time, "sleep"):
            self.app.done("Normal sinus rhythm.")

        kb = RecordingController.instances[-1]
        non_release_idx = next(i for i, ev in enumerate(kb.events) if ev[0] == "press")
        self.assertEqual(kb.events[non_release_idx:], [
            ("press", "Key.ctrl_l"),
            ("press", "v"),
            ("release", "v"),
            ("release", "Key.ctrl_l"),
        ])
        self.app.ind.flash.assert_called_with("Inserted at cursor", ok=True)

    def test_done_in_clipboard_mode_does_not_send_keys(self):
        self.app.set_output_mode("clipboard")
        self.app.done("Clipboard only text.")
        self.assertEqual(len(RecordingController.instances), 0)
        self.assertEqual(_pyperclip._clip, "Clipboard only text.")
        self.app.ind.flash.assert_called_with("Copied - Ctrl+V to paste", ok=True)

    def test_done_when_meddictate_has_focus_does_not_send_shortcut(self):
        self.app.set_output_mode("shortcut")
        self.fg_hwnd = self.app.hwnd  # MedDictate itself is focused
        self.app.done("Do not paste into self.")
        self.assertEqual(len(RecordingController.instances), 0)
        self.assertEqual(_pyperclip._clip, "Do not paste into self.")
        self.assertIn("focus target app for Alt+S", self.app.status._text)

    def test_external_config_edit_updates_shortcut_and_ui(self):
        self.app.set_output_mode("shortcut")
        # Simulate user editing config.json to change alt+s -> ctrl+alt+n
        disk = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        disk["focus_shortcut"] = "ctrl+alt+n"
        disk["focus_shortcut_delay_ms"] = 100
        self.cfg_path.write_text(json.dumps(disk, indent=2) + "\n", encoding="utf-8")
        # Force mtime bump in case filesystem has coarse timestamp resolution
        st = self.cfg_path.stat()
        os.utime(self.cfg_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

        changed = self.app.sync_config_if_changed()
        self.assertTrue(changed)
        self.assertEqual(self.app.shortcut_label(), "Ctrl+Alt+N")
        self.assertEqual(self.app.shortcut_radio._text, "Ctrl+Alt+N → Insert")

        with mock.patch.object(mw.time, "sleep"):
            self.app.done("Updated combo.")
        kb = RecordingController.instances[-1]
        non_release_idx = next(i for i, ev in enumerate(kb.events) if ev[0] == "press")
        self.assertEqual(kb.events[non_release_idx:non_release_idx + 6], [
            ("press", "Key.ctrl_l"),
            ("press", "Key.alt_l"),
            ("press", "n"),
            ("release", "n"),
            ("release", "Key.alt_l"),
            ("release", "Key.ctrl_l"),
        ])

    def test_invalid_shortcut_in_config_falls_back_to_clipboard(self):
        self.app.set_output_mode("shortcut")
        mw.cfg["focus_shortcut"] = "alt+invalidkey"
        self.app.done("Keep my transcript safe.")
        self.assertEqual(len(RecordingController.instances), 0)
        self.assertEqual(_pyperclip._clip, "Keep my transcript safe.")
        self.app.ind.flash.assert_called_with("Invalid shortcut - copied", ok=False)

    def test_hotkey_listener_ignores_simulated_keys(self):
        self.app._sending_keys = True
        self.app.on_press(mw.K.ctrl_r)
        self.app.on_release(mw.K.ctrl_r)
        self.assertTrue(self.app.q.empty())

    def test_window_layout_packs_toolbars_before_text_and_scales_for_hidpi(self):
        # Fixed output-mode bar and action bar must be packed BEFORE self.text so
        # the expanding text widget can never push options off the bottom.
        packed = self.app.root.packed_children
        self.assertEqual(len(packed), 3)
        self.assertIs(packed[-1][0], self.app.text)
        self.assertEqual(self.app.text.kwargs.get("height"), 2)
        self.assertEqual(packed[0][1].get("side"), "top")
        self.assertEqual(packed[1][1].get("side"), "bottom")

        # Simulate a 150% Windows DPI display (144 DPI) with compact 2-line text height
        orig_dpi, orig_rw, orig_rh = mw.tk.Tk.dpi, mw.tk.Tk.req_w, mw.tk.Tk.req_h
        try:
            mw.tk.Tk.dpi = 144.0
            mw.tk.Tk.req_w = 700
            mw.tk.Tk.req_h = 210
            hidpi_app = mw.App()
            geom = hidpi_app.root.geometries[-1]
            size_part = geom.split("+")[0]
            w, h = (int(x) for x in size_part.split("x"))
            self.assertGreaterEqual(w, 736)
            self.assertGreaterEqual(h, 228)
            self.assertLess(h, 300)
            self.assertIsNotNone(hidpi_app.root.minsize_val)
            self.assertGreaterEqual(hidpi_app.root.minsize_val[0], 700)
            self.assertGreaterEqual(hidpi_app.root.minsize_val[1], 210)
        finally:
            mw.tk.Tk.dpi, mw.tk.Tk.req_w, mw.tk.Tk.req_h = orig_dpi, orig_rw, orig_rh


if __name__ == "__main__":
    unittest.main()
