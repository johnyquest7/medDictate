"""Unit tests for macOS output modes, configurable shortcuts, CoreGraphics sender, and config persistence."""
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_real_meddictate():
    """Load the real meddictate.py cleanly even if another test module stubbed sys.modules['meddictate']."""
    saved_numpy = sys.modules.get("numpy")
    injected_numpy = False
    if saved_numpy is None or not hasattr(saved_numpy, "float32"):
        # Provide minimal numpy stub if numpy isn't installed in the test environment
        try:
            if saved_numpy is not None:
                del sys.modules["numpy"]
            import numpy  # noqa: F401
        except ImportError:
            fake_np = types.ModuleType("numpy")
            fake_np.float32 = float
            fake_np.ndarray = object
            sys.modules["numpy"] = fake_np
            injected_numpy = True

    spec = importlib.util.spec_from_file_location("meddictate_mac_under_test", REPO_ROOT / "meddictate.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    finally:
        if injected_numpy:
            if saved_numpy is not None:
                sys.modules["numpy"] = saved_numpy
            else:
                sys.modules.pop("numpy", None)
    return mod


md = _load_real_meddictate()


class FakeQuartz:
    kCGEventSourceStatePrivate = -1
    kCGHIDEventTap = 0

    def __init__(self):
        self.posted = []
        self._next_id = 1

    def CGEventSourceCreate(self, state):
        return ("src", state)

    def CGEventCreateKeyboardEvent(self, src, keycode, is_down):
        ev = {
            "id": self._next_id,
            "src": src,
            "keycode": keycode,
            "down": bool(is_down),
            "flags": 0,
            "unicode": None,
        }
        self._next_id += 1
        return ev

    def CGEventSetFlags(self, ev, flags):
        ev["flags"] = flags

    def CGEventKeyboardSetUnicodeString(self, ev, length, text):
        ev["unicode"] = (length, text)

    def CGEventPost(self, tap, ev):
        self.posted.append((tap, dict(ev)))


class FakeCtypesCG:
    def __init__(self):
        self.events = {}
        self.posted = []
        self.released = []
        self._next_ptr = 100

    def CGEventSourceCreate(self, state):
        ptr = self._next_ptr
        self._next_ptr += 1
        self.events[ptr] = {"kind": "src", "state": state}
        return ptr

    def CGEventCreateKeyboardEvent(self, src, keycode, is_down):
        ptr = self._next_ptr
        self._next_ptr += 1
        self.events[ptr] = {
            "kind": "ev", "src": src, "keycode": keycode,
            "down": bool(is_down), "flags": 0, "unicode": None,
        }
        return ptr

    def CGEventSetFlags(self, ptr, flags):
        self.events[ptr]["flags"] = flags

    def CGEventKeyboardSetUnicodeString(self, ptr, length, buf):
        raw = bytes(buf)
        self.events[ptr]["unicode"] = (length, raw.decode("utf-16-le"))

    def CGEventPost(self, tap, ptr):
        self.posted.append((tap, dict(self.events[ptr])))

    def CFRelease(self, ptr):
        self.released.append(ptr)


class MacShortcutParsingTests(unittest.TestCase):
    def test_default_alt_s_variants(self):
        for raw in ("alt+s", "Alt+S", "option+s", "Option+S", "opt + s", "left_alt+s"):
            spec = md.parse_mac_shortcut(raw)
            self.assertEqual(spec["modifiers"], ["alt"])
            self.assertEqual(spec["flags"], md._CG_FLAG_ALT)
            self.assertEqual(spec["keycode"], md._MAC_CHAR_KEYCODE_MAP["s"])
            self.assertEqual(spec["label"], "⌥S")

    def test_multi_modifier_and_special_keys(self):
        spec = md.parse_mac_shortcut("cmd+shift+f5")
        self.assertEqual(spec["modifiers"], ["cmd", "shift"])
        self.assertEqual(spec["flags"], md._CG_FLAG_CMD | md._CG_FLAG_SHIFT)
        self.assertEqual(spec["keycode"], 0x60)
        self.assertEqual(spec["label"], "⌘⇧F5")

        spec2 = md.parse_mac_shortcut("ctrl+option+enter")
        self.assertEqual(spec2["modifiers"], ["ctrl", "alt"])
        self.assertEqual(spec2["flags"], md._CG_FLAG_CTRL | md._CG_FLAG_ALT)
        self.assertEqual(spec2["keycode"], 0x24)
        self.assertEqual(spec2["label"], "⌃⌥Return")

    def test_single_keys_and_plus_symbol(self):
        spec = md.parse_mac_shortcut("f6")
        self.assertEqual(spec["modifiers"], [])
        self.assertEqual(spec["flags"], 0)
        self.assertEqual(spec["keycode"], 0x61)
        self.assertEqual(spec["label"], "F6")

        spec_plus = md.parse_mac_shortcut("cmd++")
        self.assertEqual(spec_plus["modifiers"], ["cmd"])
        self.assertEqual(spec_plus["flags"], md._CG_FLAG_CMD | md._CG_FLAG_SHIFT)
        self.assertEqual(spec_plus["keycode"], md._MAC_CHAR_KEYCODE_MAP["="])
        self.assertEqual(spec_plus["label"], "⌘+")

    def test_format_shortcut_and_delay_clamp(self):
        self.assertEqual(md.format_mac_shortcut("alt+s"), "⌥S")
        self.assertEqual(md.format_mac_shortcut("cmd+shift+n"), "⌘⇧N")
        self.assertEqual(md.format_mac_shortcut(""), "⌥S")
        self.assertEqual(md.format_mac_shortcut("invalid+key+bad"), "invalid+key+bad")
        self.assertEqual(md.clamp_shortcut_delay_ms(300), 300)
        self.assertEqual(md.clamp_shortcut_delay_ms(-50), 0)
        self.assertEqual(md.clamp_shortcut_delay_ms(99999), 5000)
        self.assertEqual(md.clamp_shortcut_delay_ms("bad"), 250)

    def test_invalid_shortcuts_raise(self):
        for bad in ("", "   ", "alt", "alt+", "badmod+s", "alt+invalidkey", None, 123):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad!r}"):
                md.parse_mac_shortcut(bad)


class MacConfigPersistenceTests(unittest.TestCase):
    def test_resolve_output_mode_backcompat(self):
        self.assertEqual(md.resolve_output_mode({}), "cursor")
        self.assertEqual(md.resolve_output_mode({"insert_at_cursor": False}), "clipboard")
        self.assertEqual(md.resolve_output_mode({"insert_at_cursor": True}), "cursor")
        self.assertEqual(md.resolve_output_mode({"output_mode": "shortcut"}), "shortcut")
        self.assertEqual(md.resolve_output_mode({"output_mode": "CLIPBOARD", "insert_at_cursor": True}), "clipboard")

    def test_ensure_mac_config_preserves_overrides_and_legacy_false(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.json"
            cfg_path.write_text(json.dumps({
                "hotkey": "right_command",
                "insert_at_cursor": False,
                "focus_shortcut": "cmd+shift+n",
                "focus_shortcut_delay_ms": 400,
            }), encoding="utf-8")

            with mock.patch.object(md, "CONFIG_PATH", cfg_path):
                loaded = md.load_config()
                self.assertEqual(loaded["output_mode"], "clipboard")
                cfg = md.ensure_mac_config(loaded, cfg_path)

            self.assertEqual(cfg["output_mode"], "clipboard")
            self.assertFalse(cfg["insert_at_cursor"])
            self.assertEqual(cfg["focus_shortcut"], "cmd+shift+n")
            self.assertEqual(cfg["focus_shortcut_delay_ms"], 400)

            disk = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(disk["output_mode"], "clipboard")
            self.assertEqual(disk["focus_shortcut"], "cmd+shift+n")
            self.assertIn("_output_mode_options", disk)

    def test_save_output_mode_persists_as_default(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.json"
            cfg_path.write_text(json.dumps({"hotkey": "right_option", "output_mode": "cursor"}), encoding="utf-8")
            md.save_output_mode("shortcut", cfg_path)
            disk = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(disk["output_mode"], "shortcut")
            self.assertTrue(disk["insert_at_cursor"])
            self.assertEqual(disk["hotkey"], "right_option")

            md.save_output_mode("clipboard", cfg_path)
            disk2 = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(disk2["output_mode"], "clipboard")
            self.assertFalse(disk2["insert_at_cursor"])


class MacKeySenderTests(unittest.TestCase):
    def test_quartz_press_shortcut_and_paste(self):
        q = FakeQuartz()
        sender = md.MacKeySender(quartz_mod=q)
        spec = md.parse_mac_shortcut("alt+s")
        sender.press_shortcut(spec, key_delay=0)
        sender.paste_cmd_v(key_delay=0)

        self.assertEqual(len(q.posted), 4)
        # Alt+S down, Alt+S up
        self.assertEqual(q.posted[0][1]["keycode"], 0x01)
        self.assertEqual(q.posted[0][1]["flags"], md._CG_FLAG_ALT)
        self.assertTrue(q.posted[0][1]["down"])
        self.assertFalse(q.posted[1][1]["down"])
        # Cmd+V down, Cmd+V up
        self.assertEqual(q.posted[2][1]["keycode"], 0x09)
        self.assertEqual(q.posted[2][1]["flags"], md._CG_FLAG_CMD)
        self.assertTrue(q.posted[2][1]["down"])
        self.assertFalse(q.posted[3][1]["down"])

    def test_quartz_type_text_chunks_and_newlines(self):
        q = FakeQuartz()
        sender = md.MacKeySender(quartz_mod=q)
        sender.type_text("A" * 25 + "\nNext line 🩺", char_delay=0)

        # First line: 25 chars -> 16 + 9 (4 events), Return (2 events), Second line: 12 UTF-16 units (2 events)
        down_events = [ev for _tap, ev in q.posted if ev["down"]]
        self.assertEqual(down_events[0]["unicode"], (16, "A" * 16))
        self.assertEqual(down_events[1]["unicode"], (9, "A" * 9))
        self.assertEqual(down_events[2]["keycode"], md._VK_RETURN)
        self.assertEqual(down_events[3]["unicode"], (12, "Next line 🩺"))

    def test_ctypes_fallback_releases_cf_objects(self):
        cg = FakeCtypesCG()
        sender = md.MacKeySender(cg_cf=(cg, cg))
        sender.press_shortcut(md.parse_mac_shortcut("alt+s"), key_delay=0)
        sender.type_text("Hi", char_delay=0)

        self.assertEqual(len(cg.posted), 4)
        # Every created src and event handle must be CFRelease'd
        self.assertEqual(set(cg.released), set(cg.events.keys()))


def _build_mac_gui_stubs(app_state):
    """Build lightweight AppKit/Foundation/rumps/objc stubs to exercise run_app() end-to-end."""
    # objc
    objc_mod = types.ModuleType("objc")
    objc_mod.super = super

    class FakeNSColor:
        @staticmethod
        def secondaryLabelColor():
            return "secondary"

    objc_mod.lookUpClass = lambda name: FakeNSColor if name == "NSColor" else object

    # Foundation
    foundation_mod = types.ModuleType("Foundation")

    class FakeNSObject:
        @classmethod
        def alloc(cls):
            return cls()

        def init(self):
            return self

    foundation_mod.NSObject = FakeNSObject

    # PyObjCTools.AppHelper
    pyobjc_pkg = types.ModuleType("PyObjCTools")
    apphelper_mod = types.ModuleType("PyObjCTools.AppHelper")
    apphelper_mod.callAfter = lambda fn, *a: fn(*a)
    pyobjc_pkg.AppHelper = apphelper_mod

    # ApplicationServices
    appsvc_mod = types.ModuleType("ApplicationServices")
    appsvc_mod.kAXTrustedCheckOptionPrompt = "AXTrustedCheckOptionPrompt"
    appsvc_mod.AXIsProcessTrusted = lambda: app_state["ax_trusted"]
    appsvc_mod.AXIsProcessTrustedWithOptions = lambda _opts: app_state["ax_trusted"]

    # AppKit
    appkit_mod = types.ModuleType("AppKit")
    appkit_mod.NSBackingStoreBuffered = 2
    appkit_mod.NSFloatingWindowLevel = 3
    appkit_mod.NSPasteboardTypeString = "public.utf8-plain-text"
    appkit_mod.NSMakeRect = lambda x, y, w, h: (x, y, w, h)

    class FakeView:
        def __init__(self, frame=None):
            self.frame = frame
            self.subviews = []
            self.mask = 0
            self.title = ""
            self.state = 0
            self.tag_val = 0
            self.target = None
            self.action = None
            self.string_val = ""

        @classmethod
        def alloc(cls):
            return cls()

        def initWithFrame_(self, frame):
            self.frame = frame
            return self

        def setFrame_(self, frame):
            self.frame = frame

        def setAutoresizingMask_(self, mask):
            self.mask = mask

        def addSubview_(self, view):
            self.subviews.append(view)

        def setHasVerticalScroller_(self, _v):
            pass

        def setDocumentView_(self, v):
            self.doc = v

        def setRichText_(self, _v):
            pass

        def setFont_(self, _v):
            pass

        def setAllowsUndo_(self, _v):
            pass

        def setTextColor_(self, _c):
            pass

        def setTitle_(self, t):
            self.title = t

        def setBezelStyle_(self, _s):
            pass

        def setKeyEquivalent_(self, _k):
            pass

        def setTarget_(self, t):
            self.target = t

        def setAction_(self, a):
            self.action = a

        def setButtonType_(self, _t):
            pass

        def setTag_(self, tag):
            self.tag_val = tag

        def tag(self):
            return self.tag_val

        def setState_(self, st):
            self.state = st

        def setStringValue_(self, s):
            self.string_val = s

        def setString_(self, s):
            self.string_val = s

        def string(self):
            return self.string_val

        @classmethod
        def labelWithString_(cls, s):
            v = cls()
            v.string_val = s
            return v

        @classmethod
        def radioButtonWithTitle_target_action_(cls, title, target, action):
            v = cls()
            v.title = title
            v.target = target
            v.action = action
            return v

    class FakePanel:
        def __init__(self):
            self.cv = FakeView()
            self.shown = 0
            self.min_size = None
            self.rect = None

        @classmethod
        def alloc(cls):
            return cls()

        def initWithContentRect_styleMask_backing_defer_(self, rect, *_a):
            self.rect = rect
            return self

        def setTitle_(self, _t):
            pass

        def setMinSize_(self, sz):
            self.min_size = sz

        def setLevel_(self, _l):
            pass

        def setFloatingPanel_(self, _v):
            pass

        def setHidesOnDeactivate_(self, _v):
            pass

        def setReleasedWhenClosed_(self, _v):
            pass

        def setBecomesKeyOnlyIfNeeded_(self, _v):
            pass

        def contentView(self):
            return self.cv

        def setFrameOrigin_(self, _o):
            pass

        def orderFrontRegardless(self):
            self.shown += 1

        def isKeyWindow(self):
            return app_state["panel_is_key"]

    class FakePasteboard:
        @classmethod
        def generalPasteboard(cls):
            return cls()

        def clearContents(self):
            pass

        def setString_forType_(self, text, _t):
            app_state["clipboard"] = text
            app_state["copy_calls"].append(text)

    class FakeWorkspace:
        @classmethod
        def sharedWorkspace(cls):
            return cls()

        def frontmostApplication(self):
            return types.SimpleNamespace(processIdentifier=lambda: app_state["frontmost_pid"])

    class FakeScreen:
        @classmethod
        def mainScreen(cls):
            return cls()

        def visibleFrame(self):
            return types.SimpleNamespace(
                origin=types.SimpleNamespace(x=0, y=0),
                size=types.SimpleNamespace(width=1440, height=900),
            )

    class FakeNSEvent:
        monitors = []

        @classmethod
        def addGlobalMonitorForEventsMatchingMask_handler_(cls, mask, handler):
            cls.monitors.append(("global", mask, handler))
            return ("global", mask, handler)

        @classmethod
        def addLocalMonitorForEventsMatchingMask_handler_(cls, mask, handler):
            cls.monitors.append(("local", mask, handler))
            return ("local", mask, handler)

        @classmethod
        def removeMonitor_(cls, _m):
            pass

    class FakeNSApp:
        @classmethod
        def sharedApplication(cls):
            return cls()

        def setActivationPolicy_(self, _p):
            pass

    appkit_mod.NSApplication = FakeNSApp
    appkit_mod.NSPanel = FakePanel
    appkit_mod.NSScrollView = FakeView
    appkit_mod.NSTextView = FakeView
    appkit_mod.NSButton = FakeView
    appkit_mod.NSTextField = FakeView
    appkit_mod.NSView = FakeView
    appkit_mod.NSWorkspace = FakeWorkspace
    appkit_mod.NSPasteboard = FakePasteboard
    appkit_mod.NSEvent = FakeNSEvent
    appkit_mod.NSFont = types.SimpleNamespace(systemFontOfSize_=lambda _sz: None)
    appkit_mod.NSSound = types.SimpleNamespace(soundNamed_=lambda _n: None)
    appkit_mod.NSScreen = FakeScreen

    # rumps
    rumps_mod = types.ModuleType("rumps")

    class FakeMenuItem:
        def __init__(self, title, callback=None):
            self.title = title
            self.callback = callback
            self.state = 0
            self.children = []

        def add(self, item):
            self.children.append(item)

        def clear(self):
            self.children.clear()

    class FakeTimer:
        def __init__(self, callback, interval):
            self.callback = callback
            self.interval = interval
            self.started = False

        def start(self):
            self.started = True

        def stop(self):
            self.started = False

    class FakeRumpsApp:
        def __init__(self, name, title="", quit_button=None):
            self.name = name
            self.title = title
            self.menu = []

        def run(self):
            app_state["app"] = self

    rumps_mod.App = FakeRumpsApp
    rumps_mod.MenuItem = FakeMenuItem
    rumps_mod.Timer = FakeTimer
    rumps_mod.quit_application = lambda: None

    return {
        "objc": objc_mod,
        "Foundation": foundation_mod,
        "PyObjCTools": pyobjc_pkg,
        "PyObjCTools.AppHelper": apphelper_mod,
        "ApplicationServices": appsvc_mod,
        "AppKit": appkit_mod,
        "rumps": rumps_mod,
    }


class MacAppWorkflowTests(unittest.TestCase):
    def _launch_app(self, initial_config):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        cfg_path = Path(self._td.name) / "config.json"
        fixes_path = Path(self._td.name) / "word_fixes.json"
        cfg_path.write_text(json.dumps(initial_config), encoding="utf-8")

        app_state = {
            "ax_trusted": True,
            "panel_is_key": False,
            "frontmost_pid": os.getpid() + 9999,
            "clipboard": "",
            "copy_calls": [],
            "app": None,
        }
        stubs = _build_mac_gui_stubs(app_state)
        quartz = FakeQuartz()

        p_cfg = mock.patch.object(md, "CONFIG_PATH", cfg_path)
        p_fix = mock.patch.object(md, "FIXES_PATH", fixes_path)
        p_tr = mock.patch.object(md, "Transcriber", lambda _c: types.SimpleNamespace(mode="MLX BF16 + LM", load=lambda: None))
        p_rec = mock.patch.object(md, "Recorder", lambda: types.SimpleNamespace())
        p_sleep = mock.patch.object(md.time, "sleep")
        p_mods = mock.patch.dict(sys.modules, stubs)
        p_thread = mock.patch.object(md.threading, "Thread", lambda *a, **kw: types.SimpleNamespace(start=lambda: None))

        for p in (p_cfg, p_fix, p_tr, p_rec, p_sleep, p_mods, p_thread):
            p.start()
            self.addCleanup(p.stop)

        md.run_app()
        app = app_state["app"]
        app.key_sender = md.MacKeySender(quartz_mod=quartz)
        app.boot(app.boot_timer)
        app.state = "idle"
        return app, cfg_path, app_state, quartz, p_sleep

    def test_done_in_cursor_mode_pastes_without_shortcut(self):
        app, _cfg, state, quartz, _sleep = self._launch_app({"output_mode": "cursor", "sounds": False})
        app.done("Patient reports normal appetite.")

        self.assertEqual(state["clipboard"], "Patient reports normal appetite.")
        self.assertEqual(len(quartz.posted), 2)
        self.assertEqual(quartz.posted[0][1]["keycode"], md._VK_V)
        self.assertEqual(quartz.posted[0][1]["flags"], md._CG_FLAG_CMD)
        self.assertIn("Inserted at cursor", app.panel.status.string_val)

    def test_done_in_shortcut_mode_sends_option_s_waits_then_pastes(self):
        app, _cfg, state, quartz, _sleep = self._launch_app({
            "output_mode": "shortcut",
            "focus_shortcut": "alt+s",
            "focus_shortcut_delay_ms": 300,
            "sounds": False,
        })
        md.time.sleep.reset_mock()
        app.done("Impression: Normal chest radiograph.")

        self.assertEqual(state["clipboard"], "Impression: Normal chest radiograph.")
        self.assertEqual(len(quartz.posted), 4)
        # First: Option+S
        self.assertEqual(quartz.posted[0][1]["keycode"], md._MAC_CHAR_KEYCODE_MAP["s"])
        self.assertEqual(quartz.posted[0][1]["flags"], md._CG_FLAG_ALT)
        # Then: Cmd+V
        self.assertEqual(quartz.posted[2][1]["keycode"], md._VK_V)
        self.assertEqual(quartz.posted[2][1]["flags"], md._CG_FLAG_CMD)
        # Delay waited
        sleep_args = [call.args[0] for call in md.time.sleep.call_args_list]
        self.assertIn(0.3, sleep_args)
        self.assertIn("Sent ⌥S & inserted", app.panel.status.string_val)

    def test_done_in_shortcut_mode_with_type_method(self):
        app, _cfg, state, quartz, _sleep = self._launch_app({
            "output_mode": "shortcut",
            "focus_shortcut": "cmd+shift+n",
            "insert_method": "type",
            "sounds": False,
        })
        app.done("Stable vitals.")

        self.assertEqual(state["clipboard"], "Stable vitals.")
        self.assertEqual(quartz.posted[0][1]["keycode"], md._MAC_CHAR_KEYCODE_MAP["n"])
        self.assertEqual(quartz.posted[0][1]["flags"], md._CG_FLAG_CMD | md._CG_FLAG_SHIFT)
        typed = [ev["unicode"][1] for _tap, ev in quartz.posted if ev["down"] and ev["unicode"]]
        self.assertEqual("".join(typed), "Stable vitals.")
        self.assertIn("Sent ⌘⇧N & inserted", app.panel.status.string_val)

    def test_done_in_clipboard_mode_sends_no_keys(self):
        app, _cfg, state, quartz, _sleep = self._launch_app({"output_mode": "clipboard", "sounds": False})
        app.done("Clipboard only text.")

        self.assertEqual(state["clipboard"], "Clipboard only text.")
        self.assertEqual(quartz.posted, [])
        self.assertIn("Copied to clipboard", app.panel.status.string_val)

    def test_set_output_mode_persists_and_syncs_panel_and_menu(self):
        app, cfg_path, _state, _quartz, _sleep = self._launch_app({"output_mode": "cursor", "sounds": False})
        self.assertEqual(app.panel.mode_radios["cursor"].state, 1)
        self.assertEqual(app.mode_cursor_item.state, 1)

        # Simulate clicking the Panel's "shortcut" radio button (tag 1)
        app.panel.selectOutputMode_(app.panel.mode_radios["shortcut"])
        self.assertEqual(app.output_mode, "shortcut")
        self.assertEqual(app.panel.mode_radios["shortcut"].state, 1)
        self.assertEqual(app.panel.mode_radios["cursor"].state, 0)
        self.assertEqual(app.mode_shortcut_item.state, 1)
        disk = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(disk["output_mode"], "shortcut")

        # Switch via menu callback to clipboard
        app.mode_clipboard_item.callback(None)
        self.assertEqual(app.output_mode, "clipboard")
        self.assertEqual(app.panel.mode_radios["clipboard"].state, 1)
        self.assertEqual(app.mode_clipboard_item.state, 1)
        disk2 = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(disk2["output_mode"], "clipboard")
        self.assertFalse(disk2["insert_at_cursor"])

    def test_external_config_edit_reloads_shortcut_and_ui(self):
        app, cfg_path, _state, _quartz, _sleep = self._launch_app({
            "output_mode": "cursor",
            "focus_shortcut": "alt+s",
            "sounds": False,
        })
        self.assertEqual(app.panel.mode_radios["shortcut"].title, "⌥S → Insert")

        disk = json.loads(cfg_path.read_text(encoding="utf-8"))
        disk["focus_shortcut"] = "cmd+shift+f"
        disk["output_mode"] = "shortcut"
        cfg_path.write_text(json.dumps(disk, indent=2) + "\n", encoding="utf-8")
        # Ensure mtime/size differs
        st = cfg_path.stat()
        os.utime(cfg_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

        self.assertTrue(app.sync_config_if_changed())
        self.assertEqual(app.output_mode, "shortcut")
        self.assertEqual(app.panel.mode_radios["shortcut"].title, "⌘⇧F → Insert")
        self.assertEqual(app.mode_shortcut_item.title, "Press ⌘⇧F, then insert")

    def test_self_focused_skips_shortcut_and_keeps_clipboard(self):
        app, _cfg, state, quartz, _sleep = self._launch_app({"output_mode": "shortcut", "sounds": False})
        state["panel_is_key"] = True
        app.done("Do not paste into self.")

        self.assertEqual(quartz.posted, [])
        self.assertEqual(state["clipboard"], "Do not paste into self.")
        self.assertIn("focus target app for ⌥S", app.panel.status.string_val)

    def test_accessibility_untrusted_falls_back_to_clipboard(self):
        app, _cfg, state, quartz, _sleep = self._launch_app({"output_mode": "cursor", "sounds": False})
        state["ax_trusted"] = False
        app.done("Need accessibility.")

        self.assertEqual(quartz.posted, [])
        self.assertEqual(state["clipboard"], "Need accessibility.")
        self.assertIn("allow Accessibility", app.panel.status.string_val)

    def test_invalid_shortcut_falls_back_to_clipboard(self):
        app, _cfg, state, quartz, _sleep = self._launch_app({
            "output_mode": "shortcut",
            "focus_shortcut": "alt+notakey",
            "sounds": False,
        })
        app.done("Fallback text.")

        self.assertEqual(quartz.posted, [])
        self.assertEqual(state["clipboard"], "Fallback text.")
        self.assertIn("Invalid focus_shortcut", app.panel.status.string_val)

    def test_hotkey_monitor_ignores_simulated_keys(self):
        app, _cfg, _state, _quartz, _sleep = self._launch_app({"output_mode": "cursor", "sounds": False})
        global_flags_handler = next(h for kind, mask, h in app.monitors if kind == "global" and mask == (1 << 12))
        app.toggle = mock.Mock()
        app._sending_keys = True
        ev_down = types.SimpleNamespace(keyCode=lambda: 61, modifierFlags=lambda: 0x40)
        ev_up = types.SimpleNamespace(keyCode=lambda: 61, modifierFlags=lambda: 0)
        global_flags_handler(ev_down)
        global_flags_handler(ev_up)
        app.toggle.assert_not_called()


if __name__ == "__main__":
    unittest.main()
