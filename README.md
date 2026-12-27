# MedDictate

Local medical dictation using Google's [MedASR](https://huggingface.co/google/medasr) speech model and its 6-gram medical language model. Tap a key to start, tap again to stop, and the text appears at your cursor and on the clipboard.

**Everything runs on your computer.** Audio and transcripts are never sent anywhere, and transcripts are not written to the log. After the first install the Windows app runs fully offline.

> MedASR is not FDA-cleared. Proofread drug names, doses and dates before signing anything.

| Platform | Hotkey | Runs on | Speed (44-second sample) |
|---|---|---|---|
| Windows + NVIDIA GPU | Right Ctrl | CUDA + language model | ~0.3–0.5 s (RTX 3090) |
| Windows, no GPU | Right Ctrl | CPU + language model | ~8 s (laptop) |
| Mac (Apple Silicon) | Right Option | Apple GPU (MPS) + language model | ~0.4 s (M5 Pro) |

The installer picks the right build automatically.

---

## Before you install (all platforms)

MedASR is a gated model, so you need a free Hugging Face account:

1. Sign in at <https://huggingface.co> and click **Agree** on <https://huggingface.co/google/medasr>.
2. Create a **Read** token at <https://huggingface.co/settings/tokens>.

The installer asks for the token only if this computer isn't signed in yet. Paste it yourself; it is saved only in your user profile and never in this folder.

## Install on Windows 10/11

1. Download this repository (green **Code** button → Download ZIP, or `git clone`) to a folder such as `C:\Users\<you>\MedDictate`.
2. Double-click **`install.bat`**.

The installer:

- installs [uv](https://docs.astral.sh/uv/) and Python 3.12 into the folder (no system Python needed)
- detects an NVIDIA GPU (`nvidia-smi`) and installs **CUDA PyTorch**, or **CPU PyTorch** if there is none. Force CPU with `install.bat -Cpu`
- installs Transformers 5.x, the audio and tray packages, and **kenlm** from the prebuilt wheel in `windows/wheels` (PyPI has no Windows wheel)
- downloads MedASR (~420 MB) and runs a self-test
- adds **MedDictate** shortcuts to the Desktop and Start menu

Then start MedDictate from the Desktop shortcut. It loads in the system tray, and is ready when the tray tooltip says *Ready*.

GPU notes: any NVIDIA card from the RTX 20 series onward with a current driver works. The model uses well under 2 GB of video memory.

## Install on a Mac

1. Download or clone this repository, for example to `~/Applications/MedDictate`.
2. Double-click **`install.command`**. If macOS blocks it, right-click → Open. It installs the Xcode command-line tools if needed (run it again afterwards), then everything else, and copies a **MedDictate.command** launcher to the Desktop.
3. Double-click **MedDictate.command**. A 🎙 icon appears in the menu bar.
4. Allow **Microphone** when asked, and turn on **Terminal** under System Settings → Privacy & Security → **Accessibility** (called **Device Control and Data Access** in newer macOS) so the hotkey works in other apps. Then start MedDictate again.

## Using it

- **Tap the hotkey** (Windows: Right Ctrl, Mac: Right Option) to start, speak, and tap again to stop. A chord such as Ctrl+C does not trigger it.
- **Windows:** the text is inserted at the cursor in the app you're using (EHR, Word, browser) and also stays on the clipboard. A small pill at the bottom of the screen shows *Listening*, then *Transcribing*, then *Inserted*.
- **Mac:** the text is copied to the clipboard. Press ⌘V to paste.
- The floating window shows the last dictation, with **Start/Stop**, **Clear** and **Copy** buttons. The tray or menu-bar menu has the **last 10 dictations** under *Recent*.
- The microphone stays open in the background (Windows) and keeps the last 0.6 s of audio, so your first words are never clipped. That's why Windows shows the microphone-in-use icon while MedDictate is running.

### Fixing words it gets wrong

Open **`word_fixes.json`** (tray menu → *Edit word fixes* on Windows, or any text editor) and add a line for each mistake, *what it wrote*: *what you want*:

```json
{
  "zempic": "Ozempic",
  "sub-bound": "Zepbound",
  "type two diabetes": "type 2 diabetes"
}
```

Matching ignores case and works on whole words and phrases. Changes apply from the next dictation, with no restart needed. If fixes stop working after an edit, a missing comma or quote is the usual cause. The file is created on first run and is never overwritten by the installer or by updates. It is personal, so it's excluded from git.

To copy your fixes to another computer, copy `word_fixes.json` into that computer's MedDictate folder.

### Automatic cleanup

- Filler words (uh, um, uhm, hmm, erm) are removed.
- MedASR's punctuation tokens become real punctuation, and section headings (`FINDINGS:`, `IMPRESSION:`) start a new paragraph.
- Saying "period" or "comma" is **not** converted by default, because "postoperative period" would become "postoperative.". Set `spoken_punctuation` to `true` to change that.

### Settings (`config.json`, created on first run)

| Setting | Default | What it does |
|---|---|---|
| `hotkey_windows` | `right_ctrl` | Windows hotkey: `right_ctrl`, `right_alt`, `right_shift`, `scroll_lock`, `pause`, `f1`–`f24` |
| `hotkey` | `right_option` | Mac hotkey: `right_option`, `right_command`, `right_control`, `right_shift`, `fn` |
| `device` | `auto` | `auto` (`cuda` → Apple Silicon `mlx` → `mps` → `cpu`), or force `cuda`, `mlx`, `mps`, `cpu` |
| `precision` | `auto` | `auto` (lossless `bf16` on CUDA/MLX/MPS, `fp32` on CPU), or force `fp32`, `bf16`, `fp16` |
| `use_onnx_cpu` | `true` | CPU only: automatically use cached lossless `medasr_fp32.onnx` via ONNX Runtime when present |
| `stream_while_recording` | `true` | Pre-encode completed 20 s chunks in the background while you speak (same accuracy, much lower wait after Stop) |
| `use_language_model` | `true` | Google's 6-gram medical LM (~25% fewer word errors). `false` = faster plain decoding |
| `beam_width` | `auto` | LM search width: `auto` = 32 on CUDA/MLX, 8 otherwise. Higher is a little more accurate and slower |
| `insert_at_cursor` | `true` | Windows: put the text where the cursor is |
| `insert_method` | `paste` | Windows: `paste` (Ctrl+V), or `type` for apps that block pasting |
| `auto_copy` | `true` | Copy the text to the clipboard |
| `show_window` | `true` | Show the floating window after each dictation |
| `show_indicator` | `true` | Windows: the Listening/Transcribing pill |
| `preroll_seconds` | `0.6` | Windows: audio kept from just before the key press |
| `remove_fillers` | `true` | Remove uh/um |
| `spoken_punctuation` | `false` | Convert spoken "comma", "period", "new paragraph" |
| `sounds` | `true` | Start/stop/done sounds |
| `max_minutes` | `15` | Auto-stop after this long |
| `log_transcripts` | `false` | Keep this off so patient text never reaches the log |

Restart MedDictate after changing settings (word fixes don't need a restart).

## Updating

Pull or download the new files over the old folder, then run the installer again. It reuses the environment and the downloaded model, and keeps `config.json` and `word_fixes.json`.

## Troubleshooting

- **Check the install:** `.venv\Scripts\python.exe meddictate.py --selftest` (Mac: `.venv/bin/python meddictate.py --selftest`). The first line says the mode, e.g. `CUDA BF16 + LM`, `MLX BF16 + LM`, `CPU ONNX-FP32 + LM` or `MPS BF16 + LM`, and the result is saved to `selftest.txt`.
- **Export ONNX manually (CPU-only PCs):** `.venv\Scripts\python.exe meddictate.py --export-onnx` builds and verifies `medasr_fp32.onnx` (~20–25% faster CPU inference, 0% accuracy loss). `install.bat` runs this automatically on PCs without an NVIDIA GPU.
- **Log:** `meddictate.log` in the MedDictate folder.
- **Only "CPU" on a GPU PC:** update the NVIDIA driver, then run `install.bat` again.
- **No "+ LM":** kenlm didn't load. On Windows, install the Microsoft Visual C++ runtime (`winget install Microsoft.VCRedist.2015+.x64`) and run the installer again.
- **Hotkey does nothing in an app run as administrator:** Windows blocks input from normal apps into elevated ones.

### Building kenlm (Windows, advanced)

The wheel in `windows/wheels` is for Python 3.12 (64-bit), which the installer always uses. To build it for another Python, install Visual Studio 2022 Build Tools (C++) and a Windows SDK (`winget install Microsoft.WindowsSDK.10.0.26100`), then run `tools\build_kenlm_windows.ps1`. It uses a patched `setup.py` that builds with Ninja, because the upstream MSBuild path fails on many machines.

## Files

| File | Purpose |
|---|---|
| `meddictate.py` | Shared engine (model, fast CTC+LM decoder, background chunk streaming, cleanup, word fixes) and the Mac menu-bar app |
| `medasr_mlx.py` | Native Apple Silicon MLX backend (loads official `google/medasr` weights directly in BF16) |
| `meddictate_win.py` | Windows tray app (hotkey, warm microphone, indicator, insert at cursor) |
| `install.bat` / `install.ps1` | Windows installer (CUDA, or CPU + lossless ONNX Runtime export) |
| `install.command` / `MedDictate.command` | Mac installer (MLX on Apple Silicon) and launcher |
| `requirements-*.txt` | Package lists (PyTorch on Windows is chosen by the installer) |
| `windows/wheels/` | Prebuilt kenlm wheel for Windows, Python 3.12 |
| `tools/` | `export_onnx.py` (CPU ONNX exporter) and Windows kenlm build helper |
| `icon.ico`, `icon.png` | App icon |

## Credits

Speech model and language model: [Google MedASR](https://huggingface.co/google/medasr), used under its Health AI Developer Foundations terms. Decoding uses [kenlm](https://github.com/kpu/kenlm) (LGPL) with a fast CTC beam search matching Google's MedASR notebook.
