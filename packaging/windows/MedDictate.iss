; MedDictate Windows Installer (Inno Setup 6)
; Builds MedDictate-Setup-Windows.exe:
;   - Per-user install to %LocalAppData%\MedDictate (no admin UAC required)
;   - Detects NVIDIA GPU (CUDA cu128/cu124 BF16/FP32) vs CPU (lossless ONNX FP32)
;   - Optional Start-with-Windows & Force-CPU tasks
;   - Clean Start Menu, Desktop shortcuts, and Add/Remove Programs uninstaller

#ifndef AppVersion
  #define AppVersion "1.1.0"
#endif

[Setup]
AppId={{8F6E2A9B-4C31-4E57-A6B2-9D1C5E3A7F42}
AppName=MedDictate
AppVersion={#AppVersion}
AppPublisher=MedDictate
AppPublisherURL=https://github.com/johnyquest7/medDictate
AppSupportURL=https://github.com/johnyquest7/medDictate/issues
DefaultDirName={localappdata}\MedDictate
DefaultGroupName=MedDictate
AllowNoIcons=yes
LicenseFile=..\legal\INSTALLER_LICENSE.txt
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\..\dist
OutputBaseFilename=MedDictate-Setup-Windows
SetupIconFile=..\..\icon.ico
UninstallDisplayIcon={app}\icon.ico
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
DisableProgramGroupPage=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &Desktop shortcut"; GroupDescription: "Shortcuts:"
Name: "autostart"; Description: "Start MedDictate automatically when &Windows starts"; GroupDescription: "Startup:"; Flags: unchecked
Name: "forcecpu"; Description: "Force CPU + lossless ONNX Runtime (skip NVIDIA CUDA detection)"; GroupDescription: "Hardware Acceleration:"; Flags: unchecked

[Files]
Source: "..\..\meddictate.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\meddictate_win.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\medasr_mlx.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\requirements-windows.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\install.ps1"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\install.bat"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\icon.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\icon.png"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\legal\HAI_DEF_NOTICE.txt"; DestDir: "{app}"; DestName: "Notice"; Flags: ignoreversion
Source: "..\legal\INSTALLER_LICENSE.txt"; DestDir: "{app}"; DestName: "LICENSE_HAI_DEF.txt"; Flags: ignoreversion
Source: "..\..\tools\detect_hardware.py"; DestDir: "{app}\tools"; Flags: ignoreversion
Source: "..\..\tools\download_models.py"; DestDir: "{app}\tools"; Flags: ignoreversion
Source: "..\..\tools\export_onnx.py"; DestDir: "{app}\tools"; Flags: ignoreversion
Source: "..\..\tools\check_hf_access.py"; DestDir: "{app}\tools"; Flags: ignoreversion
Source: "..\..\tools\build_kenlm_windows.ps1"; DestDir: "{app}\tools"; Flags: ignoreversion
Source: "..\..\tools\kenlm_setup_patched.py"; DestDir: "{app}\tools"; Flags: ignoreversion
Source: "..\..\windows\wheels\*"; DestDir: "{app}\windows\wheels"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\MedDictate"; Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: """{app}\meddictate_win.py"""; WorkingDir: "{app}"; IconFilename: "{app}\icon.ico"; Comment: "MedDictate - local medical dictation"
Name: "{group}\Re-run Hardware Setup"; Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\install.ps1"" -NoShortcuts -Reconfigure -AcceptTerms -PauseOnExit"; WorkingDir: "{app}"; IconFilename: "{app}\icon.ico"
Name: "{group}\Uninstall MedDictate"; Filename: "{uninstallexe}"
Name: "{autodesktop}\MedDictate"; Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: """{app}\meddictate_win.py"""; WorkingDir: "{app}"; IconFilename: "{app}\icon.ico"; Comment: "MedDictate - local medical dictation"; Tasks: desktopicon
Name: "{userstartup}\MedDictate"; Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: """{app}\meddictate_win.py"""; WorkingDir: "{app}"; IconFilename: "{app}\icon.ico"; Tasks: autostart

[Run]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\install.ps1"" -NoShortcuts -AcceptTerms -PauseOnExit"; WorkingDir: "{app}"; StatusMsg: "Detecting hardware and configuring MedDictate (CUDA GPU or ONNX FP32 CPU)..."; Tasks: not forcecpu; Flags: waituntilterminated
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\install.ps1"" -NoShortcuts -Cpu -AcceptTerms -PauseOnExit"; WorkingDir: "{app}"; StatusMsg: "Configuring MedDictate for CPU + lossless ONNX Runtime..."; Tasks: forcecpu; Flags: waituntilterminated
Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: """{app}\meddictate_win.py"""; WorkingDir: "{app}"; Description: "Launch MedDictate now"; Flags: nowait postinstall skipifsilent unchecked

[UninstallDelete]
Type: filesandordirs; Name: "{app}\.venv"
Type: filesandordirs; Name: "{app}\models"
Type: filesandordirs; Name: "{app}\__pycache__"
Type: files; Name: "{app}\medasr_fp32.onnx"
Type: files; Name: "{app}\medasr_fp32.onnx.tmp"
Type: files; Name: "{app}\install.log"
Type: files; Name: "{app}\meddictate.log"
Type: files; Name: "{app}\selftest.txt"
