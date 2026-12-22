#define MyAppName "DMIT"
#define MyAppFullName "DMIT - Don't Make Me Input Twice"
#define MyAppVersion "0.2.0-alpha.1"
#define MyAppPublisher "chengyongru"
#define MyAppURL "https://github.com/chengyongru/dmit"

[Setup]
AppId={{6B4A8D12-5F3E-4C91-9A2B-D017F4E8C310}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppFullName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
DefaultDirName={autopf}\DMIT
DefaultGroupName=DMIT
LicenseFile=..\LICENSE
OutputDir=..\dist
OutputBaseFilename=dmit_{#MyAppVersion}_x64-setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=admin
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayName={#MyAppFullName}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Dirs]
Name: "{commonappdata}\DMIT"

[Files]
Source: "..\target\release\dmit_tsf.dll"; DestDir: "{app}"; Flags: ignoreversion restartreplace uninsrestartdelete
Source: "..\target\release\dmit_tsf_x86.dll"; DestDir: "{app}"; Flags: ignoreversion restartreplace uninsrestartdelete
Source: "..\target\release\dmit-workbench.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\target\release\dmit-ctl.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\data\dmit_lexicon.bin"; DestDir: "{app}\data"; Flags: ignoreversion
Source: "..\data\dmit_microlm_int8.bin"; DestDir: "{app}\data"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\THIRD_PARTY_NOTICES.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\DMIT Workbench"; Filename: "{app}\dmit-workbench.exe"
Name: "{group}\Uninstall DMIT"; Filename: "{uninstallexe}"

[Run]
; Grant ALL APPLICATION PACKAGES (UWP / Windows 11 Terminal / Notepad) read & execute access
Filename: "{sys}\icacls.exe"; Parameters: """{app}"" /grant ""*S-1-15-2-1:(OI)(CI)(RX)"" /T /Q"; Flags: runhidden waituntilterminated
; Grant Authenticated Users Modify and ALL APPLICATION PACKAGES (UWP) Read & Execute on C:\ProgramData\DMIT for mode IPC
Filename: "{sys}\icacls.exe"; Parameters: """{commonappdata}\DMIT"" /grant ""*S-1-5-11:(OI)(CI)(M)"" /grant ""*S-1-15-2-1:(OI)(CI)(RX)"" /Q"; Flags: runhidden waituntilterminated
; Register 64-bit and 32-bit (WOW64) Windows 11 TSF Text Input Processor
Filename: "{sys}\regsvr32.exe"; Parameters: "/s ""{app}\dmit_tsf.dll"""; Flags: runhidden waituntilterminated
Filename: "{syswow64}\regsvr32.exe"; Parameters: "/s ""{app}\dmit_tsf_x86.dll"""; Flags: runhidden waituntilterminated
; Optional quick launch of the typing testbed right after install
Filename: "{app}\dmit-workbench.exe"; Description: "Launch DMIT Workbench (Typing Testbed)"; Flags: nowait postinstall skipifsilent

[UninstallRun]
Filename: "{syswow64}\regsvr32.exe"; Parameters: "/u /s ""{app}\dmit_tsf_x86.dll"""; Flags: runhidden waituntilterminated; RunOnceId: "UnregisterDmitTsf32"
Filename: "{sys}\regsvr32.exe"; Parameters: "/u /s ""{app}\dmit_tsf.dll"""; Flags: runhidden waituntilterminated; RunOnceId: "UnregisterDmitTsf"
