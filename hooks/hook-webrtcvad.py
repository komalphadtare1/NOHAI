"""
Custom PyInstaller hook for webrtcvad.
Bypasses a known bug in pyinstaller-hooks-contrib for this package
where it fails to import the hook module dynamically.
"""
from PyInstaller.utils.hooks import collect_dynamic_libs, collect_data_files

# webrtcvad is a compiled C extension, so we just need its binaries
binaries = collect_dynamic_libs("webrtcvad")
datas = collect_data_files("webrtcvad")
hiddenimports = ["webrtcvad"]
