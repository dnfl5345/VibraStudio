# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_submodules
from PyInstaller.utils.hooks import collect_all
from PyInstaller.utils.hooks import copy_metadata

datas = [('rigs', 'rigs'), ('vibrastudio\\shaker\\vcs_bridge.ps1', 'vibrastudio\\shaker'), ('vibrastudio\\shaker\\cl3000_bridge.ps1', 'vibrastudio\\shaker')]
binaries = []
hiddenimports = ['pyqtgraph.opengl', 'mpl_toolkits.mplot3d']
datas += copy_metadata('nidaqmx')
datas += copy_metadata('nitypes')
datas += copy_metadata('hightime')
datas += copy_metadata('deprecation')
datas += copy_metadata('tzlocal')
hiddenimports += collect_submodules('nidaqmx')
hiddenimports += collect_submodules('OpenGL')
tmp_ret = collect_all('imageio_ffmpeg')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    ['run_app.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='VibraStudio',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['packaging\\vibrastudio.ico'],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='VibraStudio',
)
