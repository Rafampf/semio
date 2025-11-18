# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=[],
    datas=[('intents.json', '.'), ('intentsH1.json', '.'), ('intentsH2.json', '.'), ('intentsH3.json', '.'), ('intentsH4.json', '.'), ('intentsH5.json', '.'), ('intentsH6.json', '.'), ('classes.pkl', '.'), ('base0_classes.pkl', '.'), ('base0_words.pkl', '.'), ('baseH1_classes.pkl', '.'), ('baseH1_words.pkl', '.'), ('baseH2_classes.pkl', '.'), ('baseH2_words.pkl', '.'), ('baseH3_classes.pkl', '.'), ('baseH3_words.pkl', '.'), ('baseH4_classes.pkl', '.'), ('baseH4_words.pkl', '.'), ('baseH5_classes.pkl', '.'), ('baseH5_words.pkl', '.'), ('baseH6_classes.pkl', '.'), ('baseH6_words.pkl', '.'), ('chatbotmodel.keras', '.'), ('chatbotmodelH1.keras', '.'), ('modelo0.keras', '.'), ('modeloH1.keras', '.'), ('modeloH2.keras', '.'), ('modeloH3.keras', '.'), ('modeloH4.keras', '.'), ('modeloH5.keras', '.'), ('modeloH6.keras', '.'), ('my.kv', '.'), ('*.png', '.'), ('*.jpg', '.')],
    hiddenimports=[],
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
    a.binaries,
    a.datas,
    [],
    name='main',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['hempocket.ico'],
)
