import os
import sys
import PyInstaller.__main__

def build():
    print("Building Noha executable...")

    # PyInstaller needs to know about dynamically loaded skills to prevent them from being stripped.
    # `--collect-submodules noha.skills` forces it to bundle everything in that folder.
    
    args = [
        'main.py',
        '--name', 'Noha',
        '--onedir',          # Use onedir instead of onefile for faster startup
        '--windowed',        # No console window for the final app
        '--noconfirm',       # Overwrite existing build
        '--additional-hooks-dir', 'hooks',           # Use custom hooks
        '--collect-submodules', 'noha.skills',       # Include dynamic skills
        '--collect-all', 'customtkinter',            # Include CustomTkinter assets
        '--add-data', 'config/settings.json;config', # Include default settings
    ]

    print(f"Running PyInstaller with args: {args}")
    PyInstaller.__main__.run(args)
    print("Build complete. Output is in the 'dist' directory.")

if __name__ == "__main__":
    build()
