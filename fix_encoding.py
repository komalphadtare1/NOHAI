import sys
import os

def clean_file(path):
    print(f"Cleaning {path}...")
    try:
        # Try to read as utf-8-sig (handles BOM)
        with open(path, 'rb') as f:
            raw = f.read()
            
        # Decode conservatively
        text = raw.decode('utf-8-sig', errors='replace')
        
        # Replace the literal replacement character \ufffd which Python parser hates sometimes
        # and the garbled box-drawing characters (which appeared as these)
        # Actually, let's just make sure the file is valid UTF-8.
        
        # Let's fix the header banner which had lots of garble
        # Noha headers often look like this:
        # """
        # main.py
        # -----
        # (box drawing stuff)
        # """
        
        # A safer way is to just strip out all non-ASCII characters from the entire file
        # EXCEPT maybe some useful ones. But for this project, ASCII is safest.
        # Actually, just replacing \ufffd with space or something should satisfy the parser.
        
        cleaned = text.replace('\ufffd', ' ')
        
        with open(path, 'w', encoding='utf-8') as f:
            f.write(cleaned)
            
        print(f"Cleaned {path} successfully.")
    except Exception as e:
        print(f"Error cleaning {path}: {e}")

if __name__ == "__main__":
    clean_file('main.py')
