import sys

raw = open('main.py', 'rb').read()

# BOM check
if raw[:3] == b'\xef\xbb\xbf':
    print("BOM: UTF-8 with BOM (0xEF BB BF)")
else:
    print("No BOM")

# Find every non-ASCII sequence and the line it's on
line_num = 1
i = 0
issues = []
while i < len(raw):
    b = raw[i]
    if b == 0x0A:
        line_num += 1
    if b > 127:
        # grab context bytes
        ctx = raw[max(0,i-10):i+20]
        issues.append((line_num, i, b, ctx))
    i += 1

print(f"Total non-ASCII byte positions: {len(issues)}")
print("\nFirst 20 problem locations:")
for ln, pos, byte, ctx in issues[:20]:
    try:
        ctx_str = ctx.decode('utf-8', errors='replace')
    except Exception:
        ctx_str = repr(ctx)
    print(f"  Line {ln:4d}  byte 0x{byte:02x}  context: {repr(ctx_str)}")
