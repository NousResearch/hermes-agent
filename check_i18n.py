import re
import json

def extract_keys_from_section(content, section_name):
    """Extract keys from a named section in a TS file."""
    # Find the section start
    start = content.find(section_name + ':')
    if start == -1:
        return []
    
    # Find matching closing brace by scanning
    i = start
    brace_count = 0
    in_string = False
    escape = False
    section_start = -1
    found_brace = False
    
    while i < len(content):
        c = content[i]
        if escape:
            escape = False
            i += 1
            continue
        if c == '\\':
            escape = True
            i += 1
            continue
        if c == '"' or c == "'":
            in_string = not in_string
        if not in_string:
            if c == '{':
                brace_count += 1
                if brace_count == 1 and section_start == -1:
                    section_start = i - 1  # position of the '{' itself
                if brace_count == 1:
                    found_brace = True
            elif c == '}':
                brace_count -= 1
                if brace_count == 0 and found_brace:
                    # Section ends at this brace
                    section = content[section_start:i+1]
                    keys = re.findall(r'^\s{2,4}(\w+):', section, re.MULTILINE)
                    return keys
        i += 1
    
    return []

# Read files
with open('apps/desktop/src/i18n/en.ts', 'r') as f:
    en_content = f.read()
with open('apps/desktop/src/i18n/tr.ts', 'r') as f:
    tr_content = f.read()

# Check connectorsPage
en_keys = extract_keys_from_section(en_content, 'connectorsPage')
tr_keys = extract_keys_from_section(tr_content, 'connectorsPage')

print("=" * 60)
print("CONNECTORS PAGE COMPARISON")
print("=" * 60)
print(f"en.ts keys: {len(en_keys)}")
print(f"tr.ts keys: {len(tr_keys)}")

if en_keys:
    missing = [k for k in en_keys if k not in tr_keys]
    extra = [k for k in tr_keys if k not in en_keys]
    print(f"\nMissing in tr.ts ({len(missing)}):")
    for k in missing:
        print(f"  - {k}")
    if extra:
        print(f"\nExtra in tr.ts ({len(extra)}):")
        for k in extra:
            print(f"  - {k}")
    if not missing and not extra:
        print("\nOK: Perfect match!")

# Check other top-level keys that might be related
print("\n" + "=" * 60)
print("TOP-LEVEL CHECK")
print("=" * 60)
for key_name in ['gatewayDevices', 'gatewayManagedUpdatesEmpty', 'messaging', 'messages', 'chat']:
    en_has = key_name + ':' in en_content
    tr_has = key_name + ':' in tr_content
    print(f"  {key_name}: en={'✓' if en_has else '✗'} tr={'✓' if tr_has else '✗'}")
