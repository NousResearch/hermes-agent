import re

with open('apps/desktop/src/i18n/en.ts', 'r') as f:
    en = f.read()

# Simple approach: just find all top-level keys
# The en object starts at 'export const en: Translations = {'
start = en.find('export const en: Translations = {')
if start == -1:
    print('Marker not found')
    exit()

# Find the opening brace
brace_pos = en.find('{', start)
print(f'Brace at offset {brace_pos}, total length {len(en)}')

# Just extract the top-level keys using a simpler regex approach
# Look for lines that start with 2 spaces and have a key:
# This catches direct properties of the en object
lines = en[brace_pos:].split('\n')
keys = []
for line in lines[:2000]:  # limit to first 2000 lines
    m = re.match(r'^  (\w+):', line)
    if m:
        keys.append(m.group(1))
    elif line.strip() == '}' and len(line) < 20:
        break

print(f'\nTop-level keys found: {len(keys)}')
print('Sample:', keys[:50])

# Read tr.ts
with open('apps/desktop/src/i18n/tr.ts', 'r') as f:
    tr = f.read()

# Extract keys from trOverrides
tr_start = tr.find('export const trOverrides')
tr_brace = tr.find('{', tr_start)
tr_lines = tr[tr_brace:].split('\n')
tr_keys = []
for line in tr_lines[:500]:
    m = re.match(r'^  (\w+):', line)
    if m:
        tr_keys.append(m.group(1))
    elif line.strip() == '}' and len(line) < 20:
        break

print(f'\ntr.ts top-level keys: {len(tr_keys)}')
print('Sample:', tr_keys)

missing = [k for k in keys if k not in tr_keys]
print(f'\nMissing keys ({len(missing)}):')
for k in sorted(missing):
    print(f'  {k}')
