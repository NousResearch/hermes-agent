#!/usr/bin/env python3
"""Inline the banner, the wing and the fonts into card.html, writing a self-contained page to $OUT/card.html."""
import base64, os, re, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
BANNER = os.path.join(HERE, '..', '..', '..', 'public', 'img', 'hermes-agent-banner.png')
UA = {'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36'}
CSS = 'https://fonts.googleapis.com/css2?family=Oswald:wght@200..700&family=Mona+Sans:wdth,wght@75..125,200..900&family=DM+Mono:wght@400;500&display=block'


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA)).read()


def inline_font(match):
    return 'url(data:font/woff2;base64,' + base64.b64encode(get(match.group(1))).decode() + ')'


css = get(CSS).decode()
latin = '\n'.join(b for b in re.split(r'(?=/\* )', css) if b.startswith('/* latin */'))
faces = re.sub(r'url\((https://[^)]+)\)', inline_font, latin)


def uri(path, mime):
    return f'data:{mime};base64,' + base64.b64encode(open(path, 'rb').read()).decode()


html = open(os.path.join(HERE, 'card.html'), encoding='utf-8').read()
html = html.replace('<style>', '<style>' + faces + '\n', 1)
html = html.replace('__BANNER__', uri(BANNER, 'image/png'))
html = html.replace('__WING__', uri(os.path.join(HERE, 'wing-white.svg'), 'image/svg+xml'))
os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, 'card.html'), 'w', encoding='utf-8').write(html)
print('wrote', os.path.join(OUT, 'card.html'))
