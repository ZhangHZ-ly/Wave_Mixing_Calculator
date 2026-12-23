"""
Builds static/cas_qwm.html (the cas_qwm API reference page, not kept in the repository) from the files of
cas_qwm_docs/, one tab per file; the server builds it on start when the page is missing or older (ensure_built).
To build it by hand: python build_docs.py
"""
import html
import keyword
import os
import posixpath
import re
from pathlib import Path

ROOT = Path(__file__).parent
SRC = ROOT / 'cas_qwm_docs'
OUT = ROOT / 'static' / 'cas_qwm.html'
GITHUB = 'https://github.com/ZhangHZ-ly/Wave_Mixing_Calculator/blob/main/'

# (file, tab key, tab label)
TABS = [
    ('README.md', 'overview', 'Overview'),
    ('op_pattern.md', 'op_pattern', 'Layer 1 · Patterns'),
    ('pattern_perturb.md', 'pattern_perturb', 'Layer 2 · PF & PE'),
    ('wave_mixing.md', 'wave_mixing', 'Layer 3 · Wave mixing'),
    ('fock_numerics.md', 'numerics', 'Fock numerics'),
    ('other_models.md', 'other', 'Other models'),
]
FILE_TAB = {f: k for f, k, _ in TABS}
SKIP = {'contents'}


def slug(text):
    s = re.sub(r'[^\w\- ]', '', text.lower().replace('`', ''))
    return s.replace(' ', '-')


def protect(s, keep):
    def put(x):
        keep.append(x)
        return f'\x00{len(keep) - 1}\x00'
    s = re.sub(r'`([^`]+)`', lambda m: put(f'<code>{html.escape(m.group(1), quote=False)}</code>'), s)
    s = re.sub(r'\$\$(.+?)\$\$', lambda m: put('\\[' + html.escape(m.group(1), quote=False) + '\\]'), s, flags=re.S)
    s = re.sub(r'\$([^$\n]+?)\$', lambda m: put('\\(' + html.escape(m.group(1), quote=False) + '\\)'), s)
    return s


def restore(s, keep):
    while '\x00' in s:
        s = re.sub(r'\x00(\d+)\x00', lambda m: keep[int(m.group(1))], s)
    return s


def link(m):
    """Links to the files of the reference go to their tab or heading, other repository files to GitHub."""
    text, url = m.group(1), m.group(2)
    file, _, anchor = url.partition('#')
    if file in FILE_TAB:
        url = '#' + (anchor or f'tab-{FILE_TAB[file]}')
    if url.startswith('#') or url.startswith('http'):
        ext = '' if url.startswith('#') else ' target="_blank" rel="noopener"'
        return f'<a href="{url}"{ext}>{text}</a>'
    url = posixpath.normpath(posixpath.join(SRC.name, url))
    if url.startswith('docs/'):  # not in the repository
        return text
    return f'<a href="{GITHUB}{url}" target="_blank" rel="noopener">{text}</a>'


def inline(s, keep=None):
    keep = [] if keep is None else keep
    s = html.escape(protect(s, keep), quote=False)
    s = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', link, s)
    s = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', s)
    s = re.sub(r'(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])', r'<i>\1</i>', s)
    return restore(s, keep)


def cells(row):
    keep = []

    def put(m):
        keep.append(m.group())
        return f'\x00{len(keep) - 1}\x00'
    s = re.sub(r'`[^`]+`|\$[^$]+\$', put, row.strip().strip('|'))
    return [re.sub(r'\x00(\d+)\x00', lambda m: keep[int(m.group(1))], c.strip()) for c in s.split('|')]


TOKEN = re.compile(r'(?P<com>#.*$)|(?P<str>[rbf]?"[^"]*"|[rbf]?\'[^\']*\')|(?P<num>\b\d+\.?\d*(?:e-?\d+)?j?\b)'
                   r'|(?P<name>[A-Za-z_]\w*)|(?P<other>.)')
KEYWORDS = set(keyword.kwlist) | {'True', 'False', 'None'}


def highlight(code):
    out = []
    for m in TOKEN.finditer(code):
        t = html.escape(m.group(), quote=False)
        kind = m.lastgroup
        if kind == 'name' and m.group() in KEYWORDS:
            out.append(f'<span class="k">{t}</span>')
        elif kind in ('com', 'str', 'num'):
            out.append(f'<span class="{kind[0]}">{t}</span>')
        else:
            out.append(t)
    return ''.join(out)


def code_block(lang, lines):
    if lang not in ('python', 'py', ''):
        body = html.escape('\n'.join(lines), quote=False)
        return f'<div class="code"><pre><code>{body}</code></pre></div>'
    session = any(l.startswith('>>>') for l in lines)
    rows = []
    for l in lines:
        if session and l[:4] in ('>>> ', '... ') or l in ('>>>', '...'):
            rows.append(f'<span class="in"><span class="pr">{l[:4]}</span>{highlight(l[4:])}</span>')
        elif session:
            rows.append(f'<span class="out">{html.escape(l, quote=False)}</span>')
        else:
            rows.append(f'<span class="in">{highlight(l)}</span>')
    return ('<div class="code"><button class="copy" title="Copy the code (without prompts and outputs)">Copy</button>'
            '<pre><code>' + '\n'.join(rows) + '</code></pre></div>')


LIST = re.compile(r'^(\s*)([-*]|\d+\.)\s+(.*)$')


def blocks(lines):
    out, i = [], 0
    while i < len(lines):
        ln = lines[i]
        if not ln.strip() or ln.strip() == '---':
            i += 1
        elif ln.startswith('```'):
            j = i + 1
            while not lines[j].startswith('```'):
                j += 1
            out.append(code_block(ln[3:].strip(), lines[i + 1:j]))
            i = j + 1
        elif re.match(r'^#{1,4}\s', ln):
            m = re.match(r'^(#+)\s+(.*)$', ln)
            lv, text = len(m.group(1)), m.group(2)
            out.append(f'<h{lv} id="{slug(text)}">{inline(text)}<a class="anchor" href="#{slug(text)}">#</a></h{lv}>')
            i += 1
        elif ln.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].startswith('|'):
                rows.append(cells(lines[i]))
                i += 1
            head = ''.join(f'<th>{inline(c)}</th>' for c in rows[0])
            body = ''.join('<tr>' + ''.join(f'<td>{inline(c)}</td>' for c in r) + '</tr>' for r in rows[2:])
            out.append(f'<div class="table"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')
        elif ln.startswith('>'):
            j = i
            while j < len(lines) and lines[j].startswith('>'):
                j += 1
            out.append('<div class="note">' + inline(' '.join(l.lstrip('> ').strip() for l in lines[i:j])) + '</div>')
            i = j
        elif LIST.match(ln):
            j, block = i, []
            while j < len(lines):
                l2 = lines[j]
                if LIST.match(l2) or (l2.startswith('  ') and l2.strip()):
                    block.append(l2)
                    j += 1
                elif not l2.strip() and j + 1 < len(lines) and lines[j + 1].startswith('  ') and lines[j + 1].strip():
                    block.append('')
                    j += 1
                else:
                    break
            out.append(make_list(block))
            i = j
        else:
            j, para = i, []
            while j < len(lines) and lines[j].strip() and not re.match(r'^(\||#{1,4}\s|```|>)', lines[j]) \
                    and not LIST.match(lines[j]):
                para.append(lines[j].strip())
                j += 1
            out.append('<p>' + inline(' '.join(para)) + '</p>')
            i = j
    return '\n'.join(out)


def make_list(block):
    m = LIST.match(block[0])
    ind = len(m.group(1))
    tag = 'ol' if m.group(2)[0].isdigit() else 'ul'
    items = []
    for l in block:
        m = LIST.match(l)
        if m and len(m.group(1)) == ind:
            items.append([m.group(3)])
        else:
            items[-1].append(l[ind:] if l.strip() else '')
    res = []
    for first, *rest in items:
        body = inline(first)
        if any(x.strip() for x in rest):
            d = min(len(x) - len(x.lstrip()) for x in rest if x.strip())
            body += '\n' + blocks([x[d:] for x in rest])
        res.append(f'<li>{body}</li>')
    return f'<{tag}>' + ''.join(res) + f'</{tag}>'


def demote(lines):
    """The headings one level down: the title of a file is a heading of the page."""
    out, in_code = [], False
    for ln in lines:
        if ln.startswith('```'):
            in_code = not in_code
        out.append('#' + ln if not in_code and re.match(r'^#{1,3}\s', ln) else ln)
    return out


def sections(lines):
    """(level, title, lines) of the parts starting at the h2 - h4 headings (level 1: the text before)."""
    parts, cur = [], [1, '', []]
    in_code = False
    for ln in lines:
        if ln.startswith('```'):
            in_code = not in_code
        m = None if in_code else re.match(r'^(#{2,4})\s+(.*)$', ln)
        if m:
            parts.append(cur)
            cur = [len(m.group(1)), m.group(2), []]
        cur[2].append(ln)
    parts.append(cur)
    return parts


def build():
    content, nav = {}, {}
    for file, key, _ in TABS:
        lines = (SRC / file).read_text(encoding='utf-8').splitlines()
        if key == 'overview':  # its title is that of the page; its text before the first section, the overview
            lines = ['## Overview'] + [l for l in lines if not l.startswith('# ')]
        else:
            lines = demote(lines)
        content[key], nav[key], skip = [], [], False
        for level, title, part in sections(lines):
            if level == 1:
                continue
            if level == 2:
                skip = slug(title) in SKIP
            if skip:
                continue
            if key == 'overview' and level == 2 and title == 'Overview':
                part = [l.replace('the [main README](../readme.md)', 'the web calculator') for l in part]
            content[key].append(blocks(part))
            nav[key].append((level, slug(title), inline(title.split(' — ')[0])))
    tabs_html, panels, navs = [], [], []
    for _, key, label in TABS:
        tabs_html.append(f'<button class="tab" data-tab="{key}">{label}</button>')
        panels.append(f'<section class="panel" id="tab-{key}">\n' + '\n'.join(content[key]) + '\n</section>')
        items = ''.join(f'<li class="l{lv}"><a href="#{sid}">{t}</a></li>' for lv, sid, t in nav[key])
        navs.append(f'<ul class="nav" data-tab="{key}">{items}</ul>')
    page = TEMPLATE.replace('{{TABS}}', '\n    '.join(tabs_html)).replace('{{NAV}}', '\n'.join(navs)) \
        .replace('{{PANELS}}', '\n'.join(panels))
    # written whole, so that a page served meanwhile (or built by another worker) is never partial
    tmp = OUT.with_name(f'{OUT.name}.{os.getpid()}.tmp')
    tmp.write_text(page, encoding='utf-8', newline='\n')
    os.replace(tmp, OUT)


def ensure_built():
    """Builds the page if it is missing or older than its source or this script."""
    try:
        sources = [*SRC.glob('*.md'), Path(__file__)]
        if OUT.exists() and OUT.stat().st_mtime >= max(p.stat().st_mtime for p in sources):
            return
        build()
    except OSError as e:
        print(f'cas_qwm.html not built: {e}')


TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>cas_qwm — Python API Reference</title>
<!-- generated by build_docs.py from cas_qwm_docs/; edit those files instead -->
<link rel="icon" type="image/svg+xml" href="favicon.svg">
<script>
window.addEventListener('error', function(e) {
  var t = e.target, url = t && (t.src || t.href);
  if (!url || url.indexOf('katex/') === -1 || url.indexOf('jsdelivr.net') !== -1) return;
  var cdn = url.replace(/.*katex\//, 'https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/');
  if (t.tagName === 'LINK') { t.href = cdn; return; }
  var s = document.createElement('script');
  s.src = cdn;
  s.onload = function() { window.renderMath && renderMath(); };
  document.head.appendChild(s);
}, true);
</script>
<link rel="stylesheet" href="katex/katex.min.css">
<script defer src="katex/katex.min.js"></script>
<script defer src="katex/contrib/auto-render.min.js" onload="window.renderMath && renderMath()"></script>
<style>
  :root { --primary: #2563eb; --text: #1e293b; --muted: #64748b; --border: #e2e8f0; --bg: #f8fafc; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color: var(--text);
         background: #fff; line-height: 1.6; font-size: 15px; }
  header { position: sticky; top: 0; z-index: 10; background: #fff; border-bottom: 1px solid var(--border); }
  .top { display: flex; align-items: center; gap: 1rem; padding: 0.6rem 1.5rem; }
  .top h1 { font-size: 1.2rem; margin: 0; white-space: nowrap; }
  .top h1 code { font-size: 1em; background: none; padding: 0; }
  .top .sub { color: var(--muted); font-size: 0.9rem; flex: 1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .search { position: relative; }
  .search input { width: 260px; padding: 0.35rem 0.6rem; border: 1px solid var(--border); border-radius: 6px; font-size: 0.9rem; }
  .results { position: absolute; right: 0; top: 110%; width: 420px; max-height: 60vh; overflow-y: auto; background: #fff;
             border: 1px solid var(--border); border-radius: 6px; box-shadow: 0 8px 20px rgba(0,0,0,0.1); display: none; }
  .results a { display: block; padding: 0.35rem 0.7rem; color: var(--text); text-decoration: none; font-size: 0.88rem; }
  .results a:hover, .results a.sel { background: #eff6ff; }
  .results .where { color: var(--muted); font-size: 0.8rem; margin-left: 0.4rem; }
  .tabs { display: flex; gap: 0.2rem; padding: 0 1.5rem; overflow-x: auto; }
  .tab { border: none; background: none; padding: 0.55rem 0.9rem; font-size: 0.92rem; font-weight: 600; color: #475569;
         cursor: pointer; border-bottom: 3px solid transparent; white-space: nowrap; }
  .tab:hover { color: var(--primary); }
  .tab.active { color: var(--primary); border-bottom-color: var(--primary); }
  .layout { display: flex; max-width: 1400px; margin: 0 auto; }
  aside { width: 270px; flex-shrink: 0; position: sticky; top: 92px; align-self: flex-start; max-height: calc(100vh - 92px);
          overflow-y: auto; padding: 1.2rem 0.5rem 2rem 1.5rem; border-right: 1px solid var(--border); }
  .nav { list-style: none; margin: 0; padding: 0; display: none; }
  .nav.active { display: block; }
  .nav li a { display: block; padding: 0.2rem 0.5rem; color: #334155; text-decoration: none; font-size: 0.88rem;
              border-left: 2px solid transparent; }
  .nav li.l2 a { font-weight: 600; margin-top: 0.5rem; }
  .nav li.l3 a { padding-left: 1.1rem; }
  .nav li.l4 a { padding-left: 2.2rem; font-size: 0.85em; }
  .nav li a:hover { color: var(--primary); }
  .nav li a.current { color: var(--primary); border-left-color: var(--primary); background: #eff6ff; }
  .nav code { background: none; padding: 0; font-size: 0.95em; }
  main { flex: 1; min-width: 0; padding: 1rem 2.5rem 4rem; }
  .panel { display: none; max-width: 980px; }
  .panel.active { display: block; }
  h2 { font-size: 1.6rem; margin: 1.6rem 0 0.6rem; padding-bottom: 0.3rem; border-bottom: 1px solid var(--border); }
  h3 { font-size: 1.2rem; margin: 2rem 0 0.5rem; }
  h4 { font-size: 1rem; margin: 1.3rem 0 0.4rem; }
  h2, h3, h4 { scroll-margin-top: 100px; }
  .anchor { margin-left: 0.4rem; color: #cbd5e1; text-decoration: none; font-weight: 400; visibility: hidden; }
  h2:hover .anchor, h3:hover .anchor, h4:hover .anchor { visibility: visible; }
  a { color: var(--primary); }
  code { font-family: SFMono-Regular, Consolas, "Liberation Mono", Menlo, monospace; font-size: 0.86em;
         background: #f1f5f9; padding: 1px 5px; border-radius: 4px; }
  .table { overflow-x: auto; margin: 0.7rem 0; }
  table { border-collapse: collapse; font-size: 0.9rem; }
  th, td { border: 1px solid var(--border); padding: 0.35rem 0.65rem; text-align: left; vertical-align: top; }
  th { background: var(--bg); }
  td:first-child code { white-space: nowrap; }
  .note { border-left: 4px solid #f59e0b; background: #fffbeb; padding: 0.5rem 0.9rem; margin: 0.7rem 0; border-radius: 0 6px 6px 0; }
  .code { position: relative; margin: 0.7rem 0; }
  .code pre { background: #f6f8fa; border: 1px solid var(--border); border-radius: 6px; padding: 0.7rem 0.9rem;
              overflow-x: auto; margin: 0; line-height: 1.45; }
  .code pre code { background: none; padding: 0; font-size: 0.84rem; }
  .code .pr { color: #94a3b8; user-select: none; }
  .code .out { color: #475569; }
  .code .k { color: #7c3aed; } .code .s { color: #047857; } .code .c { color: #94a3b8; font-style: italic; } .code .n { color: #b45309; }
  .copy { position: absolute; top: 0.4rem; right: 0.4rem; font-size: 0.75rem; padding: 0.15rem 0.5rem; border: 1px solid var(--border);
          background: #fff; border-radius: 4px; cursor: pointer; color: var(--muted); opacity: 0; transition: opacity 0.15s; }
  .code:hover .copy { opacity: 1; }
  .katex-display { overflow-x: auto; overflow-y: hidden; padding: 0.2rem 0; }
  @media (max-width: 900px) { aside { display: none; } main { padding: 1rem; } .top .sub { display: none; } }
</style>
</head>
<body>
<header>
  <div class="top">
    <h1><code>cas_qwm</code></h1>
    <span class="sub">Computer Algebra System for Quantum Wave Mixing — Python API reference</span>
    <div class="search">
      <input id="search" type="search" placeholder="Search names and sections" autocomplete="off" spellcheck="false">
      <div id="results" class="results"></div>
    </div>
  </div>
  <nav class="tabs">
    {{TABS}}
  </nav>
</header>
<div class="layout">
  <aside>
{{NAV}}
  </aside>
  <main>
{{PANELS}}
  </main>
</div>
<script>
function renderMath() {
  if (typeof renderMathInElement !== 'function' || renderMath.done) return;
  renderMath.done = true;
  renderMathInElement(document.querySelector('main'), {
    delimiters: [{left: '\\[', right: '\\]', display: true}, {left: '\\(', right: '\\)', display: false}],
    ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'], throwOnError: false
  });
}
document.addEventListener('DOMContentLoaded', renderMath);

const panels = [...document.querySelectorAll('.panel')];
function tabOf(el) { return el && el.closest('.panel')?.id.slice(4); }

function showTab(key) {
  document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b.dataset.tab === key));
  document.querySelectorAll('.nav').forEach(n => n.classList.toggle('active', n.dataset.tab === key));
  panels.forEach(p => p.classList.toggle('active', p.id === 'tab-' + key));
}

// the hash names a tab (#tab-key) or a heading, whose tab is shown
function route() {
  const id = decodeURIComponent(location.hash.slice(1));
  const el = id && document.getElementById(id);
  if (el && el.classList.contains('panel')) { showTab(id.slice(4)); window.scrollTo(0, 0); }
  else if (el && tabOf(el)) { showTab(tabOf(el)); el.scrollIntoView(); }
  else showTab('overview');
  spy();
}
window.addEventListener('hashchange', route);
document.querySelectorAll('.tab').forEach(b => b.addEventListener('click', () => { location.hash = 'tab-' + b.dataset.tab; }));

// the section in view is marked in the side navigation
function spy() {
  const nav = document.querySelector('.nav.active');
  if (!nav) return;
  let cur = null;
  for (const a of nav.querySelectorAll('a')) {
    const h = document.getElementById(a.getAttribute('href').slice(1));
    if (h && h.getBoundingClientRect().top < 140) cur = a;
  }
  cur = cur || nav.querySelector('a');
  nav.querySelectorAll('a').forEach(a => a.classList.toggle('current', a === cur));
}
window.addEventListener('scroll', spy, { passive: true });

document.addEventListener('click', e => {
  const b = e.target.closest('.copy');
  if (!b) return;
  const rows = [...b.parentElement.querySelectorAll('.in')].map(r => {
    const p = r.querySelector('.pr');
    return p ? r.textContent.slice(p.textContent.length) : r.textContent;
  });
  navigator.clipboard.writeText(rows.join('\n')).then(() => {
    b.textContent = 'Copied';
    setTimeout(() => { b.textContent = 'Copy'; }, 1200);
  });
});

// search over the headings and the names in the first column of the tables
const index = [];
for (const p of panels) {
  const label = document.querySelector(`.tab[data-tab="${p.id.slice(4)}"]`).textContent;
  let head = null;
  for (const el of p.querySelectorAll('h2, h3, h4, td:first-child')) {
    if (el.tagName !== 'TD') {
      head = el;
      index.push({ text: el.textContent.replace(/#$/, ''), id: el.id, where: label });
    } else if (head) {
      for (const c of el.querySelectorAll('code')) index.push({ text: c.textContent, id: head.id, where: head.textContent.replace(/#$/, '') });
    }
  }
}
const input = document.getElementById('search'), results = document.getElementById('results');
let sel = -1;
function search() {
  const q = input.value.trim().toLowerCase();
  results.innerHTML = '';
  sel = -1;
  if (!q) { results.style.display = 'none'; return; }
  const hits = index.filter(x => x.text.toLowerCase().includes(q))
    .sort((a, b) => a.text.toLowerCase().indexOf(q) - b.text.toLowerCase().indexOf(q)).slice(0, 40);
  for (const h of hits) {
    const a = document.createElement('a');
    a.href = '#' + h.id;
    a.textContent = h.text;
    const w = document.createElement('span');
    w.className = 'where';
    w.textContent = h.where;
    a.appendChild(w);
    results.appendChild(a);
  }
  results.style.display = hits.length ? 'block' : 'none';
}
input.addEventListener('input', search);
input.addEventListener('keydown', e => {
  const items = [...results.querySelectorAll('a')];
  if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
    e.preventDefault();
    sel = Math.max(0, Math.min(items.length - 1, sel + (e.key === 'ArrowDown' ? 1 : -1)));
    items.forEach((a, i) => a.classList.toggle('sel', i === sel));
  } else if (e.key === 'Enter' && items.length) {
    items[Math.max(sel, 0)].click();
  } else if (e.key === 'Escape') {
    input.value = ''; search();
  }
});
results.addEventListener('click', e => { if (e.target.closest('a')) { results.style.display = 'none'; input.blur(); } });
document.addEventListener('click', e => { if (!e.target.closest('.search')) results.style.display = 'none'; });

route();
</script>
</body>
</html>
'''

if __name__ == '__main__':
    build()
    print(f'{OUT.relative_to(ROOT)} written')
