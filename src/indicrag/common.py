from pathlib import Path
import json, hashlib, random, re, unicodedata
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'data'; PROC = DATA/'processed'; ART = ROOT/'artifacts'; RES = ROOT/'results'
C = json.loads((ROOT/'config.json').read_text(encoding='utf-8'))
for p in (PROC, ART, RES, DATA/'raw'): p.mkdir(parents=True, exist_ok=True)
def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f: return [json.loads(x) for x in f if x.strip()]
def write_jsonl(path, rows):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row, ensure_ascii=False, default=str)+'\n')
    tmp.replace(path)
def dump(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def load(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def uid(text): return hashlib.sha256(text.encode()).hexdigest()[:20]
def normalize(s): return ' '.join(unicodedata.normalize('NFKC',str(s)).casefold().split())
def tokens(s):
    # Preserve Indic combining marks and viramas (Python regex \w alone does not).
    s=normalize(s); out=[]; cur=''
    for ch in s:
        if unicodedata.category(ch)[0] in 'LMN': cur+=ch
        elif cur: out.append(cur); cur=''
    if cur: out.append(cur)
    return out
def seed_all():
    random.seed(C['seed'])
    import numpy as np
    np.random.seed(C['seed'])
    try:
        import torch
        torch.manual_seed(C['seed']); torch.cuda.manual_seed_all(C['seed'])
    except ImportError: pass
def language_guess(text):
    scripts={'hi':(0x900,0x97f),'bn':(0x980,0x9ff),'ta':(0xb80,0xbff),'te':(0xc00,0xc7f)}
    found=[k for k,(a,b) in scripts.items() if any(a<=ord(x)<=b for x in text)]
    if found: return ('hi_or_mr' if found[0]=='hi' else found[0])+('_mixed' if re.search(r'[A-Za-z]{2,}',text) else '')
    return 'en_or_romanized' # Do not pretend Latin script reliably distinguishes languages.
LANG={'en':'English','hi':'Hindi','bn':'Bengali','mr':'Marathi','ta':'Tamil','te':'Telugu'}
