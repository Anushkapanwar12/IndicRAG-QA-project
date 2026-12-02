import argparse,csv,io,re,random,os,hashlib
from datetime import date
from .common import *

def collect():
    import requests
    from bs4 import BeautifulSoup
    from pypdf import PdfReader
    passages=[]; report=[]; seen=set()
    for s in csv.DictReader((DATA/'sources.csv').open(encoding='utf-8')):
        try:
            ext='.pdf' if s['kind']=='pdf' else '.html'; path=DATA/'raw'/(s['doc_id']+ext)
            if not path.exists():
                r=requests.get(s['url'],timeout=(15,180),headers={'User-Agent':'IndicRAG-QA academic research/1.0'}); r.raise_for_status(); path.write_bytes(r.content)
            raw=path.read_bytes()
            if s['kind']=='pdf':
                pages=[(i+1,p.extract_text() or '') for i,p in enumerate(PdfReader(io.BytesIO(raw)).pages)]
            else:
                soup=BeautifulSoup(raw,'html.parser')
                for x in soup(['script','style','nav','footer','header']): x.decompose()
                pages=[(1,' '.join(soup.stripped_strings))]
            n=0
            for page,text in pages:
                words=text.split(); step=C['chunk_words']-C['overlap_words']
                for start in range(0,len(words),step):
                    t=' '.join(words[start:start+C['chunk_words']]); key=uid(normalize(t))
                    if len(t)<150 or key in seen: continue
                    seen.add(key); pid=f"{s['doc_id']}:p{page}:w{start}"
                    passages.append({**s,'passage_id':pid,'page':page,'text':t,'retrieved_on':str(date.today()),'source_sha256':hashlib.sha256(raw).hexdigest()}); n+=1
                    if start+C['chunk_words']>=len(words): break
            if not n: raise ValueError('No usable text; scanned PDF may require manual OCR and review')
            report.append({'source':s['doc_id'],'passages':n,'status':'ok'})
        except Exception as e: report.append({'source':s['doc_id'],'status':'failed','error':str(e)})
    dump(PROC/'source_report.json',report)
    if not passages: raise RuntimeError('No sources collected. Check source_report.json; place downloaded files under data/raw.')
    write_jsonl(PROC/'passages.jsonl',passages); print('Passages:',len(passages),'sources:',report)

def auxiliary():
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    import itertools
    out=[]; report=[]; diagnostic=[]
    for lang in C['languages']:
        try:
            ds=load_dataset('ai4bharat/Indic-Rag-Suite',lang,split='train',streaming=True)
            count=0
            for r in itertools.islice(ds,C['aux_per_language']):
                if all(r.get(x) for x in ['question','answer','paragraph']):
                    out.append({'question':r['question'],'answer':r['answer'],'text':r['paragraph'],'language':lang,'source':'Indic-Rag-Suite','url':r.get('url'),'group':str(r.get('wiki_id'))}); count+=1
            report.append({'source':'Indic-Rag-Suite','language':lang,'rows':count})
        except Exception as e: report.append({'source':'Indic-Rag-Suite','language':lang,'error':str(e)})
        if lang=='en': continue
        try:
            path=hf_hub_download('ai4bharat/IndicQA',f'data/indicqa.{lang}.json',repo_type='dataset')
            obj=load(path)
            if isinstance(obj,dict): obj=obj.get('data',obj)
            for item in obj:
                for p in item.get('paragraphs',[item]):
                    for q in p.get('qas',[]):
                        ans=q.get('answers',[]); ans=[x['text'] for x in ans if x.get('text')]
                        if ans: diagnostic.append({'question':q['question'],'answer':ans[0],'text':p['context'],'language':lang,'source':'IndicQA','id':q.get('id')})
            report.append({'source':'IndicQA','language':lang,'rows_total':len(diagnostic)})
        except Exception as e: report.append({'source':'IndicQA','language':lang,'error':str(e)})
    write_jsonl(PROC/'aux_train.jsonl',out); write_jsonl(PROC/'indicqa_diagnostic.jsonl',diagnostic); dump(PROC/'aux_report.json',report); print(report)

def kcc():
    # Official data.gov.in API: obtain resource UUID and key from the resource page. Optional local CSV files.
    import requests
    rows=[]
    for path in (DATA/'raw').glob('kcc*.csv'):
        with path.open(encoding='utf-8-sig',errors='replace') as f: rows.extend(csv.DictReader(f))
    resource=os.environ.get('KCC_RESOURCE_ID'); key=os.environ.get('DATA_GOV_IN_API_KEY')
    if resource and key:
        for offset in range(0,5000,100):
            r=requests.get(f'https://api.data.gov.in/resource/{resource}',params={'api-key':key,'format':'json','offset':offset,'limit':100},timeout=60); r.raise_for_status(); records=r.json().get('records',[])
            rows.extend(records)
            if len(records)<100: break
    questions=[]; seen=set()
    for r in rows:
        cols={re.sub(r'[^a-z]','',k.lower()):v for k,v in r.items() if k}
        q=cols.get('querytext') or cols.get('farmerquery') or cols.get('question') or cols.get('query') or ''
        q=re.sub(r'\b\d{10,}\b|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}','[REDACTED]',str(q)).strip()
        if q and normalize(q) not in seen:
            seen.add(normalize(q)); questions.append({'question':q,'crop':cols.get('crop',''),'source':'KCC','review_required':True})
    write_jsonl(PROC/'kcc_questions_private.jsonl',questions); print('KCC question patterns:',len(questions),'Review personal data before use. Not evidence.')

def external():
    from datasets import load_dataset
    rows=[]; report=[]
    for lang in ['English','Hindi','Bengali','Marathi','Tamil','Telugu']:
        try:
            ds=load_dataset('sthanika-ai/Indic-KCC-Agri-Advisory-Benchmark',lang,split='test')
            rows.extend(dict(x) for x in ds); report.append({'config':lang,'rows':len(ds)})
        except Exception as e: report.append({'config':lang,'error':str(e)})
    write_jsonl(PROC/'indic_kcc_external.jsonl',rows); dump(PROC/'external_report.json',report); print(report)

def split(allow_draft=False):
    rows=read_jsonl(PROC/('qa_draft.jsonl' if allow_draft else 'qa_reviewed.jsonl'))
    passages={p['passage_id']:p for p in read_jsonl(PROC/'passages.jsonl')}; groups={}; by_family={}; seen=set(); questions={}
    use_split_group=len({p.get('family') for p in passages.values()})<3
    for r in rows:
        if not allow_draft and r.get('reviewed') is not True: continue
        assert isinstance(r['answerable'],bool), 'answerable must be JSON boolean'
        assert r['id'] not in seen, 'Duplicate QA ID'; seen.add(r['id'])
        nq=normalize(r['question']); assert nq not in questions or questions[nq]==r['group_id'], 'Duplicate question across groups'; questions[nq]=r['group_id']
        gold=r['gold_passage_ids']; assert bool(gold)==r['answerable']; assert all(p in passages for p in gold)
        grp_key=(passages[gold[0]].get('split_group') or r['family']) if (use_split_group and gold) else r.get('split_group',r['family'])
        if gold and not use_split_group: assert all(passages[p]['family']==r['family'] for p in gold), 'Family mismatch'
        assert r['question'].strip() and (not r['answerable'] or r['answer'].strip())
        g=r['group_id']; assert g not in groups or groups[g]==grp_key; groups[g]=grp_key; by_family.setdefault(grp_key,[]).append(r)
    if len(by_family)<3: raise ValueError('Need at least three independent source groups for document-grouped splits')
    # Greedy balancing by group counts, with deterministic tie-breaking; all variants and document editions stay together.
    rng=random.Random(C['seed']); fs=list(by_family); rng.shuffle(fs); fs.sort(key=lambda f:len(by_family[f]),reverse=True)
    targets={'train':.70,'val':.15,'test':.15}; buckets={k:[] for k in targets}; total=sum(map(len,by_family.values()))
    for i,f in enumerate(fs):
        empty=[k for k in buckets if not buckets[k]]
        choices=empty if len(fs)-i==len(empty) else list(buckets)
        k=max(choices,key=lambda x:targets[x]*total-len(buckets[x])); buckets[k].extend(by_family[f])
    for k,v in buckets.items():
        if {r['answerable'] for r in v}!={True,False}: raise ValueError(f'{k} needs both labels; add reviewed examples in its families')
        write_jsonl(PROC/f'{k}.jsonl',v)
    from collections import Counter
    lang_dist={k:dict(Counter(r['language'] for r in v)) for k,v in buckets.items()}
    form_dist={k:dict(Counter(r.get('form','native') for r in v)) for k,v in buckets.items()}
    dump(PROC/'split_report.json',{'draft_only':allow_draft,'sizes':{k:len(v) for k,v in buckets.items()},'families':{k:sorted({r['family'] for r in v}) for k,v in buckets.items()},'unique_groups':{k:len({r['group_id'] for r in v}) for k,v in buckets.items()},'language_distribution':lang_dist,'form_distribution':form_dist})
    print(load(PROC/'split_report.json'))

def validate_kcc_and_external():
    kcc_path=PROC/'kcc_questions_private.jsonl'; ext_path=PROC/'indic_kcc_external.jsonl'
    kcc_rows=read_jsonl(kcc_path) if kcc_path.exists() else []
    ext_rows=read_jsonl(ext_path) if ext_path.exists() else []
    ext_qs={normalize(r.get('question') or r.get('QueryText') or '') for r in ext_rows}
    cleaned=[]; seen=set(); overlaps=0; pii_redacted=0
    for r in kcc_rows:
        q=str(r.get('question',''))
        q2=re.sub(r'\b\d{10,}\b|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}','[REDACTED]',q).strip()
        if q2!=q: pii_redacted+=1
        nq=normalize(q2)
        if not nq or nq in seen: continue
        if nq in ext_qs: overlaps+=1; continue
        seen.add(nq); cleaned.append({**r,'question':q2,'is_evidence':False})
    if cleaned and len(cleaned)!=len(kcc_rows): write_jsonl(kcc_path,cleaned)
    rep={'kcc_total_clean':len(cleaned),'external_total':len(ext_rows),'overlaps_removed':overlaps,'pii_redacted':pii_redacted}
    dump(PROC/'kcc_validation_report.json',rep); return rep

def verify_splits():
    splits={k:read_jsonl(PROC/f'{k}.jsonl') for k in ['train','val','test'] if (PROC/f'{k}.jsonl').exists()}
    if len(splits)<3: return {'status':'incomplete','splits':list(splits)}
    seen_groups={}; seen_sg={}; seen_qs={}; seen_gold={}; leaks=[]
    for k,rows in splits.items():
        for r in rows:
            for val,store,name in [(r['group_id'],seen_groups,'group_id'),(r.get('split_group',r['family']),seen_sg,'split_group'),(normalize(r['question']),seen_qs,'question')]:
                if val in store and store[val]!=k: leaks.append(f'{name}:{val} in {store[val]} and {k}')
                store[val]=k
            for pid in r.get('gold_passage_ids',[]):
                if pid in seen_gold and seen_gold[pid]!=k: leaks.append(f'gold_passage:{pid} in {seen_gold[pid]} and {k}')
                seen_gold[pid]=k
    rep={'status':'ok' if not leaks else 'leakage_detected','leak_count':len(leaks),'leaks':leaks[:20]}
    dump(PROC/'leakage_report.json',rep)
    if leaks: raise RuntimeError(f'Dataset leakage detected: {leaks[:5]}')
    return rep

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['collect','auxiliary','kcc','external','split']); p.add_argument('--allow-draft',action='store_true'); a=p.parse_args(); split(a.allow_draft) if a.action=='split' else globals()[a.action]()
