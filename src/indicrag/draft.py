"""Generate review candidates, never paper-grade ground truth automatically."""
import argparse,random
from .common import *
from .llm import Generator,parse_json

def main(n):
    passages=read_jsonl(PROC/'passages.jsonl'); rng=random.Random(C['seed']); families={}
    for p in passages:
        if p['language']=='en': families.setdefault(p['family'],[]).append(p)
    if not families: raise RuntimeError('No English evidence')
    for items in families.values(): rng.shuffle(items)
    # Sample round-robin across families, allowing multiple distinct questions per passage.
    keys=sorted(families); gen=Generator(C['draft_model']); path=PROC/'qa_draft.jsonl'
    existing=read_jsonl(path) if path.exists() else []; groups={r['group_id'] for r in existing}
    for i in range(n):
        p=families[keys[i%len(keys)]][(i//len(keys))%len(families[keys[i%len(keys)]])]; gid=uid(p['passage_id']+str(i));
        if gid in groups: continue
        answerable=(i//len(keys))%5!=4
        instruction=('Write one farmer question with a short answer supported by the passage.' if answerable else 'Write a plausible agriculture question about information NOT present in the passage, such as a future event or a private farm measurement. Return answer UNANSWERABLE. It must later be checked against the full corpus.')
        prompt=f'{instruction} Use English. Preserve region and season. Return JSON with question and answer. Passage: {p["text"]}'
        base=parse_json(gen.generate([{'role':'user','content':prompt}],256)); q=base.get('question'); a=base.get('answer')
        if not isinstance(q,str) or not isinstance(a,str) or not q.strip() or not a.strip(): continue
        if answerable and normalize(a)=='unanswerable': continue
        if not answerable: a='UNANSWERABLE'
        variants=[('en','native',q,a)]
        for lang in C['languages'][1:]:
            for form in ['native','code_mixed']:
                task=f'Translate the question and answer to {LANG[lang]} in '+('native script' if form=='native' else 'natural Indic-English code-mixed Latin script')+'. Preserve meaning, quantities and units. Keep UNANSWERABLE unchanged. Return JSON with question and answer. '+json.dumps({'question':q,'answer':a},ensure_ascii=False)
                v=parse_json(gen.generate([{'role':'user','content':task}],256)); vq=v.get('question'); va=v.get('answer')
                if isinstance(vq,str) and isinstance(va,str) and vq.strip() and va.strip(): variants.append((lang,form,vq,va if answerable else 'UNANSWERABLE'))
        challenging = (not answerable) or bool(p.get('has_quantitative_units'))
        rows=[{'id':f'{gid}:{lang}:{form}','group_id':gid,'family':p['family'],'split_group':p.get('split_group',p['family']),'language':lang,'form':form,'question':qv,'answer':av,'answerable':answerable,'challenging':challenging,'gold_passage_ids':[p['passage_id']] if answerable else [],'evidence_language':p['language'],'review_required':True,'reviewed':False} for lang,form,qv,av in variants]
        existing.extend(rows); write_jsonl(path,existing); print(i+1,'/',n,'groups attempted;',len(rows),'variants saved',flush=True)
    dump(PROC/'draft_report.json',{'attempted_groups':n,'successful_groups':len({r['group_id'] for r in existing}),'total_variants':len(existing),'challenging_count':sum(1 for r in existing if r.get('challenging'))})
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--groups',type=int,default=C['draft_groups']); main(p.parse_args().groups)
