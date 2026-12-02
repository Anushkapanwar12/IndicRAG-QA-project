import argparse,gc,time,json,re
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from .common import *
from .metrics import retrieval_metrics,qa_metrics
from .retrieval import Retrieval,build
from .llm import Generator,messages,answer_parse,UNANSWERABLE
METHODS=['tfidf','bm25','minilm','muril','indicbert','e5','bge','e5_ft','hybrid_e5','hybrid_e5_ft','hybrid_e5_ft_rerank']
def release():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    except ImportError: pass

def retrieve(methods,device):
    val=read_jsonl(PROC/'val.jsonl'); test=read_jsonl(PROC/'test.jsonl'); out=[]; selection=[]
    (ART/'calibration').mkdir(exist_ok=True)
    for method in methods:
        print('Retrieval',method,flush=True); r=Retrieval(method,device); temp=[]
        for split,rows in [('val',val),('test',test)]:
            for q in rows:
                result=r.search(q['question'],C['max_k']); ranked=[p['passage_id'] for p in result['passages']]; gold=q['gold_passage_ids']
                temp.append({**q,'split':split,'method':method,'ranked':ranked,'features':result['features'],'retrieval_ms':result['latency_ms'],**retrieval_metrics(ranked,gold)})
        # Calibrate using validation only. Positive iff query is answerable and top-k actually includes evidence.
        vs=[x for x in temp if x['split']=='val']; X=[x['features'] for x in vs]; y=[int(bool(set(x['ranked'][:C['top_k']])&set(x['gold_passage_ids']))) for x in vs]
        if len(set(y))==2:
            clf=LogisticRegression(max_iter=1000,class_weight='balanced').fit(X,y); pr=clf.predict_proba(X)[:,1]; threshold=max(np.linspace(.05,.95,91),key=lambda t:f1_score(y,pr>=t,zero_division=0)); joblib.dump((clf,float(threshold)),ART/'calibration'/f'{method}.joblib')
        else:
            # Constant confidence means validation cannot distinguish evidence presence; visibly flag.
            clf=None; threshold=.5; joblib.dump((None,float(y[0])),ART/'calibration'/f'{method}.joblib')
        for x in temp: x['evidence_probability']=float(clf.predict_proba([x['features']])[0,1]) if clf is not None else float(y[0]); x['gate']=bool(x['evidence_probability']>=threshold)
        selection.append({'method':method,'validation_mrr':float(np.mean([x['MRR'] for x in vs if x['answerable']])),'validation_recall5':float(np.mean([x['Recall@5'] for x in vs if x['answerable']])),'constant_gate':clf is None}); out.extend(temp); write_jsonl(RES/'retrieval.jsonl',out); del r; release()
    chosen=max(selection,key=lambda x:(x['validation_recall5'],x['validation_mrr'])); dump(ART/'retrieval_selection.json',chosen); dump(RES/'retrieval_selection.json',selection); print('Selected using validation:',chosen)


class Verifier:

    def __init__(self, device="cpu"):
        import torch
        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification
        )

        self.torch = torch
        self.device = device

        self.t = AutoTokenizer.from_pretrained(C["nli"])

        self.m = AutoModelForSequenceClassification \
            .from_pretrained(C["nli"]).to(device).eval()

        ids = [
            int(k)
            for k, v in self.m.config.id2label.items()
            if "entail" in v.lower()
        ]

        if not ids:
            raise ValueError("NLI entailment label missing")

        self.entail = ids[0]

        print("NLI labels:", self.m.config.id2label, flush=True)

    def score(self, claim, passage):

        inputs = self.t(
            passage,
            claim,
            return_tensors="pt",
            truncation="only_first",
            max_length=512
        ).to(self.device)

        with self.torch.inference_mode():
            logits = self.m(**inputs).logits
            probabilities = logits.softmax(-1)

        return float(probabilities[0, self.entail])

    def split_claims(self, answer):

        # Protect common abbreviations.
        answer = re.sub(
            r"\be\.g\.",
            "for example",
            answer,
            flags=re.IGNORECASE
        )

        answer = re.sub(
            r"\bi\.e\.",
            "that is",
            answer,
            flags=re.IGNORECASE
        )

        # Preserve decimals such as 0.5 and 2.75.
        claims = re.split(
            r"(?<=[.!?।])\s+|\n+",
            answer
        )

        return [
            claim.strip()
            for claim in claims
            if claim.strip()
        ]

    def check(self, answer, citations, ctx):

        ids = {
            p["passage_id"]: p
            for p in ctx
        }

        valid = (
            bool(citations)
            and all(x in ids for x in citations)
        )

        if not valid:
            return {
                "citation_valid": False,
                "nli_support": 0.0,
                "verified": False
            }

        claims = self.split_claims(answer)
        scores = []

        for claim in claims:

            passage_scores = [
                self.score(claim, ids[x]["text"])
                for x in citations
            ]

            best_score = max(passage_scores, default=0.0)
            scores.append(best_score)

            print(
                "CLAIM:", claim,
                "\nNLI SCORE:", round(best_score, 4),
                flush=True
            )

        support = min(scores, default=0.0)

        verified = (
            bool(scores)
            and support >= C["nli_threshold"]
        )

        return {
            "citation_valid": True,
            "nli_support": support,
            "verified": verified
        }


def apply_gate(answer,check,gate):
    if answer['answer']==UNANSWERABLE or not gate or not check['verified']: return {'answer':UNANSWERABLE,'citations':[]}
    return {'answer':answer['answer'],'citations':answer['citations']}

def generate(models,device,limit):
    seed_all(); all_r=read_jsonl(RES/'retrieval.jsonl'); best=load(ART/'retrieval_selection.json')['method']; ps={p['passage_id']:p for p in read_jsonl(PROC/'passages.jsonl')}; verify=Verifier(device); output=[]
    # All generation configurations evaluated on the same validation/test rows; no test-based model selection.
    adapter_path=ART/'llm_adapter'; adapter_key=load(adapter_path/'base_key.json')['key'] if (adapter_path/'base_key.json').exists() else None
    methods_available={r['method'] for r in all_r}; alternatives=[m for m in ['e5','e5_ft','hybrid_e5_ft','hybrid_e5_ft_rerank'] if m in methods_available and m!=best]
    def run_one(key,adapter):
        g=Generator(key,adapter=adapter); name=key+('_ft' if adapter else ''); modes=[('rag',best)] if adapter else [('direct',best),('rag',best)]
        if adapter: modes.extend(('ablation_'+m,m) for m in alternatives)
        for mode,method in modes:
            for split in ['val','test']:
                rows=[r for r in all_r if r['split']==split and r['method']==method]; rows=rows[:limit] if limit else rows
                for j,r in enumerate(rows):
                    ctx=[ps[x] for x in r['ranked'][:C['top_k']]]; start=time.perf_counter(); raw=g.generate(messages(r['question'],None if mode=='direct' else ctx,r['language'],r['form'])); parsed=answer_parse(raw); generated_ms=(time.perf_counter()-start)*1000
                    if mode=='direct': check={'citation_valid':False,'nli_support':None,'verified':False}; variants=[('direct',parsed)]
                    else:
                        check=verify.check(parsed['answer'],parsed['citations'],ctx) if parsed['answer']!=UNANSWERABLE else {'citation_valid':False,'nli_support':None,'verified':False}; variants=[(mode+'_raw',parsed),(mode+'_verified',apply_gate(parsed,check,r['gate']))]
                    total=(time.perf_counter()-start)*1000+(0 if mode=='direct' else r['retrieval_ms'])
                    for variant,pred in variants:
                        output.append({'id':r['id'],'group_id':r['group_id'],'split':split,'language':r['language'],'form':r['form'],'evidence_language':r.get('evidence_language'),'question':r['question'],'reference':r['answer'],'answerable':r['answerable'],'gold_passage_ids':r['gold_passage_ids'],'retrieved_ids':r['ranked'][:C['top_k']] if mode!='direct' else [],'model':name,'mode':variant,'retriever':method if mode!='direct' else None,'answer':pred['answer'],'citations':pred['citations'],'raw_answer':parsed['answer'],'parse_failed':parsed['parse_failed'],'pred_answerable':pred['answer']!=UNANSWERABLE,'evidence_probability':r['evidence_probability'] if mode!='direct' else None,'citation_valid':check['citation_valid'] if pred['answer']!=UNANSWERABLE else None,'nli_support':check['nli_support'] if pred['answer']!=UNANSWERABLE else None,'generation_ms':generated_ms,'pipeline_ms':total,**(qa_metrics(pred['answer'],r['answer']) if r['answerable'] else {})})
                    if j%10==0: print(name,mode,split,j+1,'/',len(rows),flush=True); write_jsonl(RES/'generation.jsonl',output)
        del g; release()
    for key in models: run_one(key,None)
    if adapter_key and adapter_key in models: run_one(adapter_key,adapter_path)
    write_jsonl(RES/'generation.jsonl',output)
    # Multilingual semantic similarity as a secondary automated metric, evaluated on answerable rows only.
    from .retrieval import load_encoder,pref
    enc=load_encoder('minilm',device); ix=[i for i,r in enumerate(output) if r['answerable']]
    for start in range(0,len(ix),64):
        ids=ix[start:start+64]; a=enc.encode([output[i]['answer'] for i in ids],normalize_embeddings=True); b=enc.encode([output[i]['reference'] for i in ids],normalize_embeddings=True)
        for j,i in enumerate(ids): output[i]['semantic_similarity']=float(np.dot(a[j],b[j])) if output[i]['pred_answerable'] else 0.
    write_jsonl(RES/'generation.jsonl',output)
    # Blind human annotation template; source text is available in evidence packet, references are not treated as perfect.
    records=[]
    for r in output:
        if r['split']!='test' or not r['pred_answerable']: continue
        records.append({'id':r['id'],'model':r['model'],'mode':r['mode'],'question':r['question'],'answer':r['answer'],'reference':r['reference'],'gold_evidence':json.dumps([ps[x] for x in r['gold_passage_ids']],ensure_ascii=False),'cited_evidence':json.dumps([ps[x] for x in r['citations'] if x in ps],ensure_ascii=False),'retrieved_evidence':json.dumps([ps[x] for x in r['retrieved_ids']],ensure_ascii=False),'correctness':'','faithfulness':'','hallucination':'','citation_accuracy':'','notes':''})
    p=RES/'human_review_template.csv'; pd.DataFrame(records,columns=['id','model','mode','question','answer','reference','gold_evidence','cited_evidence','retrieved_evidence','correctness','faithfulness','hallucination','citation_accuracy','notes']).to_csv(p,index=False,encoding='utf-8-sig')
    dump(RES/'generation_run.json',{'models':models,'limit':limit,'adapter':adapter_key,'retriever':best,'draft_only':load(PROC/'split_report.json')['draft_only']})
    # Choose deployment using validation answerability F1 then token F1, not held-out test. Only verified RAG candidates.
    vs=pd.DataFrame([r for r in output if r['split']=='val' and r['mode']=='rag_verified']); scores=[]
    for m,g in vs.groupby('model'):
        scores.append({'model':m,'answerability_f1':f1_score(g.answerable,g.pred_answerable,zero_division=0),'token_f1':float(g.loc[g.answerable,'Token_F1'].mean()),'median_pipeline_ms':float(g.pipeline_ms.median())})
    if scores:
        chosen=max(scores,key=lambda r:(r['answerability_f1'],r['token_f1'],-r['median_pipeline_ms'])); dump(ART/'deployment.json',{**chosen,'retriever':best,'base_key':chosen['model'].removesuffix('_ft'),'adapter':chosen['model'].endswith('_ft'),'nli_threshold':C['nli_threshold']}); print('Provisional deployment:',chosen)

def diagnostic(key,limit):
    g=Generator(key); out=[]
    for filename in ['indicqa_diagnostic','indic_kcc_external']:
        path=PROC/f'{filename}.jsonl'
        if not path.exists(): continue
        rows=read_jsonl(path); rows=rows[:limit] if limit else rows
        for r in rows:
            ctx=[{'passage_id':'context','text':r['text']}] if filename=='indicqa_diagnostic' else None
            a=answer_parse(g.generate(messages(r['question'],ctx,r.get('language','en'),r.get('script_form','native')))); out.append({'dataset':filename,'question':r['question'],'answer':a['answer'],'reference':r['answer'],'language':r.get('language'),'model':key,**qa_metrics(a['answer'],r['answer'])})
    write_jsonl(RES/'external_diagnostic.jsonl',out)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['build','retrieve','generate','diagnostic']); p.add_argument('--keys',nargs='+'); p.add_argument('--device',default='cpu'); p.add_argument('--limit',type=int); a=p.parse_args()
    if a.action=='build': build(a.keys or ['minilm','muril','indicbert','e5','bge','e5_ft'])
    elif a.action=='retrieve': retrieve(a.keys or METHODS,a.device)
    elif a.action=='generate': generate(a.keys or list(C['llms']),a.device,a.limit)
    else: diagnostic((a.keys or [C['draft_model']])[0],a.limit)
