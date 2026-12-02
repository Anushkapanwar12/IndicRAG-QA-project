import time,math,collections,joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from .common import *
class BM25:
    def fit(self,texts):
        self.docs=[collections.Counter(tokens(t)) for t in texts]; self.length=np.array([sum(d.values()) for d in self.docs]); self.avg=max(self.length.mean(),1); self.post=collections.defaultdict(list)
        for i,d in enumerate(self.docs):
            for term,tf in d.items(): self.post[term].append((i,tf))
        return self
    def score(self,q):
        scores=np.zeros(len(self.docs)); k1=1.5;b=.75
        for term in set(tokens(q)):
            items=self.post.get(term,[]); idf=math.log(1+(len(self.docs)-len(items)+.5)/(len(items)+.5))
            for i,tf in items: scores[i]+=idf*tf*(k1+1)/(tf+k1*(1-b+b*self.length[i]/self.avg))
        return scores

def scale(x):
    x=np.asarray(x,dtype=float); d=x.max()-x.min(); return (x-x.min())/d if d>1e-12 else np.zeros_like(x)
def load_encoder(key,device=None):
    from sentence_transformers import SentenceTransformer,models
    if key=='e5_ft': return SentenceTransformer(str(ART/'e5_ft'),device=device)
    name=C['retrievers'][key]
    if key in ['muril','indicbert']:
        m=models.Transformer(name,max_seq_length=C['embedding_max_length']); return SentenceTransformer(modules=[m,models.Pooling(m.get_word_embedding_dimension())],device=device)
    model=SentenceTransformer(name,device=device); model.max_seq_length=C['embedding_max_length']; return model

def pref(key,text,query): return ('query: ' if query else 'passage: ')+text if key.startswith('e5') else text

def corpus_digest(passages): return uid(json.dumps([(p['passage_id'],p['text']) for p in passages],ensure_ascii=False))
def build(keys):
    import faiss
    passages=read_jsonl(PROC/'passages.jsonl'); texts=[p['text'] for p in passages]; ids=[p['passage_id'] for p in passages]; path=ART/'index'; path.mkdir(exist_ok=True)
    # TF-IDF character ngrams add spelling robustness, BM25 uses Unicode word tokens.
    tf=TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=1,dtype=np.float32); mat=tf.fit_transform(texts)
    bm=BM25().fit(texts); joblib.dump((tf,mat),path/'tfidf.joblib'); joblib.dump(bm,path/'bm25.joblib'); dump(path/'manifest.json',{'ids':ids,'digest':corpus_digest(passages)})
    for key in keys:
        enc=load_encoder(key); vec=enc.encode([pref(key,t,False) for t in texts],batch_size=C['embedding_batch'],normalize_embeddings=True,show_progress_bar=True).astype('float32'); index=faiss.IndexFlatIP(vec.shape[1]); index.add(vec); faiss.write_index(index,str(path/f'{key}.faiss')); del enc

def normalize_query(q): return normalize(q)
class Retrieval:
    def __init__(self,method,device=None):
        self.method=method; self.passages=read_jsonl(PROC/'passages.jsonl'); self.path=ART/'index'; m=load(self.path/'manifest.json'); assert m['digest']==corpus_digest(self.passages),'Corpus changed: rebuild indexes'
        self.bm=None; self.tf=None; self.enc=None; self.index=None; self.reranker=None
        if method=='tfidf': self.tf,self.mat=joblib.load(self.path/'tfidf.joblib')
        if method=='bm25' or method.startswith('hybrid'): self.bm=joblib.load(self.path/'bm25.joblib')
        if method not in ['bm25','tfidf']:
            import faiss
            self.key='e5_ft' if 'e5_ft' in method else ('e5' if method.startswith('hybrid') else method)
            self.enc=load_encoder(self.key,device); self.index=faiss.read_index(str(self.path/f'{self.key}.faiss'))
        if method.endswith('_rerank'):
            from sentence_transformers import CrossEncoder
            self.reranker=CrossEncoder(C['reranker'],max_length=512,device=device)
    def search(self,question,k=None,normalization=True):
        k=k or C['top_k']; q=normalize_query(question) if normalization else question; start=time.perf_counter(); n=len(self.passages)
        if self.tf is not None: score=(self.mat@self.tf.transform([q]).T).toarray().ravel(); dense=None
        elif self.enc is None: score=self.bm.score(q); dense=None
        else:
            v=self.enc.encode([pref(self.key,q,True)],normalize_embeddings=True).astype('float32'); d,i=self.index.search(v,n); dense=np.empty(n,dtype='float32'); dense[i[0]]=d[0]; score=dense.copy()
            if self.bm: score=C['alpha']*scale(self.bm.score(q))+(1-C['alpha'])*scale(dense)
        idx=np.argsort(-score,kind='stable')[:max(k,20) if self.reranker else k]; raw_top=float(score[idx[0]]); raw_margin=float(score[idx[0]]-score[idx[1]]) if len(idx)>1 else 0.; dense_top=float(np.max(dense)) if dense is not None else 0.
        if self.reranker:
            rs=np.asarray(self.reranker.predict([(q,self.passages[j]['text']) for j in idx])).reshape(-1); idx=idx[np.argsort(-rs,kind='stable')]; raw_top=float(np.max(rs)); raw_margin=float(np.sort(rs)[-1]-np.sort(rs)[-2]) if len(rs)>1 else 0.
        return {'passages':[self.passages[j] for j in idx[:k]],'features':[raw_top,raw_margin,dense_top],'latency_ms':(time.perf_counter()-start)*1000}
