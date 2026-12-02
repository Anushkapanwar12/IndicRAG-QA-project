import argparse,random,math
from .common import *
def train_embed():
    from sentence_transformers import InputExample,losses
    from torch.utils.data import DataLoader
    from .retrieval import load_encoder,pref
    import torch
    seed_all(); p={x['passage_id']:x['text'] for x in read_jsonl(PROC/'passages.jsonl')}; model=load_encoder('e5'); train=read_jsonl(PROC/'train.jsonl'); val=read_jsonl(PROC/'val.jsonl')
    aux=read_jsonl(PROC/'aux_train.jsonl') if (PROC/'aux_train.jsonl').exists() else []
    def pairs(rows): return [(r['question'],p[r['gold_passage_ids'][0]]) for r in rows if r['answerable']]
    tr=pairs(train)+[(r['question'],r['text']) for r in aux]; va=pairs(val)
    # Multiple-negatives loss: one positive per distinct passage per batch, to avoid false negatives from language variants.
    def batches(data):
        rng=random.Random(C['seed']); data=list(data); rng.shuffle(data); pending=data
        while pending:
            used=set(); batch=[]; rest=[]
            for q,t in pending:
                if t not in used and len(batch)<C['embedding_batch']: batch.append((q,t)); used.add(t)
                else: rest.append((q,t))
            if len(batch)>1: yield batch
            pending=rest
    loss=losses.MultipleNegativesRankingLoss(model); opt=torch.optim.AdamW(model.parameters(),lr=2e-5); history=[]; best=float('inf')
    def run(rows,training):
        model.train(training); vals=[]
        for batch in batches(rows):
            a,b=zip(*batch)
            features=[]
            for seq,is_query in ((a,True),(b,False)):
                tokenized=model.tokenize([pref('e5',t,is_query) for t in seq])
                # Newer sentence-transformers versions include string metadata such as "modality".
                # Move tensors to the model device while preserving non-tensor metadata for model.forward.
                features.append({k:(v.to(model.device) if torch.is_tensor(v) else v) for k,v in tokenized.items()})
            with torch.set_grad_enabled(training): l=loss(features,None)
            if training: opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1); opt.step()
            vals.append(l.item())
        if not vals: raise ValueError('Not enough distinct passages for contrastive batches')
        return sum(vals)/len(vals)
    for ep in range(C['embedding_epochs']):
        tl=run(tr,True); vl=run(va,False); history.append({'epoch':ep+1,'train_loss':tl,'val_loss':vl}); print(history[-1]);
        if vl<best: best=vl; model.save(str(ART/'e5_ft'))
    write_jsonl(RES/'embedding_loss.jsonl',history)

def train_llm(key):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig,Trainer,TrainingArguments
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
    from .llm import messages,chat_prompt,UNANSWERABLE
    if not torch.cuda.is_available(): raise RuntimeError('QLoRA requires a supported CUDA GPU; use cloud GPU if local VRAM insufficient')
    if key=='gemma4b': raise ValueError('This QLoRA implementation supports Qwen models only')
    seed_all(); name=C['llms'][key]; tok=AutoTokenizer.from_pretrained(name); tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(name,device_map={'':0},torch_dtype=torch.float16,quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)); model.config.use_cache=False
    model=prepare_model_for_kbit_training(model); model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=['q_proj','k_proj','v_proj','o_proj'],task_type='CAUSAL_LM')); model.print_trainable_parameters()
    ps={p['passage_id']:p for p in read_jsonl(PROC/'passages.jsonl')}; train_passages=[p for p in ps.values() if p['family'] in load(PROC/'split_report.json')['families']['train']]
    def make(split):
        out=[]; rng=random.Random(C['seed']); rows=read_jsonl(PROC/f'{split}.jsonl')
        for r in rows:
            ctx=[ps[x] for x in r['gold_passage_ids']]
            if not ctx:
                candidates=[p for p in ps.values() if p['family']==r['family']]; ctx=rng.sample(candidates,min(2,len(candidates)))
            msg=messages(r['question'],ctx,r['language'],r['form']); prefix=chat_prompt(tok,msg); target=json.dumps({'answer':r['answer'] if r['answerable'] else UNANSWERABLE,'citations':r['gold_passage_ids']},ensure_ascii=False)
            a=tok(prefix,add_special_tokens=False)['input_ids']; b=tok(target,add_special_tokens=False)['input_ids']+[tok.eos_token_id]; limit=C['llm_max_length']
            if len(a)+len(b)>limit: continue # Never silently truncate evidence or labels.
            out.append({'input_ids':a+b,'labels':[-100]*len(a)+b,'attention_mask':[1]*(len(a)+len(b))})
        print(split,'usable',len(out),'of',len(rows));
        if not out: raise ValueError('Increase llm_max_length or shorten source chunks')
        return out
    def collate(rows):
        n=max(len(r['input_ids']) for r in rows); return {k:torch.tensor([r[k]+[(-100 if k=='labels' else (tok.pad_token_id if k=='input_ids' else 0))]*(n-len(r[k])) for r in rows]) for k in ['input_ids','labels','attention_mask']}
    args=TrainingArguments(output_dir=str(ART/'llm_checkpoints'),num_train_epochs=C['llm_epochs'],per_device_train_batch_size=1,per_device_eval_batch_size=1,gradient_accumulation_steps=8,learning_rate=1e-4,logging_steps=10,eval_strategy='epoch',save_strategy='epoch',load_best_model_at_end=True,metric_for_best_model='eval_loss',greater_is_better=False,save_total_limit=1,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant': False},optim='paged_adamw_8bit',report_to='none',seed=C['seed'],fp16=False,bf16=False)
    trainer=Trainer(model=model,args=args,train_dataset=make('train'),eval_dataset=make('val'),data_collator=collate); trainer.train(); trainer.save_model(str(ART/'llm_adapter')); tok.save_pretrained(ART/'llm_adapter'); dump(ART/'llm_adapter'/'base_key.json',{'key':key}); write_jsonl(RES/'llm_loss.jsonl',trainer.state.log_history)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['embed','llm']); p.add_argument('--model',default=C['train_llm']); a=p.parse_args(); train_embed() if a.action=='embed' else train_llm(a.model)
