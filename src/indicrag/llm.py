import json,re,time
from .common import *
UNANSWERABLE='UNANSWERABLE'

SYSTEM = """
You are a multilingual agricultural question-answering assistant.

Instructions:

1. Answer using ONLY the supplied evidence passages.
2. Identify passages directly relevant to the question.
3. Ignore unrelated passages.
4. Do not invent facts, fertilizer quantities, chemical doses,
   crop names or recommendations.
5. Preserve regional and cultivation-specific conditions.
6. Keep the answer concise and directly supported.
7. Answer in the requested language and script.
8. For code_mixed or romanized Hindi, use Hinglish
   written in Latin characters.
9. Cite only passage IDs that directly support your answer.
10. If sufficient evidence is unavailable, return UNANSWERABLE.
11. Return valid JSON only.

Required output format:
{
    "answer": "Evidence-supported answer",
    "citations": ["passage_id"]
}
"""

def messages(question, passages=None, language='en', form='native'):
    context='\n\n'.join(f"[{p['passage_id']}] ({p.get('region','')}; {p.get('year','')}) {p['text']}" for p in passages or [])
    sys=SYSTEM if passages is not None else 'Answer the agricultural question using your own knowledge. If uncertain return UNANSWERABLE. Return JSON with answer and citations (empty list).'
    return [{'role':'system','content':sys},{'role':'user','content':f"Language: {LANG.get(language,language)}; script/form: {form}.\nQuestion: {question}\n"+(f'Passages:\n{context}' if passages is not None else '')}]
def parse_json(text):
    dec=json.JSONDecoder()
    for match in re.finditer(r'\{',text):
        try:
            obj,_=dec.raw_decode(text[match.start():]); return obj
        except ValueError: pass
    return {}
def answer_parse(text):
    o=parse_json(text); a=o.get('answer',''); c=o.get('citations',[])
    if not isinstance(a,str) or not a.strip(): return {'answer':UNANSWERABLE,'citations':[],'parse_failed':True}
    if normalize(a)==normalize(UNANSWERABLE): return {'answer':UNANSWERABLE,'citations':[],'parse_failed':False}
    return {'answer':a.strip(),'citations':[x for x in c if isinstance(x,str)] if isinstance(c,list) else [],'parse_failed':False}
def chat_prompt(tokenizer,msgs,add_generation_prompt=True):
    try: return tokenizer.apply_chat_template(msgs,tokenize=False,add_generation_prompt=add_generation_prompt)
    except Exception:
        # Gemma templates can reject a system role; fold it into the user message.
        if msgs[0]['role']!='system': raise
        folded=[{'role':'user','content':msgs[0]['content']+'\n\n'+msgs[1]['content']},*msgs[2:]]
        return tokenizer.apply_chat_template(folded,tokenize=False,add_generation_prompt=add_generation_prompt)
ESTIMATED_4BIT_VRAM_GB = {'qwen3b': 2.5, 'gemma4b': 3.4, 'qwen7b': 5.5}

def check_gpu_compatibility(key):
    import torch
    req = ESTIMATED_4BIT_VRAM_GB.get(key, 4.0)
    if not torch.cuda.is_available():
        return {'key': key, 'compatible': False, 'reason': 'CUDA not available', 'required_gb': req, 'available_gb': 0.0}
    avail = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    ok = avail >= req
    return {'key': key, 'compatible': ok, 'reason': 'ok' if ok else f'Requires ~{req:.1f} GB VRAM (4-bit), GPU has {avail:.1f} GB', 'required_gb': req, 'available_gb': round(avail, 2)}

class Generator:
    def __init__(self,key,adapter=None,quant=True):
        import torch
        from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
        self.torch=torch; name=C['llms'][key]; self.tokenizer=AutoTokenizer.from_pretrained(name)
        kwargs={'torch_dtype':torch.float16 if torch.cuda.is_available() else torch.float32}
        if torch.cuda.is_available():
            kwargs['device_map']='auto'
            if quant: kwargs['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
        if key=='gemma4b':
            from transformers import Gemma3ForConditionalGeneration
            cls=Gemma3ForConditionalGeneration
        else: cls=AutoModelForCausalLM
        self.model=cls.from_pretrained(name,**kwargs)
        if adapter:
            from peft import PeftModel
            self.model=PeftModel.from_pretrained(self.model,str(adapter))
        self.model.eval()
    def generate(self,msgs,max_new_tokens=None):
        t=self.tokenizer; prompt=chat_prompt(t,msgs); inputs=t(prompt,return_tensors='pt',add_special_tokens=False).to(self.model.get_input_embeddings().weight.device)
        with self.torch.inference_mode(): out=self.model.generate(**inputs,max_new_tokens=max_new_tokens or C['llm_new_tokens'],do_sample=False,pad_token_id=t.eos_token_id)
        return t.decode(out[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
