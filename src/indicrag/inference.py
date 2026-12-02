"""Persistent offline inference engine for later FastAPI integration."""
import argparse,time,joblib
from .common import *
from .retrieval import Retrieval
from .llm import Generator,messages,answer_parse,UNANSWERABLE
from .experiment import Verifier,apply_gate
class Engine:
    
    def __init__(self, device="cpu"):
        print("[1/6] Loading deployment configuration...", flush=True)
        self.cfg = load(ART / "deployment.json")
        print(self.cfg, flush=True)

        print("[2/6] Loading retriever and FAISS indexes...", flush=True)
        self.r = Retrieval(self.cfg["retriever"], device)
        print("Retriever loaded successfully.", flush=True)

        print("[3/6] Loading answerability classifier...", flush=True)
        self.clf, self.threshold = joblib.load(
            ART / "calibration" /
            f"{self.cfg['retriever']}.joblib"
        )

        print("[4/6] Loading Qwen and QLoRA adapter...", flush=True)
        self.generator = Generator(
            self.cfg["base_key"],
            ART / "llm_adapter" if self.cfg["adapter"] else None
        )
        print("Qwen loaded successfully.", flush=True)

        print("[5/6] Loading evidence verifier...", flush=True)
        self.verifier = Verifier(device)

        print("[6/6] All models loaded successfully!", flush=True)

    
    def answer(self, question, language, form="native"):
        import os

        if language not in LANG:
            raise ValueError("Unsupported language")

        start = time.perf_counter()

        # Stage 1: Retrieval
        
        search_query = question

        # Rewrite Romanized and code-mixed queries
        # into English for retrieval.
        if form in ["code_mixed", "romanized"]:
            rewrite_messages = [
                {
                    "role": "system",
                    "content": (
                        "Translate the user's agricultural "
                        "question into clear English. "
                        "Preserve its original meaning. "
                        "Do not answer the question. "
                        "Return only the translated question."
                    )
                },
                {
                    "role": "user",
                    "content": question
                }
            ]

            rewritten = self.generator.generate(
                rewrite_messages,
                max_new_tokens=80
            ).strip()

            if rewritten and "UNANSWERABLE" not in rewritten.upper():
                search_query = rewritten

        print("ORIGINAL QUERY:", question, flush=True)
        print("SEARCH QUERY:", search_query, flush=True)

        r = self.r.search(search_query)

        ctx = r["passages"]

        # Stage 2: Answerability classification
        prob = (
            float(self.clf.predict_proba([r["features"]])[0, 1])
            if self.clf is not None
            else float(self.threshold)
        )

        threshold = (
            float(self.threshold)
            if self.clf is not None
            else 0.5
        )

        # Optional threshold override for diagnostic testing
        threshold = float(
            os.getenv("INDICRAG_TEST_THRESHOLD", threshold)
        )

        gate = prob >= threshold

        print("\n" + "=" * 60, flush=True)
        print("QUESTION:", question, flush=True)
        print("PROBABILITY:", prob, flush=True)
        print("THRESHOLD:", threshold, flush=True)
        print("GATE PASSED:", gate, flush=True)

        print("\nRETRIEVED PASSAGES:", flush=True)

        for p in ctx:
            print(
                p["passage_id"],
                p["text"][:300],
                flush=True
            )

        result = {
            "answer": UNANSWERABLE,
            "citations": []
        }

        # Stage 3: Qwen generation
        if gate:
            raw = self.generator.generate(
                messages(question, ctx, language, form)
            )

            print("\nRAW QWEN OUTPUT:", raw, flush=True)

            a = answer_parse(raw)

            print("PARSED OUTPUT:", a, flush=True)

            # Stage 4: Evidence verification
            if a["answer"] != UNANSWERABLE:

                verification = self.verifier.check(
                    a["answer"],
                    a["citations"],
                    ctx
                )

                print(
                    "VERIFICATION:",
                    verification,
                    flush=True
                )

                result = apply_gate(
                    a,
                    verification,
                    gate
                )

        print("FINAL RESULT:", result, flush=True)
        print("=" * 60, flush=True)

        evidence = [
            {
                k: p[k]
                for k in [
                    "passage_id",
                    "doc_id",
                    "page",
                    "url",
                    "text",
                    "region",
                    "year"
                ]
            }
            for p in ctx
            if p["passage_id"] in result["citations"]
        ]

        return {
            **result,
            "answerability": (
                "ANSWERABLE"
                if result["answer"] != UNANSWERABLE
                else "UNANSWERABLE"
            ),
            "evidence_probability": prob,
            "query_script_guess": language_guess(question),
            "language": language,
            "form": form,
            "evidence": evidence,
            "latency_ms": (
                time.perf_counter() - start
            ) * 1000
        }

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--language',default='en',choices=list(LANG)); p.add_argument('--form',default='native',choices=['native','code_mixed','romanized']); a=p.parse_args(); e=Engine(); print('Type exit to quit. Models remain loaded. Research prototype only.')
    while True:
        q=input('Question: ').strip()
        if q.lower()=='exit': break
        if q: print(json.dumps(e.answer(q,a.language,a.form),ensure_ascii=False,indent=2))
