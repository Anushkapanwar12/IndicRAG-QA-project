import sys
import json
from pathlib import Path
from threading import Lock
from contextlib import asynccontextmanager

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"

sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import uvicorn

from indicrag.inference import Engine

engine = None
lock = Lock()


def prepare_deployment():
    path = ART / "deployment.json"

    if path.exists():
        return

    # Select an available calibrated retriever.
    candidates = [
        "hybrid_e5_ft",
        "e5_ft",
        "hybrid_e5_ft_rerank",
        "hybrid_e5",
        "e5"
    ]

    for method in candidates:
        calibration = ART / "calibration" / f"{method}.joblib"

        key = "e5_ft" if "e5_ft" in method else "e5"
        index = ART / "index" / f"{key}.faiss"

        bm25 = ART / "index" / "bm25.joblib"

        if not calibration.exists() or not index.exists():
            continue

        if method.startswith("hybrid") and not bm25.exists():
            continue

        config = {
            "retriever": method,
            "base_key": "qwen3b",
            "adapter": True
        }

        path.write_text(
            json.dumps(config, indent=2),
            encoding="utf-8"
        )

        print("Deployment configuration:", config)
        return

    raise RuntimeError(
        "No compatible calibration and retrieval index found."
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine

    prepare_deployment()

    config = json.loads(
        (ART / "deployment.json").read_text(encoding="utf-8")
    )

    if config.get("adapter"):
        adapter = ART / "llm_adapter" / "adapter_config.json"
        if not adapter.exists():
            raise FileNotFoundError("Fine-tuned adapter is missing.")

    print("Loading IndicRAG-QA models...")

    # Retriever and verifier use CPU.
    # Qwen automatically uses CUDA when available.
    engine = Engine(device="cpu")

    print("IndicRAG-QA is ready!")
    yield


app = FastAPI(
    title="IndicRAG-QA",
    lifespan=lifespan
)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=800)
    language: str = "en"
    form: str = "native"


@app.get("/")
def frontend():
    return FileResponse(ROOT / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ready" if engine else "loading"
    }


@app.post("/api/ask")
def ask(request: QueryRequest):

    if request.language not in ["en", "hi", "bn", "mr", "ta", "te"]:
        raise HTTPException(400, "Unsupported language")

    if request.form not in ["native", "code_mixed", "romanized"]:
        raise HTTPException(400, "Unsupported script form")

    try:
        with lock:
            result = engine.answer(
                question=request.query.strip(),
                language=request.language,
                form=request.form
            )

        passages = [
            {
                **item,
                "source": item.get("doc_id", "ICAR")
            }
            for item in result["evidence"]
        ]

        return {
            **result,
            "passages": passages,
            "is_answerable": (
                result["answerability"] == "ANSWERABLE"
            )
        }

    except Exception as error:
        raise HTTPException(500, detail=str(error))


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )
