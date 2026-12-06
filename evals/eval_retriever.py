# eval_retriever.py
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepeval import evaluate
from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv

from evals.harness import load_golden, print_summary, summarize_by_metric
from src.reranker import RerankingRetriever
from goldens.generate_goldens import NVIDIAModel



load_dotenv()

GOLDEN_PATH = "goldens/retriever_deepeval_goldens.json"
JUDGE_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"   # NOTE: differs from the other evals (gpt-4o-mini)
THRESHOLD = 0.7


def run(retriever):
    goldens = load_golden(GOLDEN_PATH)

    test_cases = []
    for g in goldens:
        retrieved = retriever.invoke(g["query"])
        retrieval_context = [doc.page_content for doc in retrieved]

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                expected_output=g["ideal_answer"],
                retrieval_context=retrieval_context,
                actual_output="(generator not evaluated in this run)",
            )
        )

    # 3. THE METRICS --- recall (did we miss?) and precision (ranked well?)
    metrics = [
        ContextualRecallMetric(threshold=THRESHOLD, model=NVIDIAModel(model_id=JUDGE_MODEL), include_reason=True),
        ContextualPrecisionMetric(threshold=THRESHOLD, model=NVIDIAModel(model_id=JUDGE_MODEL), include_reason=True),
    ]

    # 4. EVALUATE --- 
    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        hyperparameters={
            "retriever": "reranker",          # vs "reranked" when you swap it in
            "embedding_model": "nvidia/nemotron-3.5-embed-8b",
            "chunk_size": 1000,
            "chunk_overlap": 200,
            "top_k": retriever.top_k,
            "judge_model": JUDGE_MODEL,
            "golden_set": GOLDEN_PATH,
        },
    )
    return summarize_by_metric(result)


def run_local():
    """Standalone convenience: build the retriever, then run."""
    return run(RerankingRetriever())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    print_summary("retriever", run_local())