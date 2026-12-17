
import numpy as np


def latency_statistics(values):

    if not values:
        return {}

    data = np.asarray(values, dtype=np.float64)

    return {
        "count": len(values),
        "mean_ms": round(float(np.mean(data)), 3),
        "std_ms": round(float(np.std(data)), 3),
        "min_ms": round(float(np.min(data)), 3),
        "p50_ms": round(float(np.percentile(data, 50)), 3),
        "p95_ms": round(float(np.percentile(data, 95)), 3),
        "p99_ms": round(float(np.percentile(data, 99)), 3),
        "max_ms": round(float(np.max(data)), 3)
    }


def evaluate_retrieval(question, results):

    retrieved_documents = {
        result.document_id
        for result in results
    }

    ground_truth = set(
        question["ground_truth_document_ids"]
    )

    if not question["recall_eligible"] or not ground_truth:
        return {
            "recall": None,
            "complete_evidence": None,
            "matched_evidence_documents": None,
            "unique_retrieved_documents": len(
                retrieved_documents
            )
        }

    matched = retrieved_documents & ground_truth

    return {
        "recall": len(matched) / len(ground_truth),
        "complete_evidence": ground_truth.issubset(
            retrieved_documents
        ),
        "matched_evidence_documents": len(matched),
        "unique_retrieved_documents": len(
            retrieved_documents
        )
    }
