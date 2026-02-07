"""Verify project setup and imports (no model download)."""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


def main() -> int:
    errors = []

    # Core (no heavy deps)
    try:
        from constitution.articles import load_constitution
        c = load_constitution()
        assert len(c.articles) >= 1
        print("OK: constitution")
    except Exception as e:
        errors.append(f"constitution: {e}")

    try:
        from constitution.compliance import validate_prompt
        r = validate_prompt("A red apple")
        assert r.valid
        print("OK: compliance")
    except Exception as e:
        errors.append(f"compliance: {e}")

    # RAG (may need sentence-transformers/transformers)
    try:
        from rag.retriever import RAGRetriever
        ret = RAGRetriever()
        res = ret.retrieve("A cat", user_refs=[{"path": "x.png"}])
        assert res.canon_priority == "user_provided"
        print("OK: rag")
    except Exception as e:
        errors.append(f"rag: {e}")

    # Evaluation (lightweight)
    try:
        from evaluation.metrics import EvaluationMetrics, compute_constitution_compliance_rate
        assert compute_constitution_compliance_rate([]) == 0.0
        print("OK: evaluation")
    except Exception as e:
        errors.append(f"evaluation: {e}")

    if errors:
        for e in errors:
            print("FAIL:", e)
        return 1
    print("All core modules OK. Install torch, diffusers for full pipeline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
