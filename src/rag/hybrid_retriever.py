
import json
import math
from pathlib import Path
from time import perf_counter

from src.rag.historical_retriever import HistoricalRetriever
from src.rag.knowledge_retriever import KnowledgeRetriever
from src.rag.query_builder import InvestigationQueryBuilder


class HybridRetriever:

    def __init__(
        self,
        historical_retriever=None,
        knowledge_retriever=None,
        query_builder=None,
    ):
        start = perf_counter()

        self.historical_retriever = (
            historical_retriever
            if historical_retriever is not None
            else HistoricalRetriever()
        )

        self.knowledge_retriever = (
            knowledge_retriever
            if knowledge_retriever is not None
            else KnowledgeRetriever()
        )

        self.query_builder = (
            query_builder
            if query_builder is not None
            else InvestigationQueryBuilder()
        )

        self.load_time = perf_counter() - start

    @staticmethod
    def merge_knowledge(query_results):
        documents = {}
        raw_count = 0

        for query_result in query_results:
            query_id = query_result["query_id"]
            topic = query_result["topic"]

            groups = query_result["retrieved_knowledge"]

            for scope, results in groups.items():
                for item in results:
                    raw_count += 1

                    document_id = item["document_id"]
                    score = float(item["similarity_score"])

                    if not math.isfinite(score):
                        raise ValueError(
                            "Nonfinite similarity score."
                        )

                    if document_id not in documents:
                        document = {
                            key: value
                            for key, value in item.items()
                            if key not in {
                                "rank",
                                "similarity_score",
                            }
                        }

                        document.update({
                            "best_similarity_score": score,
                            "retrieval_count": 0,
                            "matched_query_ids": [],
                            "matched_topics": [],
                            "retrieval_references": [],
                        })

                        documents[document_id] = document

                    document = documents[document_id]

                    document["best_similarity_score"] = max(
                        document["best_similarity_score"],
                        score,
                    )

                    document["retrieval_count"] += 1

                    if query_id not in document["matched_query_ids"]:
                        document["matched_query_ids"].append(
                            query_id
                        )

                    if topic not in document["matched_topics"]:
                        document["matched_topics"].append(
                            topic
                        )

                    document["retrieval_references"].append({
                        "query_id": query_id,
                        "topic": topic,
                        "scope": scope,
                        "rank": item["rank"],
                        "similarity_score": score,
                    })

        merged = list(documents.values())

        merged.sort(
            key=lambda item: (
                -item["best_similarity_score"],
                -len(item["matched_query_ids"]),
                item["document_id"],
            )
        )

        for rank, document in enumerate(merged, start=1):
            document["merged_rank"] = rank

            document["matched_query_count"] = len(
                document["matched_query_ids"]
            )

        source_based = [
            item for item in merged
            if item["knowledge_type"] == "source_based"
        ]

        project_derived = [
            item for item in merged
            if item["knowledge_type"] == "project_derived"
        ]

        if len(source_based) + len(project_derived) != len(merged):
            raise ValueError("Unknown knowledge document type.")

        return {
            "documents": merged,
            "summary": {
                "raw_retrieved_documents": raw_count,
                "unique_documents": len(merged),
                "duplicate_occurrences_removed":
                    raw_count - len(merged),
                "source_based_documents": len(source_based),
                "project_derived_documents": len(project_derived),
            },
        }

    def retrieve_knowledge(self, generated_queries):
        query_results = []

        start = perf_counter()

        for item in generated_queries["queries"]:
            result = self.knowledge_retriever.retrieve(
                query=item["query"],
                top_k_all=5,
                top_k_knowledge=3,
                top_k_playbooks=3,
            )

            query_results.append({
                "query_id": item["query_id"],
                "topic": item["topic"],
                "query": item["query"],
                "priority": item["priority"],
                "retrieved_knowledge":
                    result["retrieved_knowledge"],
                "retrieval_summary":
                    result["retrieval_summary"],
            })

        knowledge_time_ms = (
            perf_counter() - start
        ) * 1000

        merge_start = perf_counter()

        merged = self.merge_knowledge(query_results)

        merge_time_ms = (
            perf_counter() - merge_start
        ) * 1000

        return {
            "query_results": query_results,
            "merged_knowledge": merged["documents"],
            "summary": {
                "queries_executed": len(query_results),
                **merged["summary"],
                "knowledge_retrieval_ms": knowledge_time_ms,
                "deduplication_ms": merge_time_ms,
            },
        }

    def build_context(self, evidence, historical):
        start = perf_counter()

        query_start = perf_counter()

        generated_queries = self.query_builder.build(
            evidence,
            historical,
        )

        query_time_ms = (
            perf_counter() - query_start
        ) * 1000

        knowledge = self.retrieve_knowledge(
            generated_queries
        )

        historical_summary = historical["retrieval_summary"]
        knowledge_summary = knowledge["summary"]

        result = {
            "schema_version": "1.0",
            "case_id": evidence["case_id"],
            "transaction_time": historical["query_time"],
            "retrieval_method": (
                "Hybrid historical and knowledge retrieval"
            ),
            "evidence": evidence,
            "historical_context": historical,
            "generated_queries": generated_queries,
            "knowledge_context": {
                "documents": knowledge["merged_knowledge"],
            },
            "knowledge_retrieval_audit": [
                {
                    "query_id": item["query_id"],
                    "topic": item["topic"],
                    "query": item["query"],
                    "retrieved_document_ids": {
                        scope: [
                            document["document_id"]
                            for document in documents
                        ]
                        for scope, documents
                        in item["retrieved_knowledge"].items()
                    },
                    "retrieval_summary":
                        item["retrieval_summary"],
                }
                for item in knowledge["query_results"]
            ],
            "retrieval_summary": {
                "generated_queries":
                    knowledge_summary["queries_executed"],

                "historical_results":
                    historical_summary["total_retrieved"],

                "unique_historical_cases":
                    historical_summary["unique_historical_cases"],

                "raw_knowledge_results":
                    knowledge_summary["raw_retrieved_documents"],

                "unique_knowledge_documents":
                    knowledge_summary["unique_documents"],

                "duplicate_knowledge_occurrences_removed":
                    knowledge_summary[
                        "duplicate_occurrences_removed"
                    ],

                "source_based_documents":
                    knowledge_summary["source_based_documents"],

                "project_derived_documents":
                    knowledge_summary["project_derived_documents"],

                "historical_retrieval_ms":
                    historical_summary["retrieval_time_ms"],

                "query_generation_ms": query_time_ms,

                "knowledge_retrieval_ms":
                    knowledge_summary["knowledge_retrieval_ms"],

                "deduplication_ms":
                    knowledge_summary["deduplication_ms"],

                "context_build_ms":
                    (perf_counter() - start) * 1000,
            },
            "limitations": [
                "The original model decision is preserved.",
                "Fraud scores are not calibrated probabilities.",
                "SHAP explains model behavior, not causality.",
                "Historical transaction labels are synthetic.",
                "Historical similarity does not establish fraud.",
                "Class-specific neighbors are not representative samples.",
                "Knowledge similarity is not a confidence probability.",
                "Merged ranking is a heuristic based on maximum "
                "similarity across queries.",
                "No validated knowledge similarity threshold is applied.",
                "Source-based knowledge and project-derived "
                "playbooks must remain distinguishable.",
                "Knowledge sources may postdate the synthetic "
                "transaction and are used retrospectively.",
                "Human verification is required before adverse action.",
            ],
        }

        checks = self.validate_context(result)

        result["validation"] = {
            "checks": checks,
            "passed": sum(checks.values()),
            "total": len(checks),
        }

        return result

    def retrieve(
        self,
        data,
        transaction_time,
        evidence,
    ):
        historical = self.historical_retriever.retrieve(
            data=data,
            transaction_time=transaction_time,
            case_id=evidence["case_id"],
            top_k_all=5,
            top_k_fraud=3,
            top_k_legitimate=3,
        )

        return self.build_context(
            evidence,
            historical,
        )

    @staticmethod
    def validate_context(context):
        evidence = context["evidence"]
        historical = context["historical_context"]

        generated = context["generated_queries"]
        queries = generated["queries"]

        documents = context["knowledge_context"]["documents"]

        summary = context["retrieval_summary"]
        audit = context["knowledge_retrieval_audit"]

        document_ids = [
            item["document_id"]
            for item in documents
        ]

        query_ids = {
            item["query_id"]
            for item in queries
        }

        source_documents = [
            item for item in documents
            if item["knowledge_type"] == "source_based"
        ]

        playbooks = [
            item for item in documents
            if item["knowledge_type"] == "project_derived"
        ]

        reference_count = sum(
            len(item["retrieval_references"])
            for item in documents
        )

        audit_count = sum(
            len(ids)
            for item in audit
            for ids in item["retrieved_document_ids"].values()
        )

        checks = {
            "case_alignment": (
                context["case_id"]
                == evidence["case_id"]
                == historical["case_id"]
                == generated["case_id"]
            ),

            "model_decision_preserved": (
                generated["model_decision"]
                == evidence["model_prediction"]["decision"]
            ),

            "valid_query_count": (
                1 <= len(queries)
                <= generated["configuration"]["max_queries"]
            ),

            "all_queries_executed": (
                len(queries)
                == len(audit)
                == summary["generated_queries"]
            ),

            "unique_query_ids": (
                len(query_ids) == len(queries)
            ),

            "unique_knowledge_documents": (
                len(document_ids) == len(set(document_ids))
            ),

            "valid_knowledge_types": (
                len(source_documents) + len(playbooks)
                == len(documents)
            ),

            "knowledge_count_alignment": (
                len(documents)
                == summary["unique_knowledge_documents"]
            ),

            "source_count_alignment": (
                len(source_documents)
                == summary["source_based_documents"]
            ),

            "playbook_count_alignment": (
                len(playbooks)
                == summary["project_derived_documents"]
            ),

            "retrieval_count_alignment": (
                reference_count
                == audit_count
                == summary["raw_knowledge_results"]
            ),

            "deduplication_count_alignment": (
                summary["raw_knowledge_results"]
                - len(documents)
                == summary[
                    "duplicate_knowledge_occurrences_removed"
                ]
            ),

            "valid_query_references": all(
                set(item["matched_query_ids"])
                <= query_ids
                for item in documents
            ),

            "document_reference_alignment": all(
                item["retrieval_count"]
                == len(item["retrieval_references"])
                for item in documents
            ),

            "valid_similarity_scores": all(
                math.isfinite(item["best_similarity_score"])
                and -1.00001
                <= item["best_similarity_score"]
                <= 1.00001
                for item in documents
            ),

            "source_provenance_available": all(
                item.get("source_id")
                and item.get("source_url")
                for item in source_documents
            ),

            "playbook_steps_available": all(
                item.get("investigation_steps")
                for item in playbooks
            ),

            "historical_context_available": (
                summary["unique_historical_cases"] > 0
            ),

            "knowledge_context_available": (
                len(documents) > 0
            ),
        }

        json.dumps(context, allow_nan=False)

        checks["strict_json_serialization"] = True

        failed = [
            name
            for name, passed in checks.items()
            if not passed
        ]

        if failed:
            raise ValueError(
                f"Hybrid context validation failed: {failed}"
            )

        return checks

    @staticmethod
    def save(result, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                result,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )


def main():
    root = Path(__file__).resolve().parents[2]

    evidence_path = (
        root / "results" / "evidence"
        / "FP_evidence.json"
    )

    historical_path = (
        root / "results" / "rag"
        / "historical_cases"
        / "FP_historical.json"
    )

    with evidence_path.open(encoding="utf-8") as file:
        evidence = json.load(file)

    with historical_path.open(encoding="utf-8") as file:
        historical = json.load(file)

    print("\nHYBRID RETRIEVER INITIALIZATION")
    print("=" * 70)

    retriever = HybridRetriever()

    print(f"Loading time: {retriever.load_time:.3f} s")

    print("\nHYBRID INVESTIGATION CONTEXT")
    print("=" * 70)

    result = retriever.build_context(
        evidence,
        historical,
    )

    print(f"Case ID: {result['case_id']}")

    print(
        "Model decision:",
        result["evidence"]["model_prediction"]["decision"],
    )

    print("\nKNOWLEDGE RETRIEVAL BY QUERY")
    print("=" * 70)

    for item in result["knowledge_retrieval_audit"]:
        print(
            f"\n{item['query_id']} | {item['topic']}"
        )

        for scope, ids in item[
            "retrieved_document_ids"
        ].items():
            print(f"  {scope}: {', '.join(ids)}")

    print("\nMERGED KNOWLEDGE DOCUMENTS")
    print("=" * 70)

    for item in result["knowledge_context"]["documents"]:
        print(
            f"{item['merged_rank']:>2} | "
            f"{item['document_id']} | "
            f"{item['best_similarity_score']:.4f} | "
            f"Queries: {item['matched_query_count']} | "
            f"{item['title']}"
        )

    print("\nRETRIEVAL SUMMARY")
    print("=" * 70)

    for key, value in result["retrieval_summary"].items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nCONTEXT VALIDATION")
    print("=" * 70)

    for name, passed in result["validation"]["checks"].items():
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")

    print(
        f"\nChecks: {result['validation']['passed']}"
        f"/{result['validation']['total']}"
    )

    output_path = (
        root / "results" / "rag"
        / "hybrid_cases"
        / "FP_hybrid.json"
    )

    retriever.save(result, output_path)

    print(f"\n[SAVED] {output_path.name}")
    print("[PASS] Hybrid retrieval completed.")


if __name__ == "__main__":
    main()
