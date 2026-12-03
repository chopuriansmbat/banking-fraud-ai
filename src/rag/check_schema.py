
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

FILES = {
    "Model Configuration": "models/model_config_v2.json",
    "Evidence": "results/evidence/TP_evidence.json",
    "Historical Retrieval": "results/rag/historical_cases/TP_historical.json",
    "Generated Queries": "results/rag/generated_queries/TP_queries.json",
    "Hybrid Retrieval": "results/rag/hybrid_cases/TP_hybrid.json",
    "LLM Context": "results/llm/contexts/TP_context.json",
}


def collect_schema(value, path="", schema=None):
    if schema is None:
        schema = {}

    if isinstance(value, dict):
        if path:
            schema.setdefault(path, set()).add("object")

        for key, item in value.items():
            child_path = f"{path}.{key}" if path else key
            collect_schema(item, child_path, schema)

    elif isinstance(value, list):
        schema.setdefault(path, set()).add("array")

        for item in value:
            collect_schema(item, f"{path}[]", schema)

    else:
        value_type = (
            "null" if value is None else type(value).__name__
        )
        schema.setdefault(path, set()).add(value_type)

    return schema


def main():
    print("=" * 75)
    print("RUNTIME SCHEMA VERIFICATION")
    print("=" * 75)

    passed = 0
    failed = 0

    for name, relative_path in FILES.items():
        path = ROOT / relative_path

        print(f"\n{name}")
        print("-" * 75)
        print(f"File: {relative_path}")

        try:
            with path.open("r", encoding="utf-8-sig") as file:
                data = json.load(file)

            schema = collect_schema(data)

            for field, types in sorted(schema.items()):
                type_text = " | ".join(sorted(types))
                print(f"{field}: {type_text}")

            print(f"\nSchema paths: {len(schema)}")
            print("Status: PASS")

            passed += 1

        except (OSError, ValueError) as error:
            print(f"Status: FAIL — {error}")
            failed += 1

    print("\n" + "=" * 75)
    print("VERIFICATION SUMMARY")
    print("=" * 75)
    print(f"Files checked: {len(FILES)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print("Input files modified: No")
    print("Model modified: No")
    print("Index modified: No")
    print("Data values printed: No")
    print("=" * 75)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
