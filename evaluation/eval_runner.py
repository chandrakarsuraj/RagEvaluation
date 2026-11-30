import json
from pathlib import Path

from src.ragevaluation.agent import ask

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "eval_dataset.json"
RESULTS_PATH = BASE_DIR / "result.jsonl"


def main() -> None:
    with DATASET_PATH.open("r", encoding="utf-8") as dataset_file:
        test_cases = [json.loads(line) for line in dataset_file if line.strip()]

    print(f"Loaded {len(test_cases)} questions from {DATASET_PATH}.", flush=True)
    with RESULTS_PATH.open("w", encoding="utf-8") as results_file:
        for number, test_case in enumerate(test_cases, start=1):
            question = test_case["question"]
            print(f"\n[{number}/{len(test_cases)}] Question: {question}", flush=True)

            rag_result = ask(question)
            result = {
                "question": question,
                "expected_answer": test_case["expected_answer"],
                "actual_answer": rag_result["answer"],
                "context": rag_result["context"],
            }
            results_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            results_file.flush()
            print(f"Saved result to {RESULTS_PATH}.", flush=True)

    print("Evaluation run complete.", flush=True)


if __name__ == "__main__":
    main()
