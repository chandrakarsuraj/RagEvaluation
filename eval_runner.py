

from src.ragevaluation.agent import ask 
import json

with open("eval_dataset.json", "r" ,encoding="utf-8") as files:
    test_cases=[json.loads(file) for file in files]
    results = []
    for tc in test_cases:
        question= tc["question"]
        expected_answer = tc["expected_answer"]

        print(f"\n Question : {question}")
        rag_result = ask(question)
        result = {
            "question" : question,
            "expected_answer" : expected_answer,
            "actual_answer" : rag_result["answer"],
            "context" : rag_result["context"]   
        }
        results.append(result)


with open("result.json1", "w", encoding="utf-8") as files:

    for result in results:
        files.write(json.dumps(result)+"\n")