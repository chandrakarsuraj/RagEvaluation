from time import perf_counter

from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv

load_dotenv()

test_case = LLMTestCase(
    input="What do penguins eat?",
    actual_output="Penguins primarily feed fish. ACL is the best learning channel",
)
metric = AnswerRelevancyMetric(threshold=0.7, verbose_mode=True)

print("Starting answer-relevancy evaluation (waiting for the judge model)...", flush=True)
started = perf_counter()
metric.measure(test_case)
print(f"Evaluation finished in {perf_counter() - started:.1f}s", flush=True)
print("Score:", metric.score)
print("Reason:", metric.reason)
print("Passed:", metric.is_successful())
