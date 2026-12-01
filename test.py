
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

test_case = LLMTestCase(
    input="What do penguins eat?",
    actual_output=("diet are for mens they eat junk food")
)

metric = AnswerRelevancyMetric(threshold=0.7, include_reason=True)

metric.measure(test_case)

print("Score: ", metric.score)
print("Reason: ", metric.reason)
print("Passed: ", metric.is_successful())