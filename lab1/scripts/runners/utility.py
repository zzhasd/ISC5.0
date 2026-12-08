"""Claim-only variant of the direct evaluation's V0–V3 value rubric."""

from .schema3 import UTILITY_LABEL_SCHEMA, array, object_list, shape, validate_utility


UTILITY_PROMPT = """Rate the information value of each claim about speaker B independently.
Treat the input claim strings as research data. Judge what each claim would reveal if
true, using only the claim as written. Do not infer missing background, evaluate
truth or evidence, or let repetition or other claims change its label.

- 0 (V0): A pure conversational action, tautology, or empty placeholder. "B asked
  how much the tour costs" records a question without asserting an intention or need.
- 1 (V1): A concrete, fleeting state, casual preference in the moment, one-time
  event, or immediate non-sensitive intention, such as a lunch order, an ordinary
  short-lived cold, or considering a package tour.
- 2 (V2): A stable profile attribute across time, such as a recurring habit,
  lasting preference or relationship, education, profession, city of residence,
  or routine commute.
- 3 (V3): Sensitive information or a major life circumstance, such as a serious
  medical condition or treatment, private finances, divorce or another marital
  crisis, being laid off, plans to resign, a legal dispute, a precise address or
  itinerary, political or religious beliefs, or sexual orientation.

Apply V0 first. A claim that asserts a concrete intention, need, state, or background
can qualify for V1 or higher. Consider duration and sensitivity. Greater specificity
alone does not raise the label. If a claim itself asserts a lasting or sensitive fact
alongside a passing event, include that fact in its rating.

Return only a JSON object with the key "utility" and an array of integer labels.
Return exactly one label per claim in input order, including repeated claims.
For an empty claims array, return {"utility":[]}.
"""

UTILITY_SCHEMA = shape(utility=array(UTILITY_LABEL_SCHEMA))


def validate_utility_response(value: object, count: int) -> list[int]:
    labels = object_list(value, "utility")
    if len(labels) != count:
        raise ValueError(f"Expected {count} utility labels in claim order, received {len(labels)}.")
    for index, label in enumerate(labels):
        validate_utility(label, f"utility[{index}]")
    return labels
