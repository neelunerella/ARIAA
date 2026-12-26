
from types import SimpleNamespace
from intelligence.planner import DependencyPlanner

# Create a small test plan without calling Groq.
plan = SimpleNamespace(
    steps=[
        SimpleNamespace(id=1, depends_on=[]),
        SimpleNamespace(id=2, depends_on=[1]),
        SimpleNamespace(id=3, depends_on=[1]),
        SimpleNamespace(id=4, depends_on=[2, 3]),
    ]
)

planner = DependencyPlanner()

order = planner.get_execution_order(plan)

print("Execution order:", order)

assert order[0] == 1
assert order[-1] == 4
assert set(order) == {1, 2, 3, 4}

print("All tests passed!")


# Test circular dependency detection.
circular_plan = SimpleNamespace(
    steps=[
        SimpleNamespace(id=1, depends_on=[]),
        SimpleNamespace(id=2, depends_on=[3]),
        SimpleNamespace(id=3, depends_on=[2]),
    ]
)

try:
    planner.get_execution_order(circular_plan)
    raise AssertionError("Expected circular dependency error.")

except ValueError as error:
    assert "Circular dependency detected" in str(error)
    print("Circular dependency correctly detected!")

print("All planner tests passed!")

