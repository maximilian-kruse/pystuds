"""Integration test that the example notebook runs and reproduces its results.

Running the notebook to completion already shows that it works against the current API; a raised
exception in any cell fails the test before the comparison of the values.
"""

import numpy as np

from tests import notebook_helpers

EXAMPLE_NOTEBOOK = notebook_helpers.REPO_ROOT / "examples" / "example.ipynb"
NOTEBOOK_TIMEOUT_SECONDS = 180

RESULT_EXPRESSIONS = {
    "run_ids": "[run.run_id for run in study.runs]",
    "outcomes": "[outcome.value for outcome in outcomes.values()]",
    "num_runs_after_extension": "len(wider_study.runs)",
    "final_states": "[state.value for state in wider_study.read_states().values()]",
    "final_amplitudes": (
        "[row['final_amplitude'] for row in wider_study.build_run_table() "
        "if row['state'] == 'done']"
    ),
    "zero_crossings": (
        "[row['num_zero_crossings'] for row in wider_study.build_run_table() "
        "if row['state'] == 'done']"
    ),
}

# Reference values recorded from a passing run of the notebook. The run ids change only if the
# identity of a configuration changes, which orphans the results of existing studies: update them
# only after confirming that this is intended, and say so in the commit message.
EXPECTED_RUN_IDS = ["59d3db26", "a2eee295", "64883b81", "d218c76a", "42cdcc59", "cb6c1287"]
EXPECTED_OUTCOMES = ["done", "done", "done", "done", "failed", "failed"]
EXPECTED_FINAL_STATES = ["done", "done", "done", "done", "failed", "failed", "done", "done"]
EXPECTED_FINAL_AMPLITUDES = [
    0.52920881890702,
    0.17509922318185753,
    0.1360920475956015,
    0.01598512892154928,
    0.33685168059041337,
    0.07911602361896251,
]
EXPECTED_ZERO_CROSSINGS = [3, 6, 3, 6, 3, 6]
AMPLITUDE_RELATIVE_TOLERANCE = 1e-9


# ==================================================================================================
def test_example_notebook_runs_and_matches_reference_values() -> None:
    values = notebook_helpers.execute_notebook_and_extract_values(
        EXAMPLE_NOTEBOOK, RESULT_EXPRESSIONS, timeout_seconds=NOTEBOOK_TIMEOUT_SECONDS
    )

    assert values["run_ids"] == EXPECTED_RUN_IDS
    assert values["outcomes"] == EXPECTED_OUTCOMES
    assert values["num_runs_after_extension"] == 8
    assert values["final_states"] == EXPECTED_FINAL_STATES
    assert values["zero_crossings"] == EXPECTED_ZERO_CROSSINGS
    np.testing.assert_allclose(
        values["final_amplitudes"], EXPECTED_FINAL_AMPLITUDES, rtol=AMPLITUDE_RELATIVE_TOLERANCE
    )
