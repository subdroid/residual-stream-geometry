"""Coding evaluation: extract code, execute against test cases, report pass@1."""

import json
import re
import subprocess
from collections import defaultdict


def _extract_code(generated_text):
    """Extract Python code from generated text.

    The prompt ends with ```python\\n so generated text starts as raw code.
    Strip any trailing ``` markers or text after the code block.
    """
    code = generated_text
    if "```" in code:
        code = code[:code.index("```")]
    return code.rstrip()


def _run_stdin_test(code, test_input, expected_output, timeout=10):
    """Run code with test_input on stdin, compare stdout to expected_output."""
    try:
        result = subprocess.run(
            ["python3", "-c", code],
            input=test_input,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return result.stdout.strip() == expected_output.strip()
    except (subprocess.TimeoutExpired, Exception):
        return False


def _run_functional_test(code, test_input, expected_output, func_name, timeout=10):
    """Run code by calling func_name with the given input, compare output."""
    wrapper = f"{code}\n\nimport sys\nresult = {func_name}({test_input})\nprint(result)"
    try:
        result = subprocess.run(
            ["python3", "-c", wrapper],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return result.stdout.strip() == expected_output.strip()
    except (subprocess.TimeoutExpired, Exception):
        return False


def _run_test_case(code, test_case, func_name=None, timeout=10):
    """Run a single test case against the code. Returns True if passed."""
    test_input = test_case["input"]
    expected_output = test_case["output"]
    testtype = test_case.get("testtype", "stdin")

    if testtype == "functional" and func_name:
        return _run_functional_test(code, test_input, expected_output, func_name, timeout)
    else:
        return _run_stdin_test(code, test_input, expected_output, timeout)


def _evaluate_single_problem(code, test_cases_json, metadata_json, timeout=10):
    """Evaluate code against all public test cases for a single problem.

    Returns (passed: bool, n_tests: int, n_passed: int).
    """
    try:
        test_cases = json.loads(test_cases_json)
    except (json.JSONDecodeError, TypeError):
        return False, 0, 0

    if not test_cases:
        return False, 0, 0

    func_name = None
    if metadata_json:
        try:
            metadata = json.loads(metadata_json)
            func_name = metadata.get("func_name")
        except (json.JSONDecodeError, TypeError):
            pass

    n_passed = 0
    for tc in test_cases:
        if _run_test_case(code, tc, func_name, timeout):
            n_passed += 1

    return n_passed == len(test_cases), len(test_cases), n_passed


def evaluate_coding(run_hist, coding_data):
    """Score all coding outputs in run_hist against LiveCodeBench test cases.

    Parameters
    ----------
    run_hist : dict
        The full run history from run_hist.json.
    coding_data : list[dict]
        The processed coding dataset with public_test_cases and metadata.

    Returns
    -------
    dict
        {model_name: {"pass_at_1": ..., "by_difficulty": {...}, "details": [...]}}
    """
    qid_to_item = {item["question_id"]: item for item in coding_data}

    results = {}
    coding_hist = run_hist.get("coding", {})

    for model_name, model_hist in sorted(coding_hist.items()):
        details = []
        by_difficulty = defaultdict(lambda: {"total": 0, "passed": 0})
        total, passed_total = 0, 0

        for hash_, info in sorted(model_hist.items()):
            qid = info.get("question_id")
            if qid is None or qid not in qid_to_item:
                continue

            item = qid_to_item[qid]
            code = _extract_code(info["generated_text"])
            passed, n_tests, n_passed = _evaluate_single_problem(
                code,
                item.get("public_test_cases", "[]"),
                item.get("metadata"),
            )

            difficulty = info.get("difficulty", item.get("difficulty", "unknown"))
            total += 1
            by_difficulty[difficulty]["total"] += 1
            if passed:
                passed_total += 1
                by_difficulty[difficulty]["passed"] += 1

            details.append({
                "question_id": qid,
                "difficulty": difficulty,
                "passed": passed,
                "n_tests": n_tests,
                "n_passed": n_passed,
            })

        pass_at_1 = round(passed_total / total * 100, 2) if total > 0 else 0.0
        diff_summary = {}
        for diff, counts in sorted(by_difficulty.items()):
            rate = round(counts["passed"] / counts["total"] * 100, 2) if counts["total"] > 0 else 0.0
            diff_summary[diff] = {
                "pass_at_1": rate,
                "passed": counts["passed"],
                "total": counts["total"],
            }

        results[model_name] = {
            "pass_at_1": pass_at_1,
            "passed": passed_total,
            "total": total,
            "by_difficulty": diff_summary,
            "details": details,
        }

        print(f"  {model_name}: pass@1={pass_at_1:.2f}%  ({passed_total}/{total})")
        for diff, ds in sorted(diff_summary.items()):
            print(f"    {diff}: {ds['pass_at_1']:.2f}%  ({ds['passed']}/{ds['total']})")

    return results
