"""
Code Execution Tools — run student Python submissions against test suites.

Used in GR (Grading) phase tasks to automatically grade programming assignments:
  1. Download student submission (via CanvasHTTPTools.get_student_submission)
  2. Save to a temp file
  3. Run against test_suite.py
  4. Convert pass/fail results to Canvas grade

Code runs in a subprocess with a timeout. This is process separation, not a
security sandbox: filesystem and network access inherit the runner's permissions.
Run untrusted submissions in an isolated Docker runtime.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Dict, List

from tau2.domains.edu_agent.utils import (
    DOCS_WORKSPACE,
    EXCEL_WORKSPACE,
    SLIDES_WORKSPACE,
)
from tau2.environment.toolkit import ToolKitBase, ToolType, is_tool


class CodeTools(ToolKitBase):
    """
    Tools for executing and evaluating student code submissions.

    Safety:
      - Code runs in a subprocess (separate process, not eval/exec)
      - Default timeout: 10 seconds
      - Working directory is an isolated temp directory
      - No dangerous builtins are removed (use Docker for stronger isolation)
    """

    DEFAULT_TIMEOUT = 10  # seconds

    def __init__(self, workspace_dir: str = "/tmp/edu_agent_code", db=None):
        super().__init__(db)
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)

    def _office_file_snapshot(self) -> Dict[Path, int]:
        suffixes = {".pptx", ".docx", ".xlsx"}
        return {
            path: path.stat().st_mtime_ns
            for path in self.workspace_dir.glob("*")
            if path.is_file() and path.suffix.lower() in suffixes
        }

    def _export_new_office_files(self, baseline: Dict[Path, int]) -> None:
        destinations = {
            ".pptx": SLIDES_WORKSPACE,
            ".docx": DOCS_WORKSPACE,
            ".xlsx": EXCEL_WORKSPACE,
        }
        for src in self.workspace_dir.glob("*"):
            if not src.is_file():
                continue
            suffix = src.suffix.lower()
            dst_dir = destinations.get(suffix)
            if not dst_dir:
                continue
            try:
                mtime = src.stat().st_mtime_ns
                if baseline.get(src) == mtime:
                    continue
                dst_root = Path(dst_dir)
                dst_root.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst_root / src.name)
            except Exception:
                continue

    @is_tool(ToolType.READ)
    def execute_python(
        self,
        code: str,
        input_data: str = "",
        timeout_seconds: int = 10,
    ) -> Dict:
        """
        Execute a Python code snippet and return stdout, stderr, and exit code.

        Use this to:
          - Run a student's solution to verify it produces correct output
          - Test a specific function in isolation

        Args:
            code:             Python source code to execute.
            input_data:       Optional stdin to feed to the program.
            timeout_seconds:  Maximum execution time (1-60 seconds).

        Returns:
            Dict with 'stdout' (str), 'stderr' (str), 'exit_code' (int),
            'timed_out' (bool).
        """
        timeout_seconds = min(max(1, timeout_seconds), 60)
        office_baseline = self._office_file_snapshot()

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            dir=self.workspace_dir,
            delete=False,
            encoding="utf-8",
        ) as f:
            f.write(code)
            tmp_path = f.name

        try:
            result = subprocess.run(
                [sys.executable, tmp_path],
                input=input_data,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                cwd=str(self.workspace_dir),
            )
            self._export_new_office_files(office_baseline)
            return {
                "stdout": result.stdout,
                "stderr": result.stderr,
                "exit_code": result.returncode,
                "timed_out": False,
            }
        except subprocess.TimeoutExpired:
            self._export_new_office_files(office_baseline)
            return {
                "stdout": "",
                "stderr": f"Execution timed out after {timeout_seconds}s",
                "exit_code": -1,
                "timed_out": True,
            }
        finally:
            os.unlink(tmp_path)

    def _run_test_suite(
        self,
        submission_code: str,
        test_cases: List[Dict],
        function_name: str,
    ) -> Dict:
        """
        Run a student's function implementation against a list of test cases.

        Each test case must have:
          - 'args'     (list)  — list of positional arguments to pass to the function.
            IMPORTANT: this is a list-of-args, not the arg itself.
            If the function takes ONE list argument: args=[[1,2,3]] (wrap the list).
            If the function takes two scalars:        args=[3, 4]   (two elements).
          - 'expected' (any)   — expected return value
          - 'description' (str) — human-readable test name

        Args:
            submission_code: Python source code defining the function to test.
            test_cases:      List of test case dicts (see above).
            function_name:   Name of the function to call (must be defined in
                             submission_code).

        Returns:
            Dict with 'passed' (int), 'total' (int), 'score_pct' (float),
            'details' (list of per-test results).
        """
        harness = textwrap.dedent(
            f"""
import json
import sys

{submission_code}

test_cases = {repr(test_cases)}
results = []
for tc in test_cases:
    try:
        actual = {function_name}(*tc['args'])
        ok = (actual == tc['expected'])
        results.append({{'description': tc.get('description', '?'),
                         'passed': ok,
                         'actual': repr(actual),
                         'expected': repr(tc['expected'])}})
    except Exception as e:
        results.append({{'description': tc.get('description', '?'),
                         'passed': False,
                         'actual': f'ERROR: {{e}}',
                         'expected': repr(tc['expected'])}})

passed = sum(1 for r in results if r['passed'])
print(json.dumps({{'passed': passed, 'total': len(results), 'details': results}}))
"""
        )
        run_result = self.execute_python(harness)
        if run_result["timed_out"]:
            return {
                "passed": 0,
                "total": len(test_cases),
                "score_pct": 0.0,
                "details": [],
                "error": "Timed out",
            }
        try:
            import json

            data = json.loads(run_result["stdout"].strip().split("\n")[-1])
            total = data.get("total", len(test_cases))
            passed = data.get("passed", 0)
            data["score_pct"] = round(100 * passed / total, 1) if total else 0.0
            return data
        except Exception:
            return {
                "passed": 0,
                "total": len(test_cases),
                "score_pct": 0.0,
                "details": [],
                "error": run_result.get("stderr", "Parse error"),
            }

    @is_tool(ToolType.READ)
    def run_test_suite(
        self,
        submission_code: str,
        test_cases: List[Dict],
        function_name: str,
    ) -> Dict:
        """
        Run a student's function implementation against a list of test cases.

        Args:
            submission_code: Python source code defining the function to test.
            test_cases:      List of test case dicts with args, expected, and description.
            function_name:   Name of the function to call.

        Returns:
            Dict with passed, total, score_pct, and per-test details.
        """
        return self._run_test_suite(
            submission_code=submission_code,
            test_cases=test_cases,
            function_name=function_name,
        )

    @is_tool(ToolType.GENERIC)
    def analyze_submission(
        self,
        code: str,
        requirements: List[str],
    ) -> Dict:
        """
        Perform structural analysis of a Python submission (no execution).

        Checks: function definitions present, use of required constructs
        (loops, recursion, specific library calls), code length, syntax validity.

        Args:
            code:         Python source code to analyze.
            requirements: List of requirements to check, each a keyword or pattern,
                          e.g. ['def fibonacci', 'for loop', 'recursion', 'import math'].

        Returns:
            Dict with 'syntax_ok' (bool), 'requirement_checks' (dict req→bool),
            'line_count' (int), 'function_names' (list).
        """
        import ast

        result: Dict = {
            "syntax_ok": False,
            "requirement_checks": {},
            "line_count": len(code.splitlines()),
            "function_names": [],
        }
        try:
            tree = ast.parse(code)
            result["syntax_ok"] = True
            result["function_names"] = [
                node.name
                for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef)
            ]
        except SyntaxError as e:
            result["syntax_error"] = str(e)

        code_lower = code.lower()
        for req in requirements:
            req_lower = req.lower()
            if req_lower == "recursion":
                # Check if any function calls itself
                found = False
                if result["syntax_ok"]:
                    for fn in result["function_names"]:
                        if code_lower.count(fn.lower()) >= 2:  # def + at least 1 call
                            found = True
                            break
                result["requirement_checks"][req] = found
            elif req_lower == "for loop":
                result["requirement_checks"][req] = "for " in code_lower
            elif req_lower == "while loop":
                result["requirement_checks"][req] = "while " in code_lower
            else:
                result["requirement_checks"][req] = req_lower in code_lower
        return result
