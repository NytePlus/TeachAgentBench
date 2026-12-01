"""
Excel Spreadsheet Tools — create, read, and edit .xlsx files.

Uses openpyxl. Workbooks are stored in a configurable workspace directory.

Typical workflow:
  1. read_spreadsheet(path) → inspect existing content
  2. update_cells(path, sheet, updates) → modify cell values
  OR
  1. create_spreadsheet(sheets, output_filename) → build workbook from JSON spec
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from tau2.environment.toolkit import ToolKitBase, ToolType, is_tool


class ExcelTools(ToolKitBase):
    """
    Tools for creating and editing Excel workbooks (.xlsx).

    Useful for:
      - Grade tracking and summary reports
      - Student performance dashboards
      - At-risk student tables and action logs
      - Statistical summary exports

    Requires: pip install openpyxl
    """

    def __init__(self, workspace_dir: str = "/tmp/edu_agent_excel", db=None):
        super().__init__(db)
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self._created_files: set = set()
        self._updated_files: set = set()
        self._session_start = time.time()

    # ── READ ──────────────────────────────────────────────────────────────────

    @is_tool(ToolType.READ)
    def read_spreadsheet(
        self,
        file_path: str,
        sheet_name: Optional[str] = None,
        max_rows: int = 200,
    ) -> Dict:
        """
        Read a sheet from an Excel workbook and return its data.

        Args:
            file_path:  Path to the .xlsx file (absolute or relative to workspace).
            sheet_name: Name of the sheet to read (default: first active sheet).
            max_rows:   Maximum number of rows to return (default 200).

        Returns:
            Dict with:
              - 'sheet'   : sheet name
              - 'headers' : list of column header strings (row 1)
              - 'rows'    : list of row lists (each row is a list of cell values)
              - 'sheets'  : list of all sheet names in the workbook
        """
        try:
            import openpyxl
        except ImportError:
            return {"error": "openpyxl not installed. Run: pip install openpyxl"}

        path = self._resolve_path(file_path)
        try:
            wb = openpyxl.load_workbook(str(path), data_only=True)
        except Exception as e:
            return {"error": f"Could not open workbook: {e}"}

        all_sheets = wb.sheetnames
        if sheet_name and sheet_name in all_sheets:
            ws = wb[sheet_name]
        else:
            ws = wb.active

        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            return {"sheet": ws.title, "headers": [], "rows": [], "sheets": all_sheets}

        headers = [str(v) if v is not None else "" for v in rows[0]]
        data_rows = []
        for row in rows[1:max_rows]:
            data_rows.append([str(v) if v is not None else "" for v in row])

        return {
            "sheet": ws.title,
            "headers": headers,
            "rows": data_rows,
            "sheets": all_sheets,
        }

    # ── WRITE ─────────────────────────────────────────────────────────────────

    @is_tool(ToolType.WRITE)
    def create_spreadsheet(self, sheets: List[Dict], output_filename: str) -> str:
        """
        Create a new Excel workbook with one or more sheets.

        Each entry in *sheets* must have:
          - 'name'    (str)           — sheet name
          - 'headers' (list[str])     — column header row
          - 'rows'    (list[list])    — data rows; each inner list = one row

        Optional per-sheet key:
          - 'col_widths' (list[int])  — column widths in characters (same length as headers)

        Args:
            sheets:          List of sheet spec dicts (see above).
            output_filename: Filename for the output .xlsx (e.g. 'grades.xlsx').
                             Saved to the workspace directory.

        Returns:
            Absolute path to the created .xlsx file.
        """
        try:
            import openpyxl
            from openpyxl.styles import Alignment, Font, PatternFill
        except ImportError:
            return "Error: openpyxl not installed. Run: pip install openpyxl"

        wb = openpyxl.Workbook()
        wb.remove(wb.active)  # remove default empty sheet

        header_fill = PatternFill(
            start_color="4F81BD", end_color="4F81BD", fill_type="solid"
        )
        header_font = Font(bold=True, color="FFFFFF")

        for sheet_spec in sheets:
            ws = wb.create_sheet(title=sheet_spec.get("name", "Sheet"))
            headers = sheet_spec.get("headers", [])
            rows = sheet_spec.get("rows", [])
            col_widths = sheet_spec.get("col_widths", [])

            # Write header row
            for j, h in enumerate(headers, start=1):
                cell = ws.cell(row=1, column=j, value=h)
                cell.font = header_font
                cell.fill = header_fill
                cell.alignment = Alignment(horizontal="center")

            # Write data rows
            for i, row_data in enumerate(rows, start=2):
                for j, val in enumerate(row_data, start=1):
                    ws.cell(row=i, column=j, value=val)

            # Set column widths
            for j, width in enumerate(col_widths, start=1):
                col_letter = ws.cell(row=1, column=j).column_letter
                ws.column_dimensions[col_letter].width = width

        output_path = self.workspace_dir / output_filename
        wb.save(str(output_path))
        self._created_files.add(str(output_path))
        return str(output_path)

    @is_tool(ToolType.WRITE)
    def update_cells(
        self,
        file_path: str,
        sheet_name: Optional[str],
        updates: List[Dict],
    ) -> str:
        """
        Update individual cell values in an existing Excel workbook.

        Each entry in *updates* specifies a cell to change:
          - 'row'    (int) — 1-based row number
          - 'col'    (int) — 1-based column number
          - 'value'        — new cell value (str, int, float, etc.)

        Args:
            file_path:  Path to the .xlsx file.
            sheet_name: Name of the sheet to edit (None → active sheet).
            updates:    List of {'row': int, 'col': int, 'value': ...} dicts.

        Returns:
            Path to the (overwritten) .xlsx file.
        """
        try:
            import openpyxl
        except ImportError:
            return "Error: openpyxl not installed. Run: pip install openpyxl"

        path = self._resolve_path(file_path)
        try:
            wb = openpyxl.load_workbook(str(path))
        except Exception as e:
            return f"Error: could not open workbook: {e}"

        if sheet_name and sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
        else:
            ws = wb.active

        for upd in updates:
            row = int(upd.get("row", 1))
            col = int(upd.get("col", 1))
            ws.cell(row=row, column=col, value=upd.get("value"))

        wb.save(str(path))
        self._updated_files.add(str(path))
        return str(path)

    @is_tool(ToolType.WRITE)
    def append_rows(
        self,
        file_path: str,
        sheet_name: Optional[str],
        rows: List[List[Any]],
    ) -> str:
        """
        Append rows to the end of an existing sheet.

        Args:
            file_path:  Path to the .xlsx file.
            sheet_name: Name of the sheet to append to (None → active sheet).
            rows:       List of row lists; each inner list = one row of cell values.

        Returns:
            Path to the (overwritten) .xlsx file.
        """
        try:
            import openpyxl
        except ImportError:
            return "Error: openpyxl not installed. Run: pip install openpyxl"

        path = self._resolve_path(file_path)
        try:
            wb = openpyxl.load_workbook(str(path))
        except Exception as e:
            return f"Error: could not open workbook: {e}"

        if sheet_name and sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
        else:
            ws = wb.active

        for row in rows:
            ws.append(row)

        wb.save(str(path))
        self._updated_files.add(str(path))
        return str(path)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _resolve_path(self, file_path: str) -> Path:
        p = Path(file_path)
        if not p.is_absolute():
            p = self.workspace_dir / p
        return p

    # ── ENV_ASSERTION methods ─────────────────────────────────────────────────

    def assert_spreadsheet_created(self) -> bool:
        """Assert that at least one .xlsx file was created in this session."""
        if self._created_files:
            return True
        for path in self.workspace_dir.glob("*.xlsx"):
            try:
                if path.stat().st_mtime >= self._session_start:
                    return True
            except OSError:
                continue
        return False

    def assert_spreadsheet_updated(self, filename: Optional[str] = None) -> bool:
        """
        Assert that a spreadsheet was updated via update_cells or append_rows.

        Args:
            filename: If provided, assert this specific file was updated.
                      If None, assert any file was updated.
        """
        if filename is None:
            return len(self._updated_files) > 0
        target = str(self._resolve_path(filename))
        return target in self._updated_files

    def assert_spreadsheet_contains_value(
        self,
        filename: str,
        value: Any,
        sheet_name: Optional[str] = None,
    ) -> bool:
        """
        Assert that a specific value appears anywhere in the spreadsheet sheet.

        Args:
            filename:   The .xlsx filename (workspace-relative or absolute).
            value:      The value to search for (compared as string, case-insensitive).
            sheet_name: Sheet to search (None → active sheet).

        Returns:
            True if the value is found.
        """
        try:
            import openpyxl
        except ImportError:
            return False

        path = self._resolve_path(filename)
        if not path.exists():
            return False

        try:
            wb = openpyxl.load_workbook(str(path), data_only=True)
        except Exception:
            return False

        target = str(value).lower()
        worksheets = (
            [wb[sheet_name]]
            if sheet_name and sheet_name in wb.sheetnames
            else list(wb.worksheets)
        )
        for ws in worksheets:
            if target in ws.title.lower():
                return True
            for row in ws.iter_rows(values_only=True):
                for cell in row:
                    if cell is not None and target in str(cell).lower():
                        return True
        return False

    def assert_spreadsheet_contains_numeric_value(
        self,
        filename: str,
        value: float,
        tolerance: float = 0.05,
        sheet_name: Optional[str] = None,
        allow_percent_fraction: bool = True,
    ) -> bool:
        """Assert that a numeric value appears, accepting numeric cells and formatted text."""
        try:
            import openpyxl
        except ImportError:
            return False

        path = self._resolve_path(filename)
        if not path.exists():
            return False

        try:
            wb = openpyxl.load_workbook(str(path), data_only=True)
        except Exception:
            return False

        target = float(value)
        worksheets = (
            [wb[sheet_name]]
            if sheet_name and sheet_name in wb.sheetnames
            else list(wb.worksheets)
        )
        for ws in worksheets:
            for row in ws.iter_rows(values_only=True):
                for cell in row:
                    if self._matches_numeric_value(
                        cell, target, tolerance, allow_percent_fraction
                    ):
                        return True
        return False

    def assert_spreadsheet_contains_row_values(
        self,
        filename: str,
        values: List[Any],
        sheet_name: Optional[str] = None,
        numeric_tolerance: float = 0.05,
        allow_percent_fraction: bool = True,
    ) -> bool:
        """Assert that all requested values appear within the same spreadsheet row."""
        try:
            import openpyxl
        except ImportError:
            return False

        path = self._resolve_path(filename)
        if not path.exists():
            return False

        try:
            wb = openpyxl.load_workbook(str(path), data_only=True)
        except Exception:
            return False

        worksheets = (
            [wb[sheet_name]]
            if sheet_name and sheet_name in wb.sheetnames
            else list(wb.worksheets)
        )
        for ws in worksheets:
            for row in ws.iter_rows(values_only=True):
                if all(
                    self._row_contains_value(
                        row, value, numeric_tolerance, allow_percent_fraction
                    )
                    for value in values
                ):
                    return True
        return False

    @staticmethod
    def _matches_numeric_value(
        cell: Any,
        target: float,
        tolerance: float,
        allow_percent_fraction: bool,
    ) -> bool:
        if cell is None:
            return False
        candidates: list[float] = []
        if isinstance(cell, (int, float)):
            candidates.append(float(cell))
        else:
            import re

            candidates.extend(
                float(match) for match in re.findall(r"-?\d+(?:\.\d+)?", str(cell))
            )
        for candidate in candidates:
            if abs(candidate - target) <= tolerance:
                return True
            if allow_percent_fraction and abs(candidate * 100 - target) <= tolerance:
                return True
        return False

    @classmethod
    def _row_contains_value(
        cls,
        row: tuple[Any, ...],
        value: Any,
        numeric_tolerance: float,
        allow_percent_fraction: bool,
    ) -> bool:
        if isinstance(value, (int, float)):
            return any(
                cls._matches_numeric_value(
                    cell, float(value), numeric_tolerance, allow_percent_fraction
                )
                for cell in row
            )
        target = str(value).lower()
        return any(cell is not None and target in str(cell).lower() for cell in row)

    def assert_spreadsheet_row_count_min(
        self,
        filename: str,
        min_data_rows: int,
        sheet_name: Optional[str] = None,
    ) -> bool:
        """
        Assert that a sheet has at least *min_data_rows* data rows (excluding header).

        Args:
            filename:      The .xlsx filename (workspace-relative or absolute).
            min_data_rows: Minimum number of data rows (not counting the header row).
            sheet_name:    Sheet to check (None → active sheet).
        """
        try:
            import openpyxl
        except ImportError:
            return False

        path = self._resolve_path(filename)
        if not path.exists():
            return False

        try:
            wb = openpyxl.load_workbook(str(path), data_only=True)
        except Exception:
            return False

        if sheet_name and sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
        else:
            ws = wb.active

        # Count non-empty rows excluding the header (row 1)
        data_rows = sum(
            1
            for row in ws.iter_rows(min_row=2, values_only=True)
            if any(c is not None for c in row)
        )
        return data_rows >= min_data_rows
