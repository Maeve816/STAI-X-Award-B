# Award B Environment Validation

Environment path:

```text
.venvs/award_b_minimal/
```

This environment is CPU-only and local-development-only.

## Setup Commands

```powershell
.\.venvs\award_a\Scripts\python.exe -m venv .venvs\award_b_minimal
.\.venvs\award_b_minimal\Scripts\python.exe -m pip install --upgrade pip
.\.venvs\award_b_minimal\Scripts\python.exe -m pip install -r award_b_workspace\requirements.txt
```

Status: passed.

## Validation Commands

```powershell
.\.venvs\award_b_minimal\Scripts\python.exe --version
```

Status: passed. Output: `Python 3.11.9`.

```powershell
.\.venvs\award_b_minimal\Scripts\python.exe -c "import sys; print('Award B Python:', sys.executable)"
```

Status: passed.

```powershell
.\.venvs\award_b_minimal\Scripts\python.exe -c "import numpy, pandas, sklearn, matplotlib, reportlab, PIL, docx; print('Award B minimal imports passed.')"
```

Status: passed.

```powershell
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\run_award_b.py --data-dir award_b_workspace\data --output-dir award_b_workspace\reports --quick
```

Status: passed.

## Notes

- `run_award_b.py` wrote `award_b_workspace/reports/scaffold_report.md`.
- Award B remains lightweight and CPU-only.
- No torch, tensorflow, CUDA package, LightGBM, XGBoost, OpenCV, or large forecasting library was installed for Award B.
- Matplotlib emitted a cache warning because `C:\Users\ZLF\.matplotlib` is not writable.
