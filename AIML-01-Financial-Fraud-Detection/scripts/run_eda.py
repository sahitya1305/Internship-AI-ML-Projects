"""Write the EDA report (HTML + JSON) to reports/eda/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.eda import save_eda_report
from src.data.loader import load_dataset

print("EDA report written to", save_eda_report(load_dataset()))
