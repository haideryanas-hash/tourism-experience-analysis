"""
Excel deliverable: Cleaned_Tourism_Dataset.xlsx
===============================================
Summary (live formulas) | Master_Dataset | Dim_User | Dim_Attraction | Cleaning_Log | Data_Dictionary

Run:  python -m src.export_excel
"""
from __future__ import annotations

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from . import config as cfg

FONT = "Arial"
HEAD_FILL = PatternFill("solid", fgColor="1F6F8B")
OUT = cfg.PROC_DIR / "Cleaned_Tourism_Dataset.xlsx"


def write_sheet(wb: Workbook, name: str, df: pd.DataFrame, widths: dict | None = None, date_cols=()) -> None:
    ws = wb.create_sheet(name)
    ws.append(list(df.columns))
    for row in df.itertuples(index=False):
        ws.append([None if (isinstance(v, float) and pd.isna(v)) else (v.to_pydatetime() if isinstance(v, pd.Timestamp) else v) for v in row])
    for c in ws[1]:
        c.font = Font(name=FONT, bold=True, color="FFFFFF", size=10)
        c.fill = HEAD_FILL
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 30
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for i, col in enumerate(df.columns, 1):
        w = (widths or {}).get(col, min(max(len(str(col)) + 3, 11), 42))
        ws.column_dimensions[get_column_letter(i)].width = w
    for col in date_cols:
        j = list(df.columns).index(col) + 1
        for r in range(2, len(df) + 2):
            ws.cell(r, j).number_format = "yyyy-mm-dd"


def main() -> None:
    master = pd.read_csv(cfg.MASTER_CSV, parse_dates=["VisitDate"])
    users = pd.read_csv(cfg.USER_CSV)
    attrs = pd.read_csv(cfg.ATTRACTION_CSV)
    log = pd.read_csv(cfg.CLEANING_LOG_CSV)
    dd = pd.read_csv(cfg.METRICS_DIR / "data_dictionary.csv")
    n = len(master)

    wb = Workbook()
    wb._named_styles["Normal"].font = Font(name=FONT, size=10)          # Arial everywhere
    ws = wb.active
    ws.title = "Summary"
    ws.sheet_view.showGridLines = False
    ws["A1"] = "Tourism Experience Analytics - Cleaned Dataset"
    ws["A1"].font = Font(name=FONT, size=16, bold=True, color="1F6F8B")
    ws["A2"] = "Output of the cleaning pipeline (src/data_cleaning.py). Raw files: 10 Excel workbooks (Transaction, User, City, Country, Region, Continent, Mode, Type, Item, Updated_Item)."
    ws["A2"].font = Font(name=FONT, size=10, italic=True, color="5B6672")

    rows = [
        ("Headline figures (live formulas over Master_Dataset)", None, None),
        ("Visits (rows)", f"=COUNTA(Master_Dataset!A2:A{n + 1})", "#,##0"),
        ("Average rating", f"=AVERAGE(Master_Dataset!Q2:Q{n + 1})", "0.000"),
        ("Share of visits rated 4-5 stars", f'=COUNTIF(Master_Dataset!Q2:Q{n + 1},">=4")/COUNT(Master_Dataset!Q2:Q{n + 1})', "0.0%"),
        ("First visit year", f"=MIN(Master_Dataset!C2:C{n + 1})", "0"),
        ("Last visit year", f"=MAX(Master_Dataset!C2:C{n + 1})", "0"),
        ("Missing cells in the master table", f"=COUNTBLANK(Master_Dataset!A2:Y{n + 1})", "#,##0"),
        ("Distinct figures (static - distinct counts computed in pandas)", None, None),
        ("Travellers (distinct UserId)", int(master["UserId"].nunique()), "#,##0"),
        ("Rated attractions (distinct AttractionId)", int(master["AttractionId"].nunique()), "0"),
        ("Origin countries", int(master["Country"].nunique()), "0"),
    ]
    r = 4
    for label, val, fmt in rows:
        ws.cell(r, 1, label)
        if val is None:
            ws.cell(r, 1).font = Font(name=FONT, bold=True, color="FFFFFF")
            ws.cell(r, 1).fill = HEAD_FILL; ws.cell(r, 2).fill = HEAD_FILL
        else:
            c = ws.cell(r, 2, val); c.number_format = fmt; c.alignment = Alignment(horizontal="right")
            if isinstance(val, int):
                c.font = Font(name=FONT, color="0000FF")                  # blue = hard-coded input
        r += 1
    r += 1
    ws.cell(r, 1, "Sheets").font = Font(name=FONT, bold=True)
    for name, desc in [("Master_Dataset", "One row per visit: transaction + traveller geography + attraction attributes (analysis-ready)."),
                       ("Dim_User", "One row per traveller with corrected continent / region / country / city (CityRelinked = TRUE if the city link was repaired)."),
                       ("Dim_Attraction", "All 1,698 attractions. IsRated = TRUE for the 30 real attractions that have transactions; the rest are generic catalogue placeholders."),
                       ("Cleaning_Log", "Every cleaning step: issue found, action taken, rows affected."),
                       ("Data_Dictionary", "Column definitions.")]:
        r += 1
        ws.cell(r, 1, name).font = Font(name=FONT, bold=True, color="1F6F8B")
        ws.cell(r, 2, desc)
    ws.column_dimensions["A"].width = 58
    ws.column_dimensions["B"].width = 120

    write_sheet(wb, "Master_Dataset", master, date_cols=["VisitDate"],
                widths={"Attraction": 34, "AttractionType": 26, "AttractionTypeGroup": 22, "Region": 22, "Continent": 22, "Country": 22, "City": 22,
                        "VisitDate": 12, "AttractionCountry": 16})
    write_sheet(wb, "Dim_User", users)
    write_sheet(wb, "Dim_Attraction", attrs, widths={"Attraction": 40, "AttractionAddress": 40, "AttractionType": 26, "AttractionTypeGroup": 22})
    write_sheet(wb, "Cleaning_Log", log, widths={"Table": 22, "Issue": 80, "Action": 80, "RowsAffected": 14, "Step": 7})
    for row in wb["Cleaning_Log"].iter_rows(min_row=2):
        for c in row[2:4]:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    write_sheet(wb, "Data_Dictionary", dd, widths={"Column": 36, "Description": 90, "Source": 28})
    wb.save(OUT)
    print(f"Saved {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
