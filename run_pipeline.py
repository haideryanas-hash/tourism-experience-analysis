"""
Run the whole project end-to-end (or one step).

    python run_pipeline.py                 # everything (~15 min on one CPU core)
    python run_pipeline.py --only clean    # a single step
    python run_pipeline.py --from segment  # resume from a step

Steps: clean -> eda -> regression -> cls_compare -> cls_tune -> cls_final -> cls_ablate
       -> segment -> recommend -> sql -> excel
Then launch the app:  streamlit run app/streamlit_app.py
"""
import argparse
import importlib
import sys
import time

STEPS = [
    ("clean", "src.data_cleaning", None),
    ("eda", "src.eda", None),
    ("regression", "src.train_regression", None),
    ("cls_compare", "src.train_classification", "compare"),
    ("cls_tune", "src.train_classification", "tune"),
    ("cls_final", "src.train_classification", "final"),
    ("cls_ablate", "src.train_classification", "ablate"),
    ("segment", "src.segmentation", None),
    ("recommend", "src.recommender", None),
    ("sql", "src.sql_analysis", None),
    ("excel", "src.export_excel", None),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=[s[0] for s in STEPS])
    ap.add_argument("--from", dest="start", choices=[s[0] for s in STEPS])
    args = ap.parse_args()
    names = [s[0] for s in STEPS]
    todo = [s for s in STEPS if (args.only is None or s[0] == args.only)
            and (args.start is None or names.index(s[0]) >= names.index(args.start))]
    for name, module, stage in todo:
        t = time.time()
        print(f"\n{'=' * 70}\n>> {name}\n{'=' * 70}")
        mod = importlib.import_module(module)
        if stage:
            sys.argv = [module, "--stage", stage]
        mod.main()
        print(f"<< {name} finished in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
