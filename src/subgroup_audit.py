import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

for name, path in [
    ("Baseline", "results/baseline_test_predictions.csv"),
    ("Advanced", "results/advanced_test_predictions.csv"),
    ("IndoBERT", "results/indobert_test_predictions.csv"),
]:
    df = pd.read_csv(path)
    print(f"\n{name}")
    for flag in [1, 0]:
        sub = df[df.is_gov == flag]
        y, p = sub.HS, sub.pred_hs
        print(
            f"  is_gov={flag} N={len(sub)} macroF1={f1_score(y,p,average='macro'):.4f} "
            f"precHS={precision_score(y,p):.4f} recHS={recall_score(y,p):.4f}"
        )
