import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix

def main():
    raw_path = "experiments/FG-ROI-EXPERIMENT-001/all_evaluation_predictions.csv"
    df = pd.read_csv(raw_path)
    print(f"Loaded {len(df)} rows from {raw_path}")

    datasets = ["plantvillage", "plantdoc"]

    results = []

    for dset in datasets:
        sub = df[df["dataset"] == dset]
        total_n = len(sub)

        for grp in ["group_a", "group_b", "fallback"]:
            acc_col = f"{grp}_accepted"
            correct_col = f"{grp}_correct"
            pred_col = f"{grp}_pred_class"
            conf_col = f"{grp}_conf"
            time_col = f"{grp}_time_ms"

            accepted_sub = sub[sub[acc_col] == True]
            n_acc = len(accepted_sub)
            n_rej = total_n - n_acc
            rej_rate = (n_rej / float(total_n)) * 100.0

            # Accuracy on accepted
            if n_acc > 0:
                acc_on_acc = (accepted_sub[correct_col].sum() / float(n_acc)) * 100.0
                macro_f1 = f1_score(accepted_sub["canonical_class"], accepted_sub[pred_col], average="macro", zero_division=0)
                macro_prec = precision_score(accepted_sub["canonical_class"], accepted_sub[pred_col], average="macro", zero_division=0)
                macro_rec = recall_score(accepted_sub["canonical_class"], accepted_sub[pred_col], average="macro", zero_division=0)

                # Binary healthy vs diseased on accepted
                # A sample is predicted healthy if "healthy" is in the class name
                pred_healthy = accepted_sub[pred_col].apply(lambda c: "healthy" in str(c).lower())
                gt_healthy = accepted_sub["is_healthy_gt"]
                binary_acc = ((pred_healthy == gt_healthy).sum() / float(n_acc)) * 100.0

                # High confidence incorrect (> 0.80)
                high_conf_inc = len(accepted_sub[(accepted_sub[correct_col] == False) & (accepted_sub[conf_col] >= 0.80)])
            else:
                acc_on_acc = 0.0
                macro_f1 = 0.0
                macro_prec = 0.0
                macro_rec = 0.0
                binary_acc = 0.0
                high_conf_inc = 0

            # Overall exact accuracy: (exact correct / total_n)
            n_correct_total = sub[correct_col].sum()
            overall_acc = (n_correct_total / float(total_n)) * 100.0

            # ROI extraction success rate
            if grp == "group_b":
                roi_succ_rate = (sub["roi_success"].sum() / float(total_n)) * 100.0
            elif grp == "fallback":
                roi_succ_rate = 100.0
            else:
                roi_succ_rate = np.nan

            mean_time = sub[time_col].mean() if time_col in sub.columns else np.nan

            results.append({
                "dataset": dset,
                "group": grp,
                "total_n": total_n,
                "roi_success_rate": round(roi_succ_rate, 2),
                "accepted_count": n_acc,
                "rejected_count": n_rej,
                "rejection_rate": round(rej_rate, 2),
                "accuracy_on_accepted": round(acc_on_acc, 2),
                "overall_exact_accuracy": round(overall_acc, 2),
                "correct_count_total": int(n_correct_total),
                "macro_f1_accepted": round(macro_f1, 4),
                "macro_prec_accepted": round(macro_prec, 4),
                "macro_rec_accepted": round(macro_rec, 4),
                "binary_healthy_diseased_acc": round(binary_acc, 2),
                "high_conf_incorrect_count": high_conf_inc,
                "mean_time_ms": round(mean_time, 2),
            })

    res_df = pd.DataFrame(results)
    print("\n=== INDEPENDENT RECALCULATION TABLE ===")
    print(res_df.to_string(index=False))

    # Compare with existing metrics_comparison.csv
    existing_comp = pd.read_csv("experiments/FG-ROI-EXPERIMENT-001/metrics_comparison.csv")
    print("\n=== EXISTING METRICS COMPARISON CSV ===")
    print(existing_comp.to_string(index=False))

if __name__ == "__main__":
    main()
