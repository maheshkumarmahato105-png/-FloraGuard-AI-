import pandas as pd

def main():
    df = pd.read_csv("experiments/FG-ROI-EXPERIMENT-001/all_evaluation_predictions.csv")
    pd_df = df[df["dataset"] == "plantdoc"].copy()
    print(f"Total PlantDoc test images: {len(pd_df)}")

    # 1. Categories of acceptance/rejection pairing
    both_accepted = pd_df[(pd_df["group_a_accepted"] == True) & (pd_df["group_b_accepted"] == True)]
    baseline_acc_roi_rej = pd_df[(pd_df["group_a_accepted"] == True) & (pd_df["group_b_accepted"] == False)]
    roi_acc_baseline_rej = pd_df[(pd_df["group_a_accepted"] == False) & (pd_df["group_b_accepted"] == True)]
    both_rejected = pd_df[(pd_df["group_a_accepted"] == False) & (pd_df["group_b_accepted"] == False)]

    print(f"\n=== PAIRED ACCEPTANCE / REJECTION BREAKDOWN (N = 236) ===")
    print(f"1. Both Accepted:                     {len(both_accepted):3d} ({len(both_accepted)/236*100:.2f}%)")
    print(f"2. Baseline Accepted, ROI Rejected:   {len(baseline_acc_roi_rej):3d} ({len(baseline_acc_roi_rej)/236*100:.2f}%)")
    print(f"3. ROI Accepted, Baseline Rejected:   {len(roi_acc_baseline_rej):3d} ({len(roi_acc_baseline_rej)/236*100:.2f}%)")
    print(f"4. Both Rejected:                     {len(both_rejected):3d} ({len(both_rejected)/236*100:.2f}%)")
    print(f"Total:                                {len(both_accepted) + len(baseline_acc_roi_rej) + len(roi_acc_baseline_rej) + len(both_rejected):3d}")

    # Inspect images where Baseline was Accepted, but ROI was Rejected
    print("\n--- BASELINE ACCEPTED, ROI REJECTED SAMPLES ---")
    for _, r in baseline_acc_roi_rej.iterrows():
        print(f"  {r['image_filename']}: GT={r['canonical_class']} | Baseline: {r['group_a_status']}({r['group_a_pred_class']}, conf={r['group_a_conf']:.3f}, correct={r['group_a_correct']}) -> ROI: {r['group_b_status']}")

    # Inspect images where ROI was Accepted, but Baseline was Rejected
    print("\n--- ROI ACCEPTED, BASELINE REJECTED SAMPLES ---")
    for _, r in roi_acc_baseline_rej.iterrows():
        print(f"  {r['image_filename']}: GT={r['canonical_class']} | Baseline: {r['group_a_status']} -> ROI: {r['group_b_status']}({r['group_b_pred_class']}, conf={r['group_b_conf']:.3f}, correct={r['group_b_correct']})")

    # 2. Within Both Accepted (N = len(both_accepted)):
    pred_unchanged = both_accepted[both_accepted["group_a_pred_class"] == both_accepted["group_b_pred_class"]]
    pred_changed = both_accepted[both_accepted["group_a_pred_class"] != both_accepted["group_b_pred_class"]]

    print(f"\n=== WITHIN SAMPLES ACCEPTED BY BOTH PIPELINES (N = {len(both_accepted)}) ===")
    print(f"A. Prediction Unchanged:              {len(pred_unchanged):3d} ({len(pred_unchanged)/len(both_accepted)*100:.2f}%)")
    print(f"B. Prediction Changed:                {len(pred_changed):3d} ({len(pred_changed)/len(both_accepted)*100:.2f}%)")

    print("\n--- SAMPLES WHERE PREDICTION CHANGED (BOTH ACCEPTED) ---")
    for _, r in pred_changed.iterrows():
        print(f"  {r['image_filename']}: GT={r['canonical_class']}")
        print(f"    Baseline: {r['group_a_pred_class']} (conf={r['group_a_conf']:.3f}, correct={r['group_a_correct']})")
        print(f"    ROI:      {r['group_b_pred_class']} (conf={r['group_b_conf']:.3f}, correct={r['group_b_correct']})")

    # 3. Exact correctness within Both Accepted
    a_correct_both = both_accepted["group_a_correct"].sum()
    b_correct_both = both_accepted["group_b_correct"].sum()
    print(f"\nExact Correctness within Both Accepted (N = {len(both_accepted)}):")
    print(f"  Baseline Exact Correct:  {a_correct_both} / {len(both_accepted)} ({a_correct_both/len(both_accepted)*100:.2f}%)")
    print(f"  ROI Exact Correct:       {b_correct_both} / {len(both_accepted)} ({b_correct_both/len(both_accepted)*100:.2f}%)")

    # 4. Item 5: Healthy-versus-diseased performance on the IDENTICAL images accepted by both pipelines
    print(f"\n=== HEALTHY VS DISEASED ON IDENTICAL BOTH-ACCEPTED IMAGES (N = {len(both_accepted)}) ===")
    both_acc = both_accepted.copy()
    both_acc["a_is_pred_healthy"] = both_acc["group_a_pred_class"].apply(lambda c: "healthy" in str(c).lower())
    both_acc["b_is_pred_healthy"] = both_acc["group_b_pred_class"].apply(lambda c: "healthy" in str(c).lower())

    a_bin_correct = (both_acc["a_is_pred_healthy"] == both_acc["is_healthy_gt"]).sum()
    b_bin_correct = (both_acc["b_is_pred_healthy"] == both_acc["is_healthy_gt"]).sum()

    print(f"Baseline Binary Correct:  {a_bin_correct} / {len(both_accepted)} ({a_bin_correct/len(both_accepted)*100:.2f}%)")
    print(f"ROI Binary Correct:       {b_bin_correct} / {len(both_accepted)} ({b_bin_correct/len(both_accepted)*100:.2f}%)")
    print(f"Binary Difference (B - A): {b_bin_correct - a_bin_correct} samples ({(b_bin_correct - a_bin_correct)/len(both_accepted)*100:.2f}%)")

    # Show cases where binary prediction differed
    bin_diff = both_acc[both_acc["a_is_pred_healthy"] != both_acc["b_is_pred_healthy"]]
    print(f"\nSamples where Binary Classification Changed (N = {len(bin_diff)}):")
    for _, r in bin_diff.iterrows():
        print(f"  {r['image_filename']}: GT={r['canonical_class']} (GT Healthy={r['is_healthy_gt']})")
        print(f"    Baseline: {r['group_a_pred_class']} (Pred Healthy={r['a_is_pred_healthy']})")
        print(f"    ROI:      {r['group_b_pred_class']} (Pred Healthy={r['b_is_pred_healthy']})")

if __name__ == "__main__":
    main()
