import pandas as pd

df = pd.read_csv('experiments/FG-ROI-EXPERIMENT-001/all_evaluation_predictions.csv')

print('=== 1. CASES IMPROVED BY ROI (A incorrect/uncertain, B correct) ===')
imp = df[(df['group_a_correct'] == False) & (df['group_b_correct'] == True)]
print(f'Total improved across all data: {len(imp)}')
for _, r in imp.iterrows():
    print(f"[{r['dataset']}] {r['image_filename']}: GT={r['canonical_class']} | A: {r['group_a_status']}({r['group_a_pred_class']}, conf={r['group_a_conf']}) -> B: {r['group_b_status']}({r['group_b_pred_class']}, conf={r['group_b_conf']})")

print('\n=== 2. CASES DEGRADED BY ROI (A correct, B incorrect/uncertain) ===')
deg = df[(df['group_a_correct'] == True) & (df['group_b_correct'] == False)]
print(f'Total degraded across all data: {len(deg)}')
for _, r in deg.iterrows():
    print(f"[{r['dataset']}] {r['image_filename']}: GT={r['canonical_class']} | A: {r['group_a_status']}({r['group_a_pred_class']}, conf={r['group_a_conf']}) -> B: {r['group_b_status']}({r['group_b_pred_class']}, conf={r['group_b_conf']})")

print('\n=== 3. PLANTDOC STATUS VALUE COUNTS ===')
pd_df = df[df['dataset'] == 'plantdoc']
print('Group A Status:')
print(pd_df['group_a_status'].value_counts())
print('\nGroup B Status:')
print(pd_df['group_b_status'].value_counts())

print('\n=== 4. PLANTVILLAGE STATUS VALUE COUNTS ===')
pv_df = df[df['dataset'] == 'plantvillage']
print('Group A Status:')
print(pv_df['group_a_status'].value_counts())
print('\nGroup B Status:')
print(pv_df['group_b_status'].value_counts())

print('\n=== 5. PLANTDOC CORRECT PREDICTIONS IN GROUP A & B ===')
print('Group A Correct on PlantDoc:')
print(pd_df[pd_df['group_a_correct'] == True][['image_filename', 'canonical_class', 'group_a_pred_class', 'group_a_conf']])
print('\nGroup B Correct on PlantDoc:')
print(pd_df[pd_df['group_b_correct'] == True][['image_filename', 'canonical_class', 'group_b_pred_class', 'group_b_conf']])
