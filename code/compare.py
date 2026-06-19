import pandas as pd

pred = pd.read_csv('evaluation/sample_predictions.csv')
expected = pd.read_csv('../dataset/sample_claims.csv')

merged = pred.merge(expected, on='user_id', suffixes=('_pred', '_exp'))
mismatches = merged[merged['issue_type_pred'] != merged['issue_type_exp']]

for _, row in mismatches.iterrows():
    print(row['user_id'], '| claim_object:', row['claim_object_exp'])
    print('  expected :', row['issue_type_exp'])
    print('  predicted:', row['issue_type_pred'])
    print('  claim    :', str(row['user_claim_exp'])[:100])
    print()