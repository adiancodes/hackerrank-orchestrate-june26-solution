import os
import sys
import pandas as pd
import time
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from pipeline import verify_claim

def run_production():
    load_dotenv(override=True)
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    claims_csv = os.path.join(base_dir, 'dataset', 'claims.csv')
    history_csv = os.path.join(base_dir, 'dataset', 'user_history.csv')
    reqs_csv = os.path.join(base_dir, 'dataset', 'evidence_requirements.csv')
    output_csv = os.path.join(base_dir, 'output.csv')
    
    print(f"Loading data from {base_dir}...")
    df_claims = pd.read_csv(claims_csv)
    df_history = pd.read_csv(history_csv)
    df_reqs = pd.read_csv(reqs_csv)

    output_rows = []
    
    for idx, row in df_claims.iterrows():
        print(f"Processing {row['user_id']} ({idx+1}/{len(df_claims)})")
        
        res, _ = verify_claim(row, df_history, df_reqs, strategy='B', base_path=base_dir)
        
        output_row = {
            'user_id': row['user_id'],
            'image_paths': row['image_paths'],
            'user_claim': row['user_claim'],
            'claim_object': row['claim_object'],
            'evidence_standard_met': str(res.get('evidence_standard_met', False)).lower(),
            'evidence_standard_met_reason': res.get('evidence_standard_met_reason', ''),
            'risk_flags': res.get('risk_flags', 'none'),
            'issue_type': res.get('issue_type', 'unknown'),
            'object_part': res.get('object_part', 'unknown'),
            'claim_status': res.get('claim_status', 'not_enough_information'),
            'claim_status_justification': res.get('claim_status_justification', ''),
            'supporting_image_ids': res.get('supporting_image_ids', 'none'),
            'valid_image': str(res.get('valid_image', False)).lower(),
            'severity': res.get('severity', 'unknown')
        }
        output_rows.append(output_row)

    df_output = pd.DataFrame(output_rows)
    
    expected_cols = [
        'user_id', 'image_paths', 'user_claim', 'claim_object',
        'evidence_standard_met', 'evidence_standard_met_reason', 'risk_flags',
        'issue_type', 'object_part', 'claim_status', 'claim_status_justification',
        'supporting_image_ids', 'valid_image', 'severity'
    ]
    df_output = df_output[expected_cols]
    
    df_output.to_csv(output_csv, index=False)
    print(f"\nProcessing complete. Wrote {len(df_output)} rows to {output_csv}")

if __name__ == "__main__":
    run_production()
