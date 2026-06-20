import os
import sys
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, f1_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import verify_claim

def run_evaluation():
    load_dotenv(override=True)
    
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sample_csv = os.path.join(base_dir, 'dataset', 'sample_claims.csv')
    history_csv = os.path.join(base_dir, 'dataset', 'user_history.csv')
    reqs_csv = os.path.join(base_dir, 'dataset', 'evidence_requirements.csv')
    
    print(f"Loading data from {base_dir}...")
    df_sample = pd.read_csv(sample_csv)
    df_history = pd.read_csv(history_csv)
    df_reqs = pd.read_csv(reqs_csv)

    strategies = ['A', 'B']
    results = {}
    
    for strategy in strategies:
        print(f"\n--- Running Strategy {strategy} ---")
        preds = []
        true_status = []
        true_issue = []
        pred_status = []
        pred_issue = []
        
        total_prompt_tokens = 0
        total_candidate_tokens = 0
        total_images = 0
        
        for idx, row in df_sample.iterrows():
            print(f"Processing {row['user_id']} ({idx+1}/{len(df_sample)})")
            true_status.append(row['claim_status'])
            true_issue.append(row['issue_type'])
            
            image_paths_str = row['image_paths']
            if isinstance(image_paths_str, str):
                total_images += len([p for p in image_paths_str.split(";") if p.strip()])
            
            res, usage = verify_claim(row, df_history, df_reqs, strategy=strategy, base_path=base_dir)
            preds.append(res)
            
            pred_status.append(res.get('claim_status', 'not_enough_information'))
            pred_issue.append(res.get('issue_type', 'unknown'))
            
            total_prompt_tokens += usage['prompt_tokens']
            total_candidate_tokens += usage['candidate_tokens']

        acc_status = accuracy_score(true_status, pred_status)
        f1_status = f1_score(true_status, pred_status, average='weighted', zero_division=0)
        acc_issue = accuracy_score(true_issue, pred_issue)
        f1_issue = f1_score(true_issue, pred_issue, average='weighted', zero_division=0)
        
        results[strategy] = {
            'acc_status': acc_status,
            'f1_status': f1_status,
            'acc_issue': acc_issue,
            'f1_issue': f1_issue,
            'prompt_tokens': total_prompt_tokens,
            'candidate_tokens': total_candidate_tokens,
            'images': total_images
        }
        
        print(f"Strategy {strategy} Status Acc: {acc_status:.2f}, F1: {f1_status:.2f}")
        print(f"Strategy {strategy} Issue Acc: {acc_issue:.2f}, F1: {f1_issue:.2f}")

    report_path = os.path.join(os.path.dirname(__file__), 'evaluation_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Evaluation Report\n\n")
        f.write("## Performance Metrics\n\n")
        f.write("| Strategy | Status Acc | Status F1 | Issue Acc | Issue F1 |\n")
        f.write("|----------|------------|-----------|-----------|----------|\n")
        for s in strategies:
            r = results[s]
            f.write(f"| {s} | {r['acc_status']:.2f} | {r['f1_status']:.2f} | {r['acc_issue']:.2f} | {r['f1_issue']:.2f} |\n")
            
        f.write("\n## Operational Analysis\n\n")
        for s in strategies:
            r = results[s]
            cost = (r['prompt_tokens'] / 1_000_000 * 0.075) + (r['candidate_tokens'] / 1_000_000 * 0.3) + (r['images'] * 0.00013)
            f.write(f"### Strategy {s}\n")
            f.write(f"- Prompt Tokens: {r['prompt_tokens']}\n")
            f.write(f"- Candidate Tokens: {r['candidate_tokens']}\n")
            f.write(f"- Images Processed: {r['images']}\n")
            f.write(f"- Estimated Cost (Sample Set): ${cost:.6f}\n\n")
            
        f.write("### Production Considerations\n")
        f.write("We use `tenacity` for exponential backoff retries on `ResourceExhausted` errors to gracefully handle RPM limits.\n")
        f.write("Multi-image inputs are natively grouped into single generation calls to minimize total request counts.\n")
        
    print(f"\nReport written to {report_path}")

if __name__ == "__main__":
    run_evaluation()
