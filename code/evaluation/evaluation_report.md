# Evaluation Report

## Performance Metrics

| Strategy | Status Acc | Status F1 | Issue Acc | Issue F1 |
|----------|------------|-----------|-----------|----------|
| A | 0.20 | 0.07 | 0.60 | 0.60 |
| B | 0.20 | 0.07 | 0.60 | 0.67 |

## Operational Analysis

### Strategy A
- Prompt Tokens: 4053
- Candidate Tokens: 3964
- Images Processed: 8
- Estimated Cost (Sample Set): $0.002533

### Strategy B
- Prompt Tokens: 4543
- Candidate Tokens: 4044
- Images Processed: 8
- Estimated Cost (Sample Set): $0.002594

### Production Considerations
We use `tenacity` for exponential backoff retries on `ResourceExhausted` errors to gracefully handle RPM limits.
Multi-image inputs are natively grouped into single generation calls to minimize total request counts.
