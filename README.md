# HackerRank Orchestrate: Multi-Modal Evidence Review

This repository contains the final submission for the HackerRank Orchestrate 24-hour hackathon. The system implements a robust, modular, and optimized Multi-Modal Vision-Language Model (VLM) pipeline for evaluating insurance and damage claims across cars, laptops, and packages.

## Approach Overview

Our architecture utilizes a 4-stage verification pipeline that systematically ingests user claims, visual evidence, and user history to output deterministic, schema-compliant evaluations. 

### 1. Chain-of-Thought (CoT) Structured Verification
Instead of relying on standard Zero-Shot classification, we implemented **Strategy B**, enforcing a structured Chain-of-Thought protocol. By injecting a strict JSON Schema into the system prompt, the VLM is forced to generate a step-by-step `visual_reasoning_trace` *before* attempting to populate the categorical enum fields (`claim_status`, `issue_type`, etc.). This dramatically improved classification accuracy and eliminated VLM hallucination.

### 2. Prompt Engineering & Fraud Detection
We identified common VLM failure modes (such as defaulting to `not_enough_information` when encountering image glare) and mitigated them via three injected **Critical Evaluation Rules**:
1. **Separate Risk From Decision:** The model is instructed to treat risks (e.g., low light) as metadata. If damage is visible despite the risk, it must make a definitive call.
2. **Define Contradiction:** If an item is clearly intact, the model is forced to label it as `contradicted`.
3. **Multi-Image Consistency (Fraud Check):** The model actively cross-references multiple images for brand/model mismatches (e.g., an HP logo in one image and a Dell logo in another) to catch fraudulent claims, tagging them with `claim_mismatch`.

### 3. Image Processing & Token Optimization
To bypass strict Tokens-Per-Minute (TPM) limits on free-tier APIs and to drastically accelerate local execution on LM Studio, we implemented an advanced image-stitching module:
- Multiple uploaded images are concatenated side-by-side into a single PIL image.
- The composite image is downscaled to a `256x256` resolution footprint.
- This ensures the VLM receives all visual perspectives simultaneously while only paying the token cost of a single, low-resolution image.

### 4. Performance Tuning
To ensure the pipeline could run rapidly on local, open-weights hardware (e.g., `gemma-4-e4b` via LM Studio), we appended a **Critical Performance Rule** restricting the reasoning trace to a single sentence. We also capped the `max_tokens` API parameter at `350` to prevent the VLM from hanging on infinite generation loops.

## Repository Layout
- `code/main.py`: The production entry point that processes `dataset/claims.csv` and streams predictions.
- `code/pipeline.py`: The core VLM integration, containing the Pydantic schemas, prompt engineering, and image stitching logic.
- `output.csv`: The final generated predictions.
- `README.md`: Setup instructions and methodology.

## Setup Instructions
1. Install dependencies: `pip install pandas python-dotenv pillow openai tenacity scikit-learn`
2. Update `.env` with your preferred OpenAI-compatible endpoint (e.g., LM Studio, Groq, OpenRouter).
3. Run `python code/main.py` to generate predictions.
