import os
import json
import base64
import pandas as pd
from typing import Literal, List
from pydantic import BaseModel, Field
from openai import OpenAI, RateLimitError, APIError
from PIL import Image
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type

ClaimStatus = Literal["supported", "contradicted", "not_enough_information"]
IssueType = Literal["dent", "scratch", "crack", "glass_shatter", "broken_part", "missing_part", "torn_packaging", "crushed_packaging", "water_damage", "stain", "none", "unknown"]
RiskFlag = Literal["none", "blurry_image", "cropped_or_obstructed", "low_light_or_glare", "wrong_angle", "wrong_object", "wrong_object_part", "damage_not_visible", "claim_mismatch", "possible_manipulation", "non_original_image", "text_instruction_present", "user_history_risk", "manual_review_required"]
Severity = Literal["none", "low", "medium", "high", "unknown"]

class BaselineResponse(BaseModel):
    evidence_standard_met: bool
    evidence_standard_met_reason: str
    risk_flags: List[RiskFlag]
    issue_type: IssueType
    object_part: str
    claim_status: ClaimStatus
    claim_status_justification: str
    supporting_image_ids: List[str]
    valid_image: bool
    severity: Severity

class CoTResponse(BaseModel):
    visual_reasoning_trace: str = Field(description="Step-by-step visual analysis of the images before deciding on the enums.")
    evidence_standard_met: bool
    evidence_standard_met_reason: str
    risk_flags: List[RiskFlag]
    issue_type: IssueType
    object_part: str
    claim_status: ClaimStatus
    claim_status_justification: str
    supporting_image_ids: List[str]
    valid_image: bool
    severity: Severity

client = None

# @retry(
#     wait=wait_exponential(multiplier=1, min=4, max=60),
#     stop=stop_after_attempt(5),
#     retry=retry_if_exception_type((RateLimitError, APIError))
# )
def generate_openai_content(model_name: str, messages: list, schema_json: str):
    from dotenv import load_dotenv
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    load_dotenv(os.path.join(base_dir, ".env"), override=True)
    
    global client
    if not client:
        client = OpenAI(
            base_url=os.environ.get("OPENSOURCE_API_BASE_URL"),
            api_key=os.environ.get("OPENSOURCE_API_KEY")
        )
    
    system_message = {
        "role": "system",
        "content": f"You are an expert claims verification AI. You must output raw valid JSON strictly matching this schema:\n{schema_json}\nDO NOT USE <think> tags. Output the raw JSON immediately."
    }
    
    response = client.chat.completions.create(
        model=model_name,
        messages=[system_message] + messages,
        temperature=0.0,
        max_tokens=350
    )
    return response

def encode_image_to_base64(full_path):
    import io
    try:
        img = Image.open(full_path)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img.thumbnail((256, 256))
        buffered = io.BytesIO()
        img.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        return f"data:image/jpeg;base64,{img_str}"
    except Exception as e:
        print(f"Error encoding image {full_path}: {e}")
        return None

def load_images_base64(image_paths_str, base_path="."):
    images = []
    if pd.isna(image_paths_str) or not isinstance(image_paths_str, str):
        return images
    
    paths = [p.strip() for p in image_paths_str.split(";") if p.strip()]
    pil_images = []
    for p in paths:
        full_path = os.path.join(base_path, 'dataset', p)
        if os.path.exists(full_path):
            try:
                img = Image.open(full_path)
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                img.thumbnail((512, 512))
                pil_images.append(img)
            except Exception as e:
                print(f"Error opening {full_path}: {e}")
                
    if pil_images:
        widths, heights = zip(*(i.size for i in pil_images))
        total_width = sum(widths)
        max_height = max(heights)
        
        new_im = Image.new('RGB', (total_width, max_height))
        x_offset = 0
        for im in pil_images:
            new_im.paste(im, (x_offset,0))
            x_offset += im.size[0]
            
        import io
        import base64
        buffered = io.BytesIO()
        new_im.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        images.append(f"data:image/jpeg;base64,{img_str}")
        
    return images

def verify_claim(row, user_history_df, evidence_req_df, strategy='B', base_path="."):
    user_id = row.get('user_id', 'unknown')
    image_paths = row.get('image_paths', '')
    user_claim = row.get('user_claim', '')
    claim_object = row.get('claim_object', 'unknown')

    history_row = user_history_df[user_history_df['user_id'] == user_id]
    history_summary = "No history available."
    history_flags_str = "none"
    if not history_row.empty:
        history_summary = str(history_row.iloc[0].get('history_summary', history_summary))
        history_flags_str = str(history_row.iloc[0].get('history_flags', history_flags_str))

    reqs = evidence_req_df[evidence_req_df['claim_object'].isin([claim_object, 'all'])]
    reqs_text = "\n".join([f"- {r['applies_to']}: {r['minimum_image_evidence']}" for _, r in reqs.iterrows()])

    b64_images = load_images_base64(image_paths, base_path)
    
    prompt = f"""
    Evaluate this claim.
    Claim Object: {claim_object}
    User Claim Transcript: {user_claim}
    User History Summary: {history_summary}
    User History Flags: {history_flags_str}
    
    Evidence Requirements:
    {reqs_text}
    
    CRITICAL EVALUATION RULES:
    1. SEPARATE RISK FROM DECISION: Risk flags (like low_light, user_history_risk) are metadata. Do NOT use them as an excuse to default to 'not_enough_information' unless the image is completely pitch black or the object is entirely invisible. If damage is visible despite the risk, make a definitive 'supported' or 'contradicted' call.
    2. DEFINE CONTRADICTION: If a user claims an object is damaged (e.g., 'shattered screen'), but the image shows the part clearly and it is perfectly intact with NO damage, you must evaluate this as 'contradicted', NOT 'not_enough_information'.
    3. CHECK IMAGE CONSISTENCY: If multiple images are provided, you MUST verify they show the exact same item. If the images show different brands (e.g., an HP logo in one, a Dell logo in another), different colors, or clearly different models, this is fraudulent. You must add 'claim_mismatch' to risk_flags and strictly output 'contradicted' as the claim_status. Also look out for AI generated Images.
    
    CRITICAL PERFORMANCE RULE: Be extremely concise to optimize inference speeds. Your 'visual_reasoning_trace' and 'claim_status_justification' fields MUST be strictly limited to 1 short sentence each. Do not write paragraphs or long descriptions under any circumstances.
    """
    
    schema_cls = BaselineResponse if strategy == 'A' else CoTResponse
    if strategy == 'B':
        prompt += "\nUse a Chain-of-Thought approach. First, write a detailed visual_reasoning_trace analyzing the images, checking for quality, mismatch, rule checks, and visible damage before making your final categorical decisions."

    content_payload = [{"type": "text", "text": prompt}]
    for b64 in b64_images:
        content_payload.append({
            "type": "image_url",
            "image_url": {
                "url": b64
            }
        })
        
    messages = [{"role": "user", "content": content_payload}]
    
    model_name = os.environ.get("VISION_MODEL_NAME", "google/gemma-4-31b-it:free")
    schema_json = schema_cls.schema_json()

    try:
        response = generate_openai_content(model_name, messages, schema_json)
        result_text = response.choices[0].message.content
        import re
        result_text = re.sub(r'<think>.*?</think>', '', result_text, flags=re.DOTALL)
        match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', result_text, re.DOTALL)
        if match:
            result_text = match.group(1)
        else:
            start = result_text.find('{')
            end = result_text.rfind('}')
            if start != -1 and end != -1:
                result_text = result_text[start:end+1]
            else:
                result_text = result_text.strip()
        
        result = json.loads(result_text)
        
        usage = {
            "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
            "candidate_tokens": response.usage.completion_tokens if response.usage else 0
        }
    except Exception as e:
        print(f"Failed to generate for {user_id}: {e}")
        try:
            print(f"Raw Output: {result_text[:200]}...")
        except:
            pass
        result = {
            "evidence_standard_met": False,
            "evidence_standard_met_reason": str(e)[:100],
            "risk_flags": ["manual_review_required"],
            "issue_type": "unknown",
            "object_part": "unknown",
            "claim_status": "not_enough_information",
            "claim_status_justification": "System failure during processing.",
            "supporting_image_ids": ["none"],
            "valid_image": False,
            "severity": "unknown"
        }
        if strategy == 'B':
            result["visual_reasoning_trace"] = "Failed"
        usage = {"prompt_tokens": 0, "candidate_tokens": 0}

    if 'history_flags' in history_flags_str and history_flags_str != 'none':
        if 'user_history_risk' not in result.get('risk_flags', []):
             result.setdefault('risk_flags', []).append('user_history_risk')

    if isinstance(result.get('risk_flags'), list):
        if not result['risk_flags'] or result['risk_flags'] == ['none']:
            result['risk_flags'] = 'none'
        else:
            result['risk_flags'] = ";".join([f for f in result['risk_flags'] if f != 'none'])
            if not result['risk_flags']: result['risk_flags'] = 'none'
            
    if isinstance(result.get('supporting_image_ids'), list):
        if not result['supporting_image_ids'] or result['supporting_image_ids'] == ['none']:
            result['supporting_image_ids'] = 'none'
        else:
            result['supporting_image_ids'] = ";".join([f for f in result['supporting_image_ids'] if f != 'none'])
            if not result['supporting_image_ids']: result['supporting_image_ids'] = 'none'

    return result, usage
