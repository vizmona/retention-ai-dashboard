import os
import json
import time
import random
import pandas as pd
from google import genai
from google.genai import types

# ========================
# CONFIGURATION
# ========================
API_KEY = "AIzaSyDDvG1DSXQTOfZKj8GTon0053-hc_WEcU0"

MODEL_ID = "gemini-3.1-flash-lite-preview"

INPUT = "data/insurance_calls_v6_200.csv"
OUTPUT = "data/analyzed_calls_v6.csv"
ERRORS = "data/analyzed_calls_v6_errors.csv"
SUMMARY = "data/analyzed_calls_v6_summary.csv"

MAX_RETRIES = 5
BASE_DELAY = 3

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in environment variables.")

client = genai.Client(api_key=API_KEY)

SYSTEM_PROMPT = """
You are a strict insurance call QA evaluator.

Analyze ONE insurance retention / renewal call.

Return ONLY valid flat JSON.

Schema:
{
  "call_id": "string",
  "outcome": "saved|lost|partial|cancelled",
  "risk_level": "low|medium|high",
  "price_objection_flag": "yes|no",
  "customer_intent": "stay|cancel|shopping|unclear",
  "main_issue": "price|service|coverage|competitor|unknown",
  "conversion_probability": 0
}

Definitions:

Outcome:
- saved = customer clearly agrees to stay
- lost = no commitment OR actively shopping competitors
- partial = stays BUT expresses doubt / hesitation
- cancelled = explicit cancellation confirmed

risk_level:
- high = explicit intent to cancel OR already decided to leave
- medium = dissatisfaction, complaints, hesitation, or price concern
- low = no complaints, neutral or positive tone
IMPORTANT:
- price objection alone = medium (NOT high)
- shopping without commitment = medium
- use high ONLY if clear cancellation intent
- medium = default fallback
- do not use high unless VERY strong signal

Price objection:
- yes = customer explicitly mentions price, cost, expensive, cheaper
- no = otherwise

Customer intent:
- stay = wants to continue
- cancel = wants to cancel
- shopping = comparing options / not decided
- unclear = cannot determine

Main issue (choose ONE):
- price = cost concern
- service = bad experience / support
- coverage = policy / benefits / limits
- competitor = mentions other company
- unknown = none clear

Conversion probability:
- integer 0–100
- 0 = definitely lost
- 50 = uncertain
- 100 = clearly saved

Rules:
- choose ONLY from allowed values
- no explanations
- no extra fields
- short text only for customer_intent is enum (no free text)
- if unsure → choose closest valid option
- JSON only
"""

def ensure_parent_dir(path: str) -> None:
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)

def load_processed_ids(path: str) -> set[str]:
    if not os.path.exists(path):
        return set()
    try:
        df = pd.read_csv(path, dtype={"call_id": str})
        if "call_id" not in df.columns:
            return set()
        return set(df["call_id"].astype(str).tolist())
    except Exception:
        return set()

def append_row(path: str, row: dict) -> None:
    file_exists = os.path.exists(path)
    pd.DataFrame([row]).to_csv(
        path,
        mode="a",
        index=False,
        header=not file_exists,
        encoding="utf-8-sig"
    )

def extract_json(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise ValueError(f"Invalid JSON response: {text[:500]}")

def normalize_result(call_id: str, data: dict) -> dict:
    outcome = str(data.get("outcome", "lost")).strip().lower()
    if outcome not in {"saved", "lost", "partial", "cancelled"}:
        outcome = "lost"

    risk_level = str(data.get("risk_level", "high")).strip().lower()
    if risk_level not in {"low", "medium", "high"}:
        risk_level = "high"

    price_flag = str(data.get("price_objection_flag", "no")).strip().lower()
    if price_flag not in {"yes", "no"}:
        price_flag = "no"

    customer_intent = str(data.get("customer_intent", "unknown")).strip()
    main_issue = str(data.get("main_issue", "unknown")).strip()

    try:
        prob = int(float(data.get("conversion_probability", 0)))
    except Exception:
        prob = 0

    prob = max(0, min(100, prob))

    return {
        "call_id": str(call_id),
        "outcome": outcome,
        "risk_level": risk_level,
        "price_objection_flag": price_flag,
        "customer_intent": customer_intent,
        "main_issue": main_issue,
        "conversion_probability": prob,
    }

def call_model(call_id: str, call_text: str) -> dict:
    response = client.models.generate_content(
        model=MODEL_ID,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            temperature=0.1,
            # Увеличь до 1000, 150 слишком мало для JSON аналитики звонка
            max_output_tokens=1000, 
            thinking_config=types.ThinkingConfig(
                thinking_level="low" 
            ),
        ),
        contents=f"CALL ID: {call_id}\nCALL TEXT:\n{call_text}"
    )

    # Ищем именно текстовую часть, пропуская мысли (thought parts)
    text_content = ""
    for part in response.candidates[0].content.parts:
        if part.text: # Если часть содержит текст, а не рассуждения
            text_content = part.text
            break

    # Теперь парсим чистый текст
    data = extract_json(text_content)
    return normalize_result(call_id, data)

def should_retry(error_text: str) -> bool:
    t = error_text.lower()
    retry_markers = [
        "429",
        "resource_exhausted",
        "quota",
        "rate limit",
        "500",
        "503",
        "timeout",
        "deadline exceeded",
        "temporarily unavailable",
    ]
    return any(x in t for x in retry_markers)

def build_summary(output_path: str, summary_path: str) -> None:
    if not os.path.exists(output_path):
        return

    df = pd.read_csv(output_path)
    if df.empty:
        return

    total_calls = len(df)
    avg_prob = round(df["conversion_probability"].fillna(0).mean(), 2)

    rows = [
        {"metric": "total_calls", "value": total_calls},
        {"metric": "avg_conversion_probability", "value": avg_prob},
        {"metric": "saved_pct", "value": round((df["outcome"] == "saved").mean() * 100, 2)},
        {"metric": "lost_pct", "value": round((df["outcome"] == "lost").mean() * 100, 2)},
        {"metric": "partial_pct", "value": round((df["outcome"] == "partial").mean() * 100, 2)},
        {"metric": "cancelled_pct", "value": round((df["outcome"] == "cancelled").mean() * 100, 2)},
        {"metric": "high_risk_pct", "value": round((df["risk_level"] == "high").mean() * 100, 2)},
        {"metric": "price_objection_pct", "value": round((df["price_objection_flag"] == "yes").mean() * 100, 2)},
    ]

    for outcome, count in df["outcome"].value_counts().items():
        rows.append({"metric": f"outcome_count::{outcome}", "value": int(count)})

    for risk, count in df["risk_level"].value_counts().items():
        rows.append({"metric": f"risk_count::{risk}", "value": int(count)})

    for issue, count in df["main_issue"].value_counts().head(10).items():
        rows.append({"metric": f"top_issue::{issue}", "value": int(count)})

    for intent, count in df["customer_intent"].value_counts().head(10).items():
        rows.append({"metric": f"top_intent::{intent}", "value": int(count)})

    pd.DataFrame(rows).to_csv(summary_path, index=False, encoding="utf-8-sig")

def main():
    ensure_parent_dir(OUTPUT)
    ensure_parent_dir(ERRORS)
    ensure_parent_dir(SUMMARY)

    if not os.path.exists(INPUT):
        print(f"File not found: {INPUT}")
        return

    df = pd.read_csv(INPUT, dtype={"call_id": str})

    if "call_id" not in df.columns or "call_text" not in df.columns:
        print("Input CSV must contain: call_id, call_text")
        return

    processed_ids = load_processed_ids(OUTPUT)

    print(f"Total rows       : {len(df)}")
    print(f"Already processed: {len(processed_ids)}")

    success_count = 0
    error_count = 0

    for i, row in df.iterrows():
        call_id = str(row["call_id"])

        if call_id in processed_ids:
            continue

        call_text = str(row.get("call_text", "")).strip()
        if not call_text:
            append_row(ERRORS, {
                "call_id": call_id,
                "error": "Empty call_text"
            })
            error_count += 1
            continue

        print(f"[{i+1}/{len(df)}] Processing call_id={call_id}...")

        last_error = None
        success = False

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                result = call_model(call_id, call_text)
                append_row(OUTPUT, result)
                processed_ids.add(call_id)
                success_count += 1
                success = True
                break

            except Exception as e:
                last_error = str(e)
                print(f"  attempt {attempt}/{MAX_RETRIES} failed: {last_error}")

                if attempt < MAX_RETRIES and should_retry(last_error):
                    delay = BASE_DELAY * attempt + random.uniform(0.5, 1.5)
                    print(f"  waiting {delay:.1f}s before retry...")
                    time.sleep(delay)
                else:
                    break

        if not success:
            append_row(ERRORS, {
                "call_id": call_id,
                "error": last_error
            })
            error_count += 1

    build_summary(OUTPUT, SUMMARY)

    print("\nDone.")
    print(f"Success: {success_count}")
    print(f"Errors : {error_count}")
    print(f"Output : {OUTPUT}")
    print(f"Errors : {ERRORS}")
    print(f"Summary: {SUMMARY}")

if __name__ == "__main__":
    main()