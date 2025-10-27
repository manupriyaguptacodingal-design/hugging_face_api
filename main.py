import os
import requests

API_URL = "https://router.huggingface.co/hf-inference/models/distilbert-base-uncased-finetuned-sst-2-english"
API_KEY = os.getenv("HF_API_KEY")  # MUST be set in your shell

def classify_text(text):
    if not API_KEY:
        raise SystemExit("HF_API_KEY not set. Run: export HF_API_KEY='hf_xxx...' in your shell.")

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {"inputs": text}

    try:
        resp = requests.post(API_URL, headers=headers, json=payload, timeout=30)
    except requests.RequestException as e:
        print("Network/request error:", e)
        return None

    # Debug output: status + headers + raw body (repr to reveal invisible chars)
    print("HTTP status:", resp.status_code)
    print("Response headers:", dict(resp.headers))
    body = resp.text
    print("Raw body (repr):", repr(body[:1000]))   # show up to first 1000 chars safely

    # Common handling
    if resp.status_code == 401:
        print("Unauthorized (401). Check HF_API_KEY value, scopes, or that the token is active.")
        return None
    if len(body.strip()) == 0:
        print("Empty response body (no JSON).")
        return None

    # Try to parse JSON safely
    try:
        return resp.json()
    except ValueError:
        print("Response is not valid JSON. Server returned plain text or HTML.")
        return None

if __name__ == "__main__":
    print(classify_text("I love this product! It's great."))