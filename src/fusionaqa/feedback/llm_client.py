import json
import os
from typing import Dict, Optional
from urllib import request


def _build_prompt(structured: Dict) -> str:
    return (
        "You are an action-quality coach. Based on structured skeleton diagnostics, "
        "write concise feedback in Chinese with 3 sections: 总评, 主要问题, 改进建议。\n"
        f"Structured data:\n{json.dumps(structured, ensure_ascii=False, indent=2)}"
    )


def llm_polish_feedback(structured: Dict) -> Optional[str]:
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    if not api_key:
        return None

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You produce precise coaching feedback."},
            {"role": "user", "content": _build_prompt(structured)},
        ],
        "temperature": 0.2,
    }
    req = request.Request(
        url=f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"]
    except Exception:
        return None

