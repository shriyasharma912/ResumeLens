import json
import os
import re
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

PROMPTS = Path(__file__).with_name("prompts")
MODEL = os.environ.get("RESUMELENS_MODEL", "resumelens-qwen:1.5b")
FOCUS_LABELS = {
    "matched_skills": "Highlight evidence of the matched skills in your strongest project bullets.",
    "missing_skills": "Review the listed gaps. Add evidence only for skills you have actually used.",
    "structure": "Use clear section headings and describe your work in specific project bullets.",
}
SCHEMA = {
    "type": "object",
    "required": ["focus", "rewrites"],
    "additionalProperties": False,
    "properties": {
        "focus": {"enum": list(FOCUS_LABELS)},
        "rewrites": {
            "type": "array", "maxItems": 3,
            "items": {
                "type": "object", "required": ["line_id", "rewrite"],
                "additionalProperties": False,
                "properties": {"line_id": {"type": "integer"}, "rewrite": {"type": "string"}},
            },
        },
    },
}
TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#%'-]*(?:\.[A-Za-z0-9+#%'-]+)*")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*%?")
PERSONAL = re.compile(r"@|https?://|(?:\+?\d[(). -]*){9,}", re.I)
ACTION = re.compile(r"\b(built|created|designed|developed|implemented|tested|led|managed|"
                    r"analyzed|analysed|wrote|launched|deployed|improved|reduced|increased|"
                    r"resolved|automated|maintained|documented|reviewed|trained|completed)\b", re.I)


def resume_lines(text):
    lines = []
    for line in text.splitlines():
        line = line.strip(" \t•-")
        if 20 <= len(line) <= 300 and ACTION.search(line) and not PERSONAL.search(line):
            lines.append({"line_id": len(lines) + 1, "text": line})
            if len(lines) == 20:
                break
    return lines


def request_model(system, user, schema=None):
    body = {
        "model": MODEL,
        "stream": False,
        "format": schema or "json",
        "options": {"temperature": 0, "seed": 42, "num_predict": 160 if schema else 420, "num_gpu": 0, "num_thread": 2, "num_ctx": 2048},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    base = os.environ.get("RESUMELENS_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    req = Request(f"{base}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(req, timeout=50) as response:
        return json.load(response)["message"]["content"]


def feedback_input(text, job, match):
    return {
        "score": match["match_score"],
        "matched_skills": [s for s in match["matched_skills"] if not s.startswith("No ")],
        "missing_skills": [s for s in match["missing_skills"] if not s.startswith("No ")],
        "resume_lines": resume_lines(text),
        "job_description": job[:6000],
    }


def word_counts(text):
    return Counter("article" if token in ("a", "an") else token for token in TOKEN.findall(text.casefold()))


def is_supported_edit(original, rewrite):
    return (
        rewrite.casefold().rstrip(".") != original.casefold().rstrip(".")
        and Counter(NUMBER.findall(original)) == Counter(NUMBER.findall(rewrite))
        and not (word_counts(rewrite) - word_counts(original))
    )


def move_tool_forward(original):
    pattern = (
        r"(Built|Created|Developed|Designed|Implemented) an? (.+?) in "
        r"(Python|Java|JavaScript|TypeScript|Rust|Ruby|Go|C\+\+|C#)( for .+)"
    )
    match = re.fullmatch(pattern, original, re.I)
    if match is None:
        return original
    verb, project, tool, purpose = match.groups()
    return f"{verb} a {tool} {project}{purpose}"


def generate_feedback(text, job, match):
    data = feedback_input(text, job, match)
    result = json.loads(request_model((PROMPTS / "v3.txt").read_text(), json.dumps(data), SCHEMA))
    focus = result["focus"]
    if focus not in FOCUS_LABELS:
        raise ValueError("Unexpected feedback focus")
    if focus != "structure" and not data[focus]:
        focus = "structure"
    originals = {line["line_id"]: line["text"] for line in data["resume_lines"]}
    accepted = []
    for item in result["rewrites"][:3]:
        line_id = item["line_id"]
        original = originals.get(line_id)
        rewrite = item["rewrite"].strip()
        if original is None or not rewrite or len(rewrite) > 300 or "\n" in rewrite:
            continue
        if any(row["line_id"] == line_id for row in accepted):
            continue
        if not is_supported_edit(original, rewrite):
            rewrite = move_tool_forward(original)
        if not is_supported_edit(original, rewrite):
            continue
        accepted.append({"line_id": line_id, "original": original, "rewrite": rewrite})
    return {
        "model": MODEL,
        "prompt_version": "v3",
        "score": data["score"],
        "matched_skills": data["matched_skills"],
        "missing_skills": data["missing_skills"],
        "focus": FOCUS_LABELS[focus],
        "rewrites": accepted,
        "message": "" if accepted else "No conservative rewrite was available for the supplied project lines.",
    }
