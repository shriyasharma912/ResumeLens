"""Checks that inputs contain enough evidence for resume-to-role matching."""

import re


WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)
ROLE_SIGNALS = re.compile(
    r"\b(?:role|position|responsibilit\w*|qualifications?|requirements?|"
    r"required|preferred|experience|skills?|candidate|hiring|"
    r"engineer|developer|researcher|analyst|designer|manager|intern|"
    r"teacher|nurse|accountant|specialist|consultant|coordinator|technician)\b",
    re.IGNORECASE,
)
RESUME_SECTIONS = (
    r"(?:(?:professional|work|relevant|employment|research|industry|volunteer)\s+)?experience",
    r"(?:(?:technical|key|core|professional)\s+)?skills|technical proficiencies|core competencies",
    r"(?:education(?: and training)?|academic background|qualifications)",
    r"(?:(?:selected|personal|academic|research|technical|professional|key)\s+)?projects|portfolio",
    r"(?:certifications?|licenses?|credentials|awards|achievements|publications)",
    r"(?:professional summary|career objective|profile|objective|summary)",
)
NON_RESUME_TITLE = re.compile(
    r"^(?:(?:course|internal|continuous|self|written)\s+)?"
    r"(?:assessment|assignment|examination|question paper|quiz|invoice|receipt)"
    r"(?:\s|:|$)", re.IGNORECASE,
)


def job_description_error(text):
    if not text or len(text) > 12_000:
        return "Enter a job description up to 12,000 characters."
    words = WORDS.findall(text.lower())
    if len(words) < 8 or len(set(words)) < 5 or not ROLE_SIGNALS.search(text):
        return "Add at least 8 words describing the role, responsibilities, or required skills."
    return None


def looks_like_resume(text):
    if len(WORDS.findall(text)) < 20:
        return False
    lines = [line.strip().lstrip("•-– ") for line in text.splitlines() if line.strip()]
    if any(NON_RESUME_TITLE.match(line) for line in lines[:3]):
        return False
    sections = sum(
        any(re.match(rf"^(?:{heading})(?:\s*[:|–-]|\s*$)", line, re.IGNORECASE)
            for line in lines)
        for heading in RESUME_SECTIONS
    )
    if sections >= 2:
        return True

    # Some PDF exporters flatten headings and body text onto one line.
    opening = " ".join(lines)[:600]
    contact = re.search(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", opening)
    dated = re.search(r"\b(?:19|20)\d{2}\b", text)
    role = re.search(r"\b(?:intern\w*|engineer|developer|analyst|assistant|manager|researcher|designer|specialist)\b", text, re.I)
    education = re.search(r"\b(?:university|college|bachelor|master|b\.\s?tech|btech|degree|diploma)\b", text, re.I)
    return bool(contact and dated and role and education)
