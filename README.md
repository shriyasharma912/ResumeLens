# ResumeLens

PromptX · Bennett University · SCSE4041 · Milestone 2 · Problem C9

Upload a text-based PDF resume and paste a job description. ResumeLens computes a match score and identifies skill gaps. Qwen2.5 1.5B Instruct selects a feedback focus and proposes conservative edits to project lines. The interface displays the original evidence beside each accepted edit.

## Start the demo

Prerequisites are Python 3.11 or 3.12 and Ollama. Start the Ollama application or run `ollama serve` in a separate terminal. Then run:

```sh
ollama pull qwen2.5:1.5b
export RESUMELENS_MODEL=qwen2.5:1.5b
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app.main:app
```

On Windows use `.venv\Scripts\activate` for activation and set `$env:RESUMELENS_MODEL = "qwen2.5:1.5b"` in PowerShell. Open <http://127.0.0.1:8000/demo>. Select `evidence/sample.pdf`, paste `evidence/job-description.txt`, and choose **Analyze resume**. First use may download the MiniLM embedding model and load Qwen into memory. Use synthetic or de-identified resumes.

## Prompt workflow

- One final prompt is integrated, stored at `app/prompts/v3.txt`.
- V1 reproduces the Milestone 1 baseline. V2 pins the computed score and asks for source quotes. V3 adds a constrained response schema, explicit data boundaries, and source line IDs.
- The Ollama service runs on loopback by default. The model receives the job description, computed score and skills, and selected project lines. It does not receive the original PDF. Common contact patterns are filtered from selected resume lines.
- The application pins the displayed score and validates suggested edits against the identified original line. If the model selects a line and supplies no acceptable edit, the app can apply a narrow wording edit that moves a named programming language closer to the start of the line. Numeric tokens must match and a rewrite may use only words already present in that line. These checks constrain wording and do not establish semantic equivalence. Read the proposed change before using it.
- Blank descriptions, empty PDFs, and malformed PDFs return actionable errors. If Ollama is unavailable the matching results still appear.

## Evidence and reproduction

`evidence/` contains synthetic fixtures, prompt experiment outputs, endpoint test results, browser verification, and rerun scripts.

```sh
python evidence/verify.py
PYTHONPATH=. python evidence/compare.py
```

The training data and legacy attrition route are included for source continuity. The main demo focuses on resume matching and feedback. Legacy model outputs are experimental and should not be used for hiring decisions.

The verified local run used the official Qwen2.5 1.5B Instruct Q4_K_M GGUF imported under the alias `resumelens-qwen:1.5b`. To reproduce that exact setup, download `qwen2.5-1.5b-instruct-q4_k_m.gguf` from the Qwen/Qwen2.5-1.5B-Instruct-GGUF model repository into the project root and run `ollama create resumelens-qwen:1.5b -f Modelfile`. Set `RESUMELENS_MODEL=resumelens-qwen:1.5b` before starting the app. Model weights are downloaded separately.
