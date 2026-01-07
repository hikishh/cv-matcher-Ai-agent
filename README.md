# CV Matcher — Local Folder (Python + Streamlit)

A local-first CV matcher you can run on your laptop. No email/Graph—**folder only**.

**What it does**
- Scans a **local folder** for CV files (`.pdf`, `.docx`, `.rtf`, `.txt`)
- Extracts text
- Computes **semantic similarity** using sentence embeddings (MiniLM, 384-dim)
- Computes **skills coverage** for Required & Nice-to-have lists
- (Optional) Adds **LLM-based judging** (OpenAI *or* local **Ollama**)
- Supports **chunked matching** so long CVs don’t get penalized
- Streamlit UI + CSV export

---

## Quick start

```bash
# 0) (Optional but recommended) Use a virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 1) Install dependencies
pip install -r requirements.txt

# 2) Run the app
streamlit run src/app.py
```

Open **http://localhost:8501**. Use the sidebar to choose a **folder**, paste a **JD**, and enter skills. 
Try the ready-made samples in the `samples/` folder.

> On first run, `sentence-transformers` will download `all-MiniLM-L6-v2` to your Hugging Face cache.
> If you prefer an offline copy, place the model under `models/all-MiniLM-L6-v2` and set:
> `EMBEDDING_MODEL_PATH=models/all-MiniLM-L6-v2`

---

## Optional: LLM judging

You can add a second “semantic opinion” from an LLM (useful for nuanced alignment) and blend it into the overall score.

### A) OpenAI
Set your key and enable in the UI:
```bash
# macOS/Linux
export OPENAI_API_KEY=sk-...

# Windows (PowerShell)
setx OPENAI_API_KEY "sk-..."   # then open a new shell
```
Default model in UI: `gpt-4o-mini` (edit as you like).

### B) Local LLM via Ollama
Install Ollama and pull a model (e.g., `llama3.1:8b`):
```bash
# https://ollama.com/
ollama pull llama3.1:8b
```
Then in the UI:
- Provider: **Ollama**
- Model: `llama3.1:8b`
- Ensure Ollama is running (defaults to `http://localhost:11434`).

> If both OpenAI and Ollama are configured, choosing **Auto** will try OpenAI first, then Ollama.

---

## Advanced toggles
- **Chunk long CVs**: split into overlapping chunks; take the **max** similarity vs. the JD (often improves recall).
- **Fuzzy skills**: catch near-matches (e.g., `postgres` vs `postgresql`).
- **Weights**: tune how much each signal contributes (embeddings vs. skills vs. LLM).

---

## File types
- `.pdf` (text-based), `.docx`, `.rtf`, `.txt`
> Legacy `.doc` is not supported by default.

---

## Samples
- `samples/JD1_Senior_Java_Backend.txt`
- `samples/JD2_Data_Engineer.txt`
- `samples/Aria_Jones.txt`
- `samples/Ben_Lee.txt`

Use the samples folder as your scan target while testing.

---

## Ideas for advanced features
- 🔎 **Per-skill evidence highlighting** (showing the exact matching sentences)
- 🧠 **Years-of-experience extraction** (LLM or rule-based) with weighting
- 🧱 **Multi-JD batch mode** (score the same folder vs. multiple roles)
- ♻️ **De-dup + clustering** to group similar CVs and pick representatives
- 📈 **Calibration curves** (compare LLM vs. embedding semantics)
- 👤 **PII redaction** for safer sharing (name/email/phone masking)
- 🕑 **Recency weighting** (recent roles count more)
- 🧾 **ATS export** (CSV/JSON for downstream systems)
- 🧪 **Active learning** (thumbs up/down to fine-tune a small classifier on top)

Enjoy!
