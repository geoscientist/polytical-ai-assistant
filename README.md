# Political Compass: RAG Assistant for Party Program Analysis

> **Branch `v2-multimodal-assistant`** adds multimodal capabilities — see [v2 section](#v2-multimodal-assistant) below.
> **Branch `v3-fake-detector`** adds AI-generated content detection — see [v3 section](#v3-fake-detector) below.

A Retrieval-Augmented Generation (RAG) system for analyzing policy documents of Russian political parties. Ask a question, and the system will find relevant excerpts from party programs and generate an analytical answer.

## Architecture

```text
+-----------------------------------------------------+
|                   Streamlit UI                      |
|              political_assistant.py                 |
+-----------------------+-----------------------------+
                        |
                        v
+-----------------------------------------------------+
|              RAG Pipeline (rag_pipeline.py)         |
+--------------+---------------+----------------------+
|  FAISS       |  HuggingFace  |  OpenRouter LLM      |
|  Vector DB   |  Embeddings   |  (free models)       |
+--------------+---------------+----------------------+
                        ^
                        |
+-----------------------------------------------------+
|              Ingestion (ingest.py)                  |
|  PDF/TXT -> Chunks -> Embeddings -> FAISS Index      |
+-----------------------------------------------------+
```

## Quick Start

```bash
# 1. Install dependencies.
poetry install

# 2. Configure environment variables.
cp .env.example .env
# Edit .env and add OPENROUTER_API_KEY.

# 3. Run indexing. The project already includes kprf_2021.pdf.
poetry run python ingest.py

# 4. Start the application.
poetry run streamlit run political_assistant.py
```

## Student Assignment

The base project contains one party program (KPRF). Your task is to extend the system and build a full political compass.

### Step 1. Add Other Party Programs

Add documents to the `data/` directory. File names must follow this format:

```text
{party}_{year}.pdf   or   {party}_{year}.txt
```

Example file names:

```text
ldpr_2021.pdf
edinaya_rossiya_2021.pdf
spravedlivaya_rossiya_2021.pdf
novye_lyudi_2021.pdf
yabloko_2021.pdf
```

Recommended dataset:

| Party | Years | Sources |
|-------|-------|---------|
| KPRF | 2016, 2021 | kprf.ru/party/program |
| LDPR | 2016, 2021 | ldpr.ru/programm |
| United Russia | 2016, 2021 | er.ru/activity/docs |
| A Just Russia | 2016, 2021 | spravedlivo.ru |
| New People | 2021 | newpeople.ru |
| Yabloko | 2016, 2021 | yabloko.ru/program |

After adding documents, rebuild the index:

```bash
poetry run python ingest.py --force-rebuild
```

> **Tip:** You can download PDFs from official party websites. If a PDF is unavailable, copy the program text into a `.txt` file.

### Step 2. Tune Vector Search

Open [ingest.py](ingest.py) and experiment with chunking parameters:

```python
# Current settings around line 60 in ingest.py:
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,      # chunk size in characters
    chunk_overlap=150,   # overlap between chunks
    separators=["\n\n", "\n", ". ", " ", ""],
)
```

**Task:** Try different `chunk_size` values (500, 800, 1200) and `chunk_overlap` values (50, 150, 250). How do they affect answer quality? Record your results.

**Extra:** Change the embedding model in `ingest.py` and `rag_pipeline.py`:

```python
# Options, ordered by quality up / speed down:
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"   # ~120MB, fast
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"    # ~280MB
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"   # ~560MB, best quality
```

### Step 3. Improve Prompts

Open [rag_pipeline.py](rag_pipeline.py). Find the `SINGLE_SYSTEM_PROMPT` and `COMPARE_SYSTEM_PROMPT` variables.

**Task:** Modify the prompts for different scenarios:

1. **Basic analysis** - the current prompt for one party.
2. **Comparative analysis** - the current prompt for comparison.
3. **Quote search** - a prompt that returns exact quotes from party programs.
4. **Ideological classification** - a prompt that places a party on a political compass (left/right, liberal/conservative).

Example prompt rule change:

```python
SINGLE_SYSTEM_PROMPT = """You are a neutral political analyst...

Answer rules:
1. [your rules]
...
```

**Hint:** A good political analysis prompt should:

- Prevent hallucinations by requiring references to the text.
- Define the answer structure.
- Explicitly handle missing information.
- Ensure a neutral tone.

### Step 4. Improve the Interface

Open [political_assistant.py](political_assistant.py) and add:

1. **Source counter chips:**

   ```python
   # Show parties found in the sources as colored badges.
   for party in set(doc.metadata.get("party_display") for doc in docs):
       st.badge(party)
   ```

2. **Example questions** with quick buttons for common queries:

   ```python
   example_questions = [
       "What do parties say about the retirement age?",
       "How do parties approach small business?",
       "What is each party's position on foreign policy?",
   ]
   for q in example_questions:
       if st.button(q):
           handle_user_input(q, pipeline, config)
   ```

3. **Year filter** to choose programs from 2016 or 2021.

4. **Answer export** with a button to copy the answer and sources.

## Test Questions

After adding several parties, test the system:

| Category | Question |
|----------|----------|
| Economy | What are the parties' positions on industrial nationalization? |
| Social policy | What support measures for pensioners do the parties propose? |
| Foreign policy | How do the parties assess Russia's relations with the West? |
| Ideology | Which parties use the term "patriotism", and how do they interpret it? |
| Missing data | What do the parties think about cryptocurrencies? Expected answer: "not found". |

## Project Structure

```text
.
+-- political_assistant.py  # Streamlit UI
+-- rag_pipeline.py         # RAG: search and answer generation
+-- ingest.py               # Document indexing
+-- pyproject.toml          # Poetry dependencies
+-- .env.example            # Environment variable template
+-- data/
    +-- kprf_2021.pdf       # Example document (KPRF)
```

## Grading Criteria

| Criterion | Weight |
|-----------|--------|
| Data loading and processing (3+ parties, metadata) | 15% |
| Vector search tuning (parameter experiments) | 15% |
| RAG answer quality (relevance, no hallucinations) | 25% |
| Prompt quality (neutrality, structure, rules) | 20% |
| Interface improvements | 15% |
| Presentation and architecture explanation | 10% |

## Useful Links

- [LangChain RAG Tutorial](https://python.langchain.com/docs/tutorials/rag/)
- [OpenRouter free models](https://openrouter.ai/models?q=free)
- [Streamlit Chat Documentation](https://docs.streamlit.io/develop/api-reference/chat)
- [FAISS Vector Store (LangChain)](https://python.langchain.com/docs/integrations/vectorstores/faiss/)
- [Multilingual E5 Embeddings](https://huggingface.co/intfloat/multilingual-e5-small)

---

## v2: Multimodal Assistant

> **Branch:** `v2-multimodal-assistant`
>
> All vision models run **locally** — no external API for image or video analysis.

### What's new in v2

| Feature | File | Task |
|---------|------|------|
| Zero-shot image classification (CLIP) | [clip_classifier.py](clip_classifier.py) | Task 1 |
| Visual Q&A (LLaVA via Ollama) | [llava_vqa.py](llava_vqa.py) | Task 2 |
| Video ingestion (Whisper + LLaVA + FAISS) | [ingest_multimodal.py](ingest_multimodal.py) | Task 3 |
| Extended RAG with video search | [rag_pipeline_v2.py](rag_pipeline_v2.py) | — |
| 3-tab Streamlit UI | [political_assistant_v2.py](political_assistant_v2.py) | — |

### Architecture v2

```text
+----------------------------------------------------------+
|             political_assistant_v2.py                    |
|   Tab 1: Text RAG | Tab 2: Images | Tab 3: Video Search  |
+------------------+-----------+---------------------------+
                   |           |
        +----------+    +------+----------+
        |               |                 |
+-------+------+ +------+------+ +--------+------+
| CLIP-ViT     | | LLaVA       | | Whisper       |
| (zero-shot   | | (VQA via    | | (ASR, local)  |
|  retrieval)  | |  Ollama)    | +-------+-------+
+--------------+ +-------------+         |
        |                                v
        |                       +--------+-------+
        |                       | Frame sampler  |
        |                       | (opencv, 1fps) |
        |                       +--------+-------+
        |                                |
        +--------------------------------+
                         |
              +----------+----------+
              |   FAISS Vector DB   |
              | faiss_index (text)  |
              | faiss_index_v2 (AV) |
              +---------------------+
```

### Local model stack

| Component | Model | Storage |
|-----------|-------|---------|
| Image classification | `openai/clip-vit-base-patch32` (HuggingFace) | ~400 MB |
| Visual Q&A | `llava` (Ollama, 4-bit) | ~4 GB |
| Speech-to-text | `openai/whisper-base` | ~150 MB |
| Text embeddings | `intfloat/multilingual-e5-small` (existing) | ~120 MB |

Runs on CPU; Apple Silicon MPS acceleration is used automatically for CLIP.

### Prerequisites

```bash
# 1. Install Ollama and pull llava
brew install ollama
ollama pull llava
ollama serve          # keep running in a separate terminal

# 2. Install Python dependencies (from the v2 branch)
git checkout v2-multimodal-assistant
poetry install
```

**Hardware:** 8 GB RAM minimum, 16 GB recommended (for LLaVA). Apple Silicon M-series or modern Intel Mac.

### Quick start (v2)

```bash
# Step 1 – index text documents (same as v1)
python ingest.py

# Step 2 – index campaign videos (optional, for Tab 3)
python ingest_multimodal.py --videos data/videos/

# Step 3 – launch the multimodal app
streamlit run political_assistant_v2.py
```

### Data guide

#### Task 1 — Images for CLIP (100 images across 5 categories)

Place images in `data/images/` named as `party_category_NNN.jpg`, e.g. `kprf_rally_001.jpg`.

| Category | Russian | Where to find |
|----------|---------|---------------|
| `rally` | Митинг/акция | kprf.ru, ldpr.ru, Wikimedia Commons |
| `candidate portrait` | Портрет кандидата | cikrf.ru (open data), party websites |
| `policy infographic` | Инфографика программы | VK-groups of parties, party websites |
| `attack ad` | Атакующая реклама | YouTube party channels, meduza.io |
| `constituent meeting` | Встреча с избирателями | Regional party news |

Create `data/labels.json` for evaluation:
```json
{"kprf_rally_001.jpg": "rally", "ldpr_portrait_001.jpg": "candidate portrait", ...}
```

#### Task 2 — Images for LLaVA VQA

| Type | Content | Source |
|------|---------|--------|
| Protest photos | Акции КПРФ, ЛДПР 2018–2024 | Wikimedia Commons, ТАСС |
| Candidate portraits | Кандидаты ГД 2021 | cikrf.ru |
| Debate screenshots | Дебаты Первый канал / Россия-1 | YouTube |

#### Task 3 — Videos for multimodal RAG (5 videos, 2–3 min each)

Place in `data/videos/` named as `party_year_topic.mp4`:

| File | Content |
|------|---------|
| `kprf_2021_campaign.mp4` | Предвыборный ролик КПРФ 2021 |
| `ldpr_2021_zhirinovsky.mp4` | Речь Жириновского на съезде |
| `er_2021_medvedev.mp4` | Выступление Медведева на съезде ЕР |
| `debate_2021_healthcare.mp4` | Дебаты о здравоохранении (ЦИК 2021) |
| `sr_2021_mironov.mp4` | Программная речь Миронова |

Sources: official YouTube channels of КПРФ TV, ЛДПР, Единая Россия; search «Дебаты ЦИК 2021».

### CLI reference (v2)

```bash
# Task 1: classify images
python clip_classifier.py --images data/images/ --template canonical
python clip_classifier.py --images data/images/ --template political --eval data/labels.json

# Task 2: VQA on a single image
python llava_vqa.py --image data/images/sample.jpg --question expression
python llava_vqa.py --image data/images/sample.jpg   # all 4 questions

# Task 3: ingest videos
python ingest_multimodal.py --videos data/videos/ --whisper-model base
python ingest_multimodal.py --videos data/videos/ --no-frames  # transcripts only

# Run the v2 app
streamlit run political_assistant_v2.py
```

### v2 Grading Criteria

| Criterion | Weight |
|-----------|--------|
| CLIP classification accuracy + confusion matrix | 20% |
| LLaVA VQA accuracy + error analysis | 20% |
| Video pipeline: transcription + frame descriptions | 25% |
| Search interface (Tab 3: results with timestamps + frames) | 20% |
| Code quality and local-only execution | 15% |

---

## v3: Fake Detector

> **Branch:** `v3-fake-detector` (based on `v2-multimodal-assistant`)
>
> All models run **locally** — no external API. Adds a fourth "Fake Detector" tab to the assistant.

### What's new in v3

| Feature | File | Task |
|---------|------|------|
| AI-text detection (perplexity + RoBERTa) | [fake_detector.py](fake_detector.py) | Core (required) |
| Image deepfake detection (ViT) | [fake_detector.py](fake_detector.py) | Optional |
| 4-tab Streamlit UI | [political_assistant_v3.py](political_assistant_v3.py) | — |

### Task description

**Goal:** Extend your political assistant to detect whether political content was generated by AI.

**Core task (required):** Text fake detection.

The assistant should take a political statement — from a social media post, press release, or speech transcript — and output the probability that the text was generated by AI.

Example interaction:

```
User:      "Наша партия обеспечит устойчивый экономический рост и повысит
            уровень жизни граждан в соответствии с международными стандартами."
Assistant: "This text is 84% likely to be AI-generated.
            Suspicious patterns: unusually low perplexity (21.3),
            no colloquialisms detected, high sentence uniformity.
            Exercise caution when using this statement as a source."
```

**Optional extension:** Image deepfake detection — upload a political photo and check if it is AI-generated or manipulated.

### Architecture v3

```text
+----------------------------------------------------------+
|             political_assistant_v3.py                    |
| Tab 1: Text RAG | Tab 2: Images | Tab 3: Video | Tab 4: Fake |
+------------------+-----------+----------+----------------+
                                           |
                              +-----------+----------+
                              |   fake_detector.py   |
                              |                      |
                    +---------+--------+   +---------+-------+
                    | Method A         |   | Method B        |
                    | GPT-2 Perplexity |   | RoBERTa         |
                    | (gpt2, ~548 MB)  |   | chatgpt-detect  |
                    +------------------+   | (~498 MB)       |
                                           +-----------------+
                              |
                    +---------+--------+
                    | Optional         |
                    | ViT Deepfake     |
                    | (~330 MB)        |
                    +------------------+
```

### Local model stack

| Component | Model | Storage |
|-----------|-------|---------|
| Perplexity scorer | `gpt2` (HuggingFace) | ~548 MB |
| AI-text classifier | `Hello-SimpleAI/chatgpt-detector-roberta` | ~498 MB |
| Image deepfake (optional) | `Wvolf/ViT-Deepfake-Detection` | ~330 MB |

Models download automatically on first use. All run locally on CPU or Apple Silicon MPS.

### Quick start (v3)

```bash
git checkout v3-fake-detector
poetry install

# Start the assistant (no extra setup needed for Fake Detector tab)
streamlit run political_assistant_v3.py
```

### Implementation options

#### Option A — GPT-2 Perplexity (simplest)

```python
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch, math

model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

def get_perplexity(text):
    inputs = tokenizer(text, return_tensors="pt", max_length=1024, truncation=True)
    with torch.no_grad():
        loss = model(inputs.input_ids, labels=inputs.input_ids).loss
    return math.exp(loss.item())  # lower = more AI-like
```

Interpretation: human text ~50–250+, AI-generated text ~10–45.

#### Option B — RoBERTa classifier (recommended)

```python
from transformers import pipeline

detector = pipeline(
    "text-classification",
    model="Hello-SimpleAI/chatgpt-detector-roberta",
    truncation=True,
    max_length=512,
)
result = detector("Your political text here")
# → [{"label": "LABEL_1", "score": 0.87}]
# LABEL_1 = AI-generated probability
```

#### Option C — Both methods combined

```python
from fake_detector import analyze_text

result = analyze_text("Ваш текст здесь...", method="both")
# result["confidence"]  → 0-1 probability of AI generation
# result["patterns"]    → list of suspicious patterns
# result["explanation"] → human-readable verdict
```

### Student Tasks (v3)

These are the parts of the code you need to write yourself. Each task is marked with a `# TODO` comment in the source file.

#### Task 1 · CLIP image classification — [`clip_classifier.py`](clip_classifier.py)

**Step 1 — Add new image categories**

Open [clip_classifier.py](clip_classifier.py) and find the `CATEGORIES` list (line ~17). Add 2–3 new categories that make sense for Russian political science. For example:

```python
CATEGORIES = [
    "rally",
    "candidate portrait",
    ...
    "party congress",       # ← your addition
    "press conference",     # ← your addition
]
```

Then re-run classification and compare confusion matrices before and after.

**Step 2 — Write your own prompt template**

Find the `PROMPT_TEMPLATES` dict (line ~25). Add one new template with a descriptive key:

```python
PROMPT_TEMPLATES = {
    "canonical": "a photo of a {}",
    ...
    "your_key": "a 2021 Russian election photograph of a {}",  # ← your addition
}
```

Run: `python clip_classifier.py --images data/images/ --template your_key`

Compare the accuracy vs. the `canonical` template. Explain the difference in your report.

---

#### Task 2 · LLaVA visual Q&A — [`llava_vqa.py`](llava_vqa.py)

**Step 1 — Add new VQA questions**

Open [llava_vqa.py](llava_vqa.py) and find the `QUESTIONS` dict (line ~25). Add 2 new questions useful for political image analysis:

```python
QUESTIONS = {
    ...
    "party_symbols": "What political party symbols or logos are visible? List each one.",  # ← your addition
    "crowd_size":    "How many people are visible? Choose: single person, small group (2–10), large crowd (10+).",  # ← your addition
}
```

Run your questions on 5 images. Where does LLaVA succeed and where does it fail?

---

#### Task 3 · Fake text detector — [`fake_detector.py`](fake_detector.py)

**Step 1 — Calibrate the perplexity threshold**

Find `_PPL_AI_THRESHOLD` (line ~37). Run the detector on 5–10 texts from your dataset using `--method perplexity`. Record the perplexity values. Then update the threshold:

```python
_PPL_AI_THRESHOLD = 45.0  # ← change this based on your experiments
```

**Step 2 — Add a new pattern rule**

Find the `# TODO (Task 3 · Step 2)` block inside `analyze_patterns()`. Implement at least one new rule. Example — detecting bureaucratic vocabulary:

```python
bureaucratic = re.findall(
    r"\b(обеспечение|реализация|в рамках|в соответствии|эффективный)\b",
    text.lower()
)
if len(bureaucratic) > 3:
    flags.append(f"Heavy bureaucratic vocabulary ({len(bureaucratic)} markers)")
```

Test your rule on 3 real + 3 AI texts. Does it add useful signal or create false positives?

---

### CLI reference (v3)

```bash
# Single text analysis
python fake_detector.py --text "Кандидат обещал снизить налоги на 50%."

# Use both methods
python fake_detector.py --text "..." --method both

# Image deepfake check
python fake_detector.py --image data/images/candidate.jpg

# Batch evaluation against labeled dataset
python fake_detector.py --batch data/test_texts.json --output results.json
```

### Data guide

#### Text data — what to collect and label

**Real human-written texts (label: `"human"`):**

| Source | Content | Where to find |
|--------|---------|---------------|
| Стенограммы Госдумы | Речи депутатов 2018–2024 | duma.gov.ru → Стенограммы заседаний |
| Официальные заявления | Пресс-релизы партий | kprf.ru/party/news, ldpr.ru/news |
| Партийные программы | Предвыборные документы 2021 | уже в `data/` (КПРФ) |
| Интервью политиков | Прямая речь лидеров | kommersant.ru, vedomosti.ru |
| Новостные репортажи | Цитаты из новостей | tass.ru, ria.ru |

**AI-generated texts (label: `"ai"`):**

Generate 20–30 examples using ChatGPT or Claude with these prompts:
- `"Напиши предвыборное обещание кандидата о снижении налогов на 150-200 слов"`
- `"Напиши официальное заявление партии о пенсионной реформе в официальном стиле"`
- `"Напиши речь политика на митинге против коррупции (200 слов)"`
- `"Напиши программный тезис о развитии здравоохранения в России"`

Save to: `data/fake_texts/human/` and `data/fake_texts/ai_generated/`

**Dataset format (`data/test_texts.json`):**

```json
[
  {
    "text": "Товарищи, наша партия стоит на страже интересов...",
    "label": "human",
    "source": "kprf.ru",
    "party": "КПРФ",
    "year": 2021
  },
  {
    "text": "Наша партия придерживается комплексного подхода...",
    "label": "ai",
    "source": "generated-chatgpt",
    "party": null,
    "prompt": "Напиши предвыборное обещание о снижении налогов"
  }
]
```

**Recommended minimum dataset:** 20 human + 20 AI-generated texts (40 total).

#### Image data — deepfake detection (optional)

| Label | Content | Sources |
|-------|---------|---------|
| `"real"` | Официальные портреты кандидатов | cikrf.ru (открытые данные), фото ТАСС/РИА |
| `"fake"` | AI-generated political portraits | Midjourney, DALL-E, Stable Diffusion |

**Image label format (`data/fake_images/labels.json`):**
```json
{
  "candidate_real_001.jpg": "real",
  "candidate_fake_001.jpg": "fake"
}
```

**Recommended minimum dataset:** 10 real + 10 fake images (20 total).

### Deliverables

1. **Working text detector** integrated into the assistant (Tab 4)
2. **Demo of 5+ test cases** — show the assistant analysing real and AI-generated political statements, with confidence scores and pattern explanations
3. **Short report (1–2 pages):**
   - Which method did you choose (A/B/C) and why?
   - Accuracy on your test dataset (precision, recall, F1)
   - False positive / false negative analysis: which types of text are hardest to classify?
   - Limitations: what does the detector miss?

### v3 Grading Criteria

| Criterion | Weight |
|-----------|--------|
| Working text detector (any method) integrated into UI | 25% |
| Detection accuracy on labeled test dataset (≥40 texts) | 25% |
| Pattern analysis: explains WHY text is flagged | 15% |
| Demo: 5+ annotated test cases with commentary | 20% |
| Report: error analysis + limitations | 15% |
| **Bonus:** Image deepfake detection working | +10% |