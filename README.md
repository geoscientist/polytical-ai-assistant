# Political Compass: RAG Assistant for Party Program Analysis

> **Branch `v2-multimodal-assistant`** adds multimodal capabilities — see [v2 section](#v2-multimodal-assistant) below.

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

### Student Tasks (v2)

These are the parts of the code you need to write yourself. Each task is marked with a `# TODO` comment in the source file.

#### Task 1 · CLIP image classification — [`clip_classifier.py`](clip_classifier.py)

**Step 1 — Add new image categories**

Open [clip_classifier.py](clip_classifier.py) and find the `CATEGORIES` list (line ~17). Add 2–3 new categories relevant to Russian political science:

```python
CATEGORIES = [
    "rally",
    "candidate portrait",
    ...
    "party congress",       # ← your addition
    "press conference",     # ← your addition
]
```

Re-run the classifier and compare confusion matrices before and after adding your categories.

**Step 2 — Write your own prompt template**

Find the `PROMPT_TEMPLATES` dict (line ~25). Add one new template:

```python
PROMPT_TEMPLATES = {
    "canonical": "a photo of a {}",
    ...
    "your_key": "a 2021 Russian election photograph of a {}",  # ← your addition
}
```

Run: `python clip_classifier.py --images data/images/ --template your_key`

Compare accuracy vs. `canonical`. Explain the difference in your report.

---

#### Task 2 · LLaVA visual Q&A — [`llava_vqa.py`](llava_vqa.py)

**Step 1 — Add new VQA questions**

Open [llava_vqa.py](llava_vqa.py) and find the `QUESTIONS` dict (line ~25). Add 2 new questions for Russian political image analysis:

```python
QUESTIONS = {
    ...
    "party_symbols": "What political party symbols or logos are visible? List each one.",  # ← your addition
    "crowd_size":    "How many people are visible? Choose: single person, small group (2–10), large crowd (10+).",  # ← your addition
}
```

Run on 5 images: `python llava_vqa.py --images data/images/ --question party_symbols`

Manually verify the answers. Where does LLaVA succeed and where does it fail?

---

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
