# INDI-PROP: Fine-Grained Narrative Classification
## Implementing the paper + novelty: Dynamic Few-Shot Retrieval

---

## 🏗️ Project Structure

```
indi_prop/
├── data/
│   └── sample_data.py       # Sample INDI-PROP articles + taxonomy definitions
├── models/
│   ├── fanta.py             # FANTA: Bias + Narrative Classification (5-hop)
│   └── tptc.py              # TPTC: Persuasive Technique Classification (2-stage)
├── utils/
│   ├── ollama_client.py     # Local LLM via Ollama (free, no API key!)
│   ├── retriever.py         # ✨ NOVELTY: TF-IDF Dynamic Few-Shot Retrieval
│   └── evaluator.py         # Micro/Macro/Weighted P/R/F1 + Jaccard
├── main.py                  # Full pipeline runner + ablation study
├── demo_app.py              # Streamlit demo UI for presentations
└── requirements.txt
```

---

## 🚀 Quick Setup

### Step 1: Install Ollama
```bash
# macOS/Linux:
curl -fsSL https://ollama.com/install.sh | sh

# Windows: download from https://ollama.com
```

### Step 2: Pull a Free Model
```bash
# Best quality (recommended):
ollama pull llama3.1:8b

# Alternatives (lighter/faster):
ollama pull mistral:7b       # Great alternative
ollama pull llama3.2:3b     # Fastest, less accurate
ollama pull phi3:mini        # Lightest (~2GB RAM)
ollama pull gemma2:9b        # Google's model
```

### Step 3: Start Ollama
```bash
ollama serve    # Usually auto-starts after installation
```

### Step 4: Install Python requirements
```bash
pip install streamlit --break-system-packages   # Only for demo UI
# Core pipeline has ZERO dependencies beyond Python stdlib!
```

---

## ▶️ Running the Pipeline

### Full evaluation (FANTA + TPTC):
```bash
cd indi_prop
python main.py --model llama3.1:8b --task all
```

### Only bias + narrative classification (FANTA):
```bash
python main.py --model llama3.1:8b --task fanta
```

### Only persuasive techniques (TPTC):
```bash
python main.py --model mistral:7b --task tptc
```

### Quick demo on one article:
```bash
python main.py --model llama3.1:8b --demo-only
```

### Ablation study (with vs without retrieval):
```bash
python main.py --model llama3.1:8b --task fanta --ablation
```

### Baseline (no retrieval — replicates paper's zero-shot):
```bash
python main.py --model llama3.1:8b --no-retrieval
```

### Interactive Streamlit demo (for presentations!):
```bash
streamlit run demo_app.py
```

---

## 🔬 Architecture Overview

### FANTA Pipeline (5 hops + our novelty Hop 0)

```
Test Article
    │
    ▼ [Hop 0] ✨ NOVELTY: Dynamic Few-Shot Retrieval
    │         TF-IDF similarity search over training corpus
    │         → Top-k similar labeled articles as context
    │
    ▼ [Hop 1] NER + Coreference Resolution
    │         → Persons, Organizations, Laws, Locations
    │
    ▼ [Hop 2] Entity-Relation Extraction
    │         → [Govt] → [defends] → [CAA]
    │
    ▼ [Hop 3] Context Framing
    │         → How each actor is positioned ideologically
    │
    ▼ [Hop 4] Bias Classification
    │         → Pro-Govt / Pro-Opp / Neutral
    │         (augmented with retrieved examples)
    │
    ▼ [Hop 5] Narrative Classification
              → Fine-grained taxonomy leaf node
              (restricted to bias-appropriate labels)
```

### TPTC Pipeline (2 stages)

```
Article
    │
    ▼ [Stage 1] Coarse Classification
    │           Map to 7 abstract categories (G1-G7)
    │           Extract relevant text spans
    │
    ▼ [Stage 2] Fine-Grained Classification
                Within each coarse category's technique subset
                → 20 specific persuasion techniques
```

---

## ✨ Our Novelty: Dynamic Few-Shot Retrieval

**Problem the paper identifies:** GPT-4o-mini zero-shot and static few-shot both
perform poorly on this domain-specific task.

**Our solution:** For each test article, retrieve the top-k most semantically
similar *labeled* training articles using TF-IDF cosine similarity. Inject these
as dynamic few-shot examples tailored to each test instance.

**Why it works:**
- Each article gets examples from the same ideological neighborhood
- TF-IDF naturally captures political keywords and entity mentions
- No training required — purely inference-time improvement
- Demonstrates RAG-style augmentation of multi-hop LLM reasoning

**Ablation command:**
```bash
python main.py --model llama3.1:8b --task fanta --ablation
```
Output compares Micro/Macro/Weighted F1 with vs without retrieval.

---

## 📊 Evaluation Metrics (matching paper)

| Metric | Description |
|--------|-------------|
| Micro F1 | Aggregate TP/FP/FN across all classes |
| Macro F1 | Unweighted mean across classes |
| Weighted F1 | Support-weighted mean across classes |
| Jaccard | Multi-label overlap (for narratives/techniques) |

---

## 📁 Using Real INDI-PROP Data

When you have the actual dataset (CSV/JSON), replace `get_train_data()` and
`get_test_data()` in `data/sample_data.py`:

```python
import pandas as pd

def get_train_data():
    df = pd.read_csv("data/indi_prop_train.csv")
    return df.to_dict("records")

def get_test_data():
    df = pd.read_csv("data/indi_prop_test.csv")
    return df.to_dict("records")
```

Each record needs: `id`, `text`, `event` (CAA/Farmers), `bias`, `narratives` (list), `techniques` (list).

---

## 🖥️ Hardware Requirements

| Model | RAM | VRAM | Speed |
|-------|-----|------|-------|
| phi3:mini | 4GB | 2GB | Very fast |
| llama3.2:3b | 6GB | 2GB | Fast |
| mistral:7b | 8GB | 4GB | Good |
| llama3.1:8b | 10GB | 5GB | Best quality |
| gemma2:9b | 12GB | 6GB | Good quality |

CPU-only works fine for demo (slower — ~30-60s per article).
