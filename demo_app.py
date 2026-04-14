"""
Streamlit Demo App for INDI-PROP Analysis
==========================================
A clean UI for demonstrating the pipeline at seminars/demos.

Run with:
    streamlit run demo_app.py

This is the most impactful way to demo the novelty:
- Shows retrieved similar articles visually
- Displays the multi-hop reasoning chain
- Lets you input any article and see live analysis
"""

import sys
import json

sys.path.insert(0, ".")

try:
    import streamlit as st
except ImportError:
    print("Install streamlit: pip install streamlit --break-system-packages")
    sys.exit(1)

from utils.ollama_client import OllamaClient
from utils.retriever import TFIDFRetriever
from models.fanta import FANTAPipeline
from models.tptc import TPTCPipeline
from data.sample_data import get_train_data, SAMPLE_ARTICLES

# ──────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="INDI-PROP Analyzer",
    page_icon="🗞️",
    layout="wide",
)

st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .stApp { background-color: #0f1117; }
    .hop-box {
        background: #1e2130;
        border-left: 4px solid #4a9eff;
        padding: 12px 16px;
        border-radius: 4px;
        margin: 8px 0;
        font-family: monospace;
        font-size: 0.85em;
    }
    .retrieved-card {
        background: #1a2744;
        border: 1px solid #2a4080;
        border-radius: 8px;
        padding: 12px;
        margin: 6px 0;
    }
    .label-pill-govt {
        background: #1a4a2a; color: #4af07a;
        padding: 3px 10px; border-radius: 12px;
        font-size: 0.8em; font-weight: bold;
    }
    .label-pill-opp {
        background: #4a1a1a; color: #f07a4a;
        padding: 3px 10px; border-radius: 12px;
        font-size: 0.8em; font-weight: bold;
    }
    .label-pill-neutral {
        background: #2a2a2a; color: #aaa;
        padding: 3px 10px; border-radius: 12px;
        font-size: 0.8em; font-weight: bold;
    }
    .technique-tag {
        display: inline-block;
        background: #2a1a4a; color: #b07af0;
        padding: 2px 8px; border-radius: 10px;
        font-size: 0.78em; margin: 2px;
    }
    .narrative-tag {
        display: inline-block;
        background: #1a3a4a; color: #4ad4f0;
        padding: 3px 10px; border-radius: 10px;
        font-size: 0.82em; margin: 3px 2px;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# Sidebar config
# ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Configuration")

    model_name = st.selectbox(
        "Ollama Model",
        ["llama3.1:8b", "mistral:7b", "llama3.2:3b", "phi3:mini", "gemma2:9b"],
        index=0,
    )
    ollama_url = st.text_input("Ollama URL", value="http://localhost:11434")
    use_retrieval = st.toggle("Enable Dynamic Retrieval (Novelty)", value=True)
    top_k = st.slider("Retrieved Examples (k)", 1, 4, 2)
    event = st.selectbox("Event Context", ["CAA", "Farmers"])
    run_tptc = st.toggle("Also classify Persuasive Techniques", value=True)

    st.divider()
    st.caption("**Recommended free models:**")
    st.caption("• `llama3.1:8b` — best quality")
    st.caption("• `mistral:7b` — fast & good")
    st.caption("• `llama3.2:3b` — lightest")
    st.caption("")
    st.caption("`ollama pull llama3.1:8b`")
    st.caption("`ollama serve`")


# ──────────────────────────────────────────────────────────────
# Cached setup
# ──────────────────────────────────────────────────────────────
@st.cache_resource
def setup_pipeline(model_name, ollama_url):
    llm = OllamaClient(model=model_name, base_url=ollama_url, temperature=0.05)
    train_data = get_train_data()
    retriever = TFIDFRetriever()
    retriever.fit(train_data)
    return llm, retriever


# ──────────────────────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────────────────────
st.title("🗞️ INDI-PROP Propaganda Analyzer")
st.caption(
    "Fine-grained Narrative Classification in Biased Indian News Articles | "
    "FANTA + TPTC with Dynamic Few-Shot Retrieval"
)
st.divider()

# ──────────────────────────────────────────────────────────────
# Article input
# ──────────────────────────────────────────────────────────────
col1, col2 = st.columns([3, 1])
with col1:
    article_text = st.text_area(
        "📰 Enter a news article (English, Indian political context)",
        height=160,
        placeholder=(
            "Paste any news article about CAA/NRC or Farmers' Protest here...\n\n"
            "Example: The government's Citizenship Amendment Act is a historic step "
            "towards protecting persecuted minorities..."
        ),
    )

with col2:
    st.caption("📋 Quick test articles")
    for sample in SAMPLE_ARTICLES[:4]:
        if st.button(
            f"#{sample['id']}: {sample['bias']} ({sample['event']})",
            key=f"sample_{sample['id']}",
        ):
            article_text = sample["text"]
            st.rerun()

# ──────────────────────────────────────────────────────────────
# Analyze button
# ──────────────────────────────────────────────────────────────
if st.button("🔍 Analyze Article", type="primary", disabled=not article_text):
    try:
        llm, retriever = setup_pipeline(model_name, ollama_url)
    except Exception as e:
        st.error(f"Failed to initialize: {e}")
        st.stop()

    fanta = FANTAPipeline(
        llm, retriever,
        use_retrieval=use_retrieval,
        top_k=top_k,
        verbose=False,
    )
    tptc_model = TPTCPipeline(
        llm, retriever,
        use_retrieval=use_retrieval,
        top_k=top_k,
        verbose=False,
    )

    # ── Run FANTA ─────────────────────────────────────────────
    with st.spinner(f"Running FANTA pipeline on {model_name}..."):
        fanta_result = fanta.classify(article_text, event)

    # ── Run TPTC ──────────────────────────────────────────────
    tptc_result = None
    if run_tptc:
        with st.spinner("Running TPTC: Persuasive Technique Classification..."):
            tptc_result = tptc_model.classify(article_text)

    # ──────────────────────────────────────────────────────────
    # Results Display
    # ──────────────────────────────────────────────────────────
    st.divider()
    st.subheader("📊 Analysis Results")

    # Top-level results
    bias = fanta_result["predicted_bias"]
    narratives = fanta_result["predicted_narratives"]
    techniques = tptc_result["predicted_techniques"] if tptc_result else []

    res_col1, res_col2, res_col3 = st.columns(3)

    with res_col1:
        st.metric("Ideological Bias", bias)
        color = "🟢" if bias == "Pro-Govt" else "🔴" if bias == "Pro-Opp" else "⚪"
        st.write(f"{color} {bias}")

    with res_col2:
        st.metric("Narrative Frames", len(narratives))
        for n in narratives:
            st.markdown(
                f'<span class="narrative-tag">{n}</span>',
                unsafe_allow_html=True
            )

    with res_col3:
        if tptc_result:
            st.metric("Persuasive Techniques", len(techniques))
            for t in techniques:
                st.markdown(
                    f'<span class="technique-tag">{t}</span>',
                    unsafe_allow_html=True
                )

    st.divider()

    # ── Novelty: Retrieved Examples ────────────────────────────
    retrieved = fanta_result.get("hops", {}).get("retrieval", {}).get("retrieved_examples", [])
    if use_retrieval and retrieved:
        with st.expander("✨ Novelty: Dynamic Few-Shot Retrieved Examples", expanded=True):
            st.caption(
                "These are the most semantically similar training articles retrieved "
                "to guide the LLM's classification — unlike static few-shot prompting."
            )
            for i, ex in enumerate(retrieved, 1):
                bias_color = (
                    "label-pill-govt" if ex["bias"] == "Pro-Govt"
                    else "label-pill-opp" if ex["bias"] == "Pro-Opp"
                    else "label-pill-neutral"
                )
                st.markdown(f"""
<div class="retrieved-card">
<b>Retrieved #{i}</b> &nbsp;
<span class="{bias_color}">{ex['bias']}</span>
&nbsp; Similarity: <b>{ex['similarity']}</b>
<br><br>
<i>{ex['text']}...</i>
<br><br>
Narratives: {', '.join(ex.get('narratives', [])) or 'N/A'}
</div>
""", unsafe_allow_html=True)

    # ── FANTA Reasoning Chain ──────────────────────────────────
    with st.expander("🔗 FANTA Multi-Hop Reasoning Chain"):
        hops = fanta_result.get("hops", {})
        for hop_name, label in [
            ("ner_coref", "Hop 1: NER + Coreference Resolution"),
            ("entity_relations", "Hop 2: Entity-Relation Extraction"),
            ("context_framing", "Hop 3: Context Framing"),
            ("bias_raw", "Hop 4: Bias Classification"),
            ("narrative_raw", "Hop 5: Narrative Classification"),
        ]:
            content = hops.get(hop_name, "")
            if content:
                st.markdown(f"**{label}**")
                st.markdown(
                    f'<div class="hop-box">{content}</div>',
                    unsafe_allow_html=True
                )

    # ── TPTC Reasoning Chain ───────────────────────────────────
    if tptc_result:
        with st.expander("🔍 TPTC Two-Stage Reasoning Chain"):
            stages = tptc_result.get("stages", {})
            coarse = stages.get("coarse", {})
            fine = stages.get("fine", {})

            if coarse:
                st.markdown("**Stage 1: Coarse Persuasion Categories**")
                cats = coarse.get("detected_categories", [])
                st.write(f"Detected: {cats}")
                st.markdown(
                    f'<div class="hop-box">{coarse.get("raw_output", "")}</div>',
                    unsafe_allow_html=True
                )
            if fine:
                st.markdown("**Stage 2: Fine-Grained Techniques**")
                st.markdown(
                    f'<div class="hop-box">{fine.get("raw_output", "")}</div>',
                    unsafe_allow_html=True
                )

    # ── Raw JSON ───────────────────────────────────────────────
    with st.expander("📄 Raw JSON Output"):
        def clean_for_json(obj):
            if isinstance(obj, dict):
                return {k: clean_for_json(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [clean_for_json(i) for i in obj]
            return obj
        st.json(clean_for_json(fanta_result))
