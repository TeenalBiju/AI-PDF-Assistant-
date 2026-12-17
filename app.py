import hashlib
import html
import io
import os
import re
from pathlib import Path

import faiss
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

APP_NAME = "AI PDF Assistant"
APP_TAGLINE = "Summarize, search and question any PDF with answers grounded in your document."
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
MAX_SUMMARY_CHARS = 60000
HISTORY_TURNS = 6
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"

SUMMARY_STYLES = {
    "Brief overview": (
        "Write a brief overview in one short paragraph followed by 3 to 5 bullet points "
        "covering the most important ideas."
    ),
    "Structured summary": (
        "Write a structured summary with these sections: Main Topic, Important Points, "
        "Key Information, Conclusion."
    ),
    "Study notes": (
        "Write clear study notes with headings, concise bullet points, definitions of key terms, "
        "and a short list of likely exam or review questions at the end."
    ),
}

GENERIC_QUESTIONS = [
    "What is this document about?",
    "List the key takeaways.",
    "What conclusions does it reach?",
]

SAMPLES = [
    {
        "file": "intro_to_machine_learning.pdf",
        "title": "Introduction to Machine Learning",
        "icon": "🤖",
        "level": "Beginner",
        "gradient": "linear-gradient(135deg, #0F766E 0%, #14B8A6 100%)",
        "accent": "#0F9488",
        "description": "Supervised, unsupervised and reinforcement learning, common algorithms, evaluation metrics and overfitting.",
        "questions": [
            "What is the difference between supervised and unsupervised learning?",
            "How do precision and recall differ?",
            "How can overfitting be reduced?",
        ],
    },
    {
        "file": "deep_learning_and_neural_networks.pdf",
        "title": "Deep Learning and Neural Networks",
        "icon": "🧠",
        "level": "Intermediate",
        "gradient": "linear-gradient(135deg, #4338CA 0%, #818CF8 100%)",
        "accent": "#6366F1",
        "description": "Activation functions, backpropagation, CNNs such as ResNet, and recurrent models including LSTM and GRU.",
        "questions": [
            "How does backpropagation train a network?",
            "Why do LSTMs handle long sequences better than plain RNNs?",
            "What do residual connections do in ResNet?",
        ],
    },
    {
        "file": "transformers_and_llms.pdf",
        "title": "Transformers and Large Language Models",
        "icon": "⚡",
        "level": "Advanced",
        "gradient": "linear-gradient(135deg, #7E22CE 0%, #EC4899 100%)",
        "accent": "#C026D3",
        "description": "Self-attention, Transformer architecture, pretraining, RLHF and retrieval-augmented generation.",
        "questions": [
            "How does self-attention work?",
            "What is Retrieval-Augmented Generation?",
            "What are the limitations of large language models?",
        ],
    },
]

SAMPLE_LOOKUP = {sample["file"]: sample for sample in SAMPLES}

PALETTES = {
    "light": {
        "bg": "#F3F6FB",
        "surface": "#FFFFFF",
        "surface2": "#F6F8FC",
        "border": "#DCE3EE",
        "border_strong": "#B7C3D6",
        "text": "#0F1B33",
        "muted": "#5A6780",
        "primary": "#0F766E",
        "primary_soft": "#DDF3EF",
        "primary_text": "#0B5E57",
        "btn_grad": "linear-gradient(135deg, #0F766E 0%, #0E7490 55%, #2563EB 100%)",
        "btn_text": "#FFFFFF",
        "btn_glow": "0 8px 20px rgba(14, 116, 144, 0.35)",
        "hero_grad": "linear-gradient(125deg, #0F766E 0%, #0E7490 40%, #2563EB 75%, #7C3AED 100%)",
        "shadow": "0 1px 2px rgba(15, 27, 51, 0.05), 0 10px 28px rgba(15, 27, 51, 0.07)",
        "shadow_lg": "0 2px 4px rgba(15, 27, 51, 0.06), 0 18px 40px rgba(15, 27, 51, 0.14)",
        "glow1": "rgba(14, 165, 233, 0.16)",
        "glow2": "rgba(124, 58, 237, 0.12)",
        "src_bg": "#FFFBE6",
        "src_border": "#F0E19A",
        "src_text": "#3A3A2A",
        "src_head": "#7A6A10",
        "idle_bg": "#EAEFF6",
        "idle_text": "#5A6780",
        "tint_teal": "rgba(20, 184, 166, 0.16)",
        "tint_indigo": "rgba(99, 102, 241, 0.16)",
        "tint_amber": "rgba(245, 158, 11, 0.18)",
        "tint_pink": "rgba(236, 72, 153, 0.15)",
    },
    "dark": {
        "bg": "#0A101D",
        "surface": "#111A2E",
        "surface2": "#16213A",
        "border": "#243252",
        "border_strong": "#3A4B70",
        "text": "#E7EDF9",
        "muted": "#98A6C2",
        "primary": "#2DD4BF",
        "primary_soft": "#0F3438",
        "primary_text": "#7FE9DA",
        "btn_grad": "linear-gradient(135deg, #2DD4BF 0%, #22D3EE 55%, #60A5FA 100%)",
        "btn_text": "#06231F",
        "btn_glow": "0 8px 22px rgba(45, 212, 191, 0.28)",
        "hero_grad": "linear-gradient(125deg, #0B3B3A 0%, #0C4A5E 40%, #1E3A8A 75%, #4C1D95 100%)",
        "shadow": "0 1px 2px rgba(0, 0, 0, 0.4), 0 10px 28px rgba(0, 0, 0, 0.35)",
        "shadow_lg": "0 2px 4px rgba(0, 0, 0, 0.5), 0 18px 40px rgba(0, 0, 0, 0.5)",
        "glow1": "rgba(34, 211, 238, 0.10)",
        "glow2": "rgba(124, 58, 237, 0.16)",
        "src_bg": "#22200F",
        "src_border": "#4F4714",
        "src_text": "#EFE8BF",
        "src_head": "#E6CF55",
        "idle_bg": "#1B2742",
        "idle_text": "#98A6C2",
        "tint_teal": "rgba(45, 212, 191, 0.16)",
        "tint_indigo": "rgba(129, 140, 248, 0.18)",
        "tint_amber": "rgba(251, 191, 36, 0.16)",
        "tint_pink": "rgba(244, 114, 182, 0.16)",
    },
}

STATIC_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, .stApp, .stMarkdown, p, label, button, input, textarea, select {
    font-family: 'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
}

[data-testid="stIconMaterial"], .material-icons, .material-symbols-rounded {
    font-family: 'Material Symbols Rounded' !important;
}

#MainMenu, footer { visibility: hidden; }

.stApp {
    background:
        radial-gradient(900px 420px at 88% -6%, var(--glow1), transparent 62%),
        radial-gradient(760px 460px at -6% 18%, var(--glow2), transparent 62%),
        var(--bg);
    background-attachment: fixed;
    color: var(--text);
    color-scheme: var(--scheme);
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stHeader"] button,
[data-testid="stToolbar"] *,
[data-testid="stSidebarCollapseButton"] *,
[data-testid="stExpandSidebarButton"] * {
    color: var(--text) !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1180px;
}

h1, h2, h3, h4, h5, h6,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4 {
    color: var(--text);
    letter-spacing: -0.01em;
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
label {
    color: var(--text);
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p,
small {
    color: var(--muted) !important;
}

hr {
    border-color: var(--border) !important;
}

section[data-testid="stSidebar"] {
    background: var(--surface);
    border-right: 1px solid var(--border);
}

section[data-testid="stSidebar"] > div:first-child {
    border-top: 4px solid transparent;
    border-image: var(--hero-grad) 1;
}

section[data-testid="stSidebar"] .block-container,
section[data-testid="stSidebar"] > div {
    color: var(--text);
}

.brand {
    display: flex;
    align-items: center;
    gap: 0.8rem;
    margin-bottom: 1.1rem;
}

.brand-mark {
    width: 46px;
    height: 46px;
    border-radius: 14px;
    background: var(--hero-grad);
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.4rem;
    box-shadow: var(--btn-glow);
}

.brand-name {
    font-weight: 800;
    font-size: 1.12rem;
    color: var(--text);
    line-height: 1.15;
}

.brand-sub {
    color: var(--muted);
    font-size: 0.78rem;
    line-height: 1.3;
}

.side-title {
    font-weight: 700;
    font-size: 0.9rem;
    color: var(--text);
    margin: 0.2rem 0 0.35rem 0;
}

.side-hint {
    color: var(--muted);
    font-size: 0.78rem;
    margin: 0 0 0.5rem 0;
    line-height: 1.4;
}

.hero {
    position: relative;
    overflow: hidden;
    background: var(--hero-grad);
    border-radius: 24px;
    padding: 2.1rem 2.3rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 2rem;
    box-shadow: var(--shadow-lg);
    border: 1px solid rgba(255, 255, 255, 0.14);
    margin-bottom: 1.6rem;
}

.hero::before {
    content: "";
    position: absolute;
    width: 420px;
    height: 420px;
    right: -120px;
    top: -190px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(255, 255, 255, 0.22), rgba(255, 255, 255, 0) 68%);
}

.hero::after {
    content: "";
    position: absolute;
    width: 320px;
    height: 320px;
    left: 28%;
    bottom: -210px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(255, 255, 255, 0.14), rgba(255, 255, 255, 0) 70%);
}

.hero-text {
    position: relative;
    z-index: 1;
    flex: 1 1 auto;
    min-width: 0;
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.28);
    color: #FFFFFF;
    border-radius: 999px;
    padding: 0.28rem 0.85rem;
    font-size: 0.8rem;
    font-weight: 600;
    margin-bottom: 0.9rem;
}

.hero h1 {
    color: #FFFFFF !important;
    font-weight: 800;
    font-size: 2.7rem;
    line-height: 1.08;
    letter-spacing: -0.02em;
    margin: 0;
    padding: 0;
}

.hero p {
    color: rgba(255, 255, 255, 0.9) !important;
    margin: 0.7rem 0 0 0;
    font-size: 1.04rem;
    line-height: 1.55;
    max-width: 560px;
}

.chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 1.1rem;
}

.chip {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.26);
    color: #FFFFFF;
    border-radius: 999px;
    padding: 0.24rem 0.85rem;
    font-size: 0.8rem;
    font-weight: 600;
}

.hero-visual {
    position: relative;
    z-index: 1;
    flex: 0 0 auto;
    width: 320px;
    height: 220px;
}

.mock-doc {
    position: absolute;
    left: 0;
    top: 6px;
    width: 196px;
    height: 196px;
    background: #FFFFFF;
    border-radius: 16px;
    padding: 18px 16px;
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.28);
    transform: rotate(-4deg);
}

.mock-title {
    width: 62%;
    height: 11px;
    border-radius: 6px;
    background: #14213D;
    margin-bottom: 14px;
}

.mock-line {
    height: 7px;
    border-radius: 4px;
    background: #DCE3EE;
    margin-bottom: 10px;
}

.mock-hl {
    background: #FFD60A;
}

.w95 { width: 95%; }
.w85 { width: 85%; }
.w75 { width: 75%; }
.w60 { width: 60%; }

.mock-chat {
    position: absolute;
    right: 0;
    bottom: 0;
    width: 226px;
    display: flex;
    flex-direction: column;
    gap: 8px;
}

.bubble {
    border-radius: 14px;
    padding: 9px 12px;
    font-size: 0.78rem;
    line-height: 1.4;
    font-weight: 600;
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.22);
}

.bubble.q {
    align-self: flex-end;
    background: #FFFFFF;
    color: #14213D;
    border-bottom-right-radius: 4px;
}

.bubble.a {
    background: rgba(15, 27, 51, 0.82);
    color: #FFFFFF;
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-bottom-left-radius: 4px;
}

.bubble .src {
    display: inline-block;
    margin-top: 6px;
    background: #FFD60A;
    color: #14213D;
    border-radius: 999px;
    padding: 1px 8px;
    font-size: 0.68rem;
    font-weight: 700;
}

@media (prefers-reduced-motion: no-preference) {
    .mock-chat {
        animation: float 5s ease-in-out infinite;
    }
    @keyframes float {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-6px); }
    }
}

.docbar {
    display: flex;
    align-items: center;
    gap: 0.95rem;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 0.95rem 1.2rem;
    box-shadow: var(--shadow);
    margin-bottom: 1rem;
}

.docbar-icon {
    width: 48px;
    height: 48px;
    border-radius: 14px;
    background: var(--primary-soft);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.5rem;
}

.doc-title {
    font-weight: 800;
    font-size: 1.15rem;
    color: var(--text);
    word-break: break-word;
    line-height: 1.25;
}

.doc-meta {
    color: var(--muted);
    font-size: 0.85rem;
}

.title-row {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    flex-wrap: wrap;
}

.stats {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.9rem;
    margin-bottom: 1.5rem;
}

.stat {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 1rem 1.1rem;
    display: flex;
    align-items: center;
    gap: 0.9rem;
    box-shadow: var(--shadow);
}

.stat-icon {
    width: 46px;
    height: 46px;
    border-radius: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.25rem;
}

.tint-teal { background: var(--tint-teal); }
.tint-indigo { background: var(--tint-indigo); }
.tint-amber { background: var(--tint-amber); }
.tint-pink { background: var(--tint-pink); }

.stat-value {
    font-weight: 800;
    font-size: 1.5rem;
    color: var(--text);
    line-height: 1.1;
}

.stat-label {
    color: var(--muted);
    font-size: 0.8rem;
    margin-top: 0.1rem;
}

.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 1.3rem 1.4rem;
    box-shadow: var(--shadow);
    margin-bottom: 1rem;
}

.sample-card {
    min-height: 228px;
    margin-bottom: 0.7rem;
    transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
}

.sample-card:hover {
    transform: translateY(-4px);
    box-shadow: var(--shadow-lg);
    border-color: var(--primary);
}

.card-icon {
    width: 50px;
    height: 50px;
    border-radius: 15px;
    background: var(--primary-soft);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.5rem;
    margin-bottom: 0.9rem;
    box-shadow: 0 8px 18px rgba(15, 27, 51, 0.16);
}

.card h3 {
    font-size: 1.08rem;
    font-weight: 800;
    margin: 0 0 0.4rem 0;
    padding: 0;
    color: var(--text);
}

.card p {
    color: var(--muted);
    font-size: 0.92rem;
    line-height: 1.6;
    margin: 0;
}

.tag-row {
    display: flex;
    gap: 0.4rem;
    flex-wrap: wrap;
    margin-top: 0.9rem;
}

.tag {
    display: inline-block;
    background: var(--primary-soft);
    color: var(--primary-text);
    border-radius: 999px;
    padding: 0.17rem 0.7rem;
    font-size: 0.74rem;
    font-weight: 700;
}

.tag-outline {
    background: transparent;
    border: 1px solid var(--border-strong);
    color: var(--muted);
}

.flow {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1rem;
    margin-top: 1rem;
}

.flow-step {
    display: flex;
    gap: 0.85rem;
    align-items: flex-start;
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1rem 1.05rem;
}

.flow-index {
    flex: 0 0 auto;
    width: 34px;
    height: 34px;
    border-radius: 11px;
    background: var(--btn-grad);
    color: var(--btn-text);
    font-weight: 800;
    font-size: 0.95rem;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: var(--btn-glow);
}

.flow-step strong {
    color: var(--text);
    font-size: 0.97rem;
}

.flow-step span {
    display: block;
    color: var(--muted);
    font-size: 0.86rem;
    line-height: 1.5;
    margin-top: 0.15rem;
}

.section-head {
    font-weight: 800;
    font-size: 1.4rem;
    color: var(--text);
    margin: 0.4rem 0 0.15rem 0;
    letter-spacing: -0.01em;
}

.section-head::after {
    content: "";
    display: block;
    width: 44px;
    height: 4px;
    border-radius: 4px;
    background: var(--btn-grad);
    margin-top: 0.4rem;
}

.section-sub {
    color: var(--muted);
    font-size: 0.93rem;
    margin: 0.5rem 0 1rem 0;
}

.section-title {
    font-weight: 800;
    font-size: 1.3rem;
    color: var(--text);
    margin: 0.2rem 0 0.1rem 0;
    letter-spacing: -0.01em;
}

.empty-note {
    background: var(--surface);
    border: 1px dashed var(--border-strong);
    border-radius: 16px;
    padding: 1.2rem 1.4rem;
    color: var(--muted);
    font-size: 0.95rem;
}

.source-card {
    background: var(--src-bg);
    border: 1px solid var(--src-border);
    border-left: 5px solid #FFD60A;
    border-radius: 12px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.65rem;
    font-size: 0.9rem;
    color: var(--src-text);
    line-height: 1.6;
}

.source-card mark {
    background: #FFD60A;
    color: #0F1B33;
    padding: 0.05rem 0.2rem;
    border-radius: 3px;
}

.source-head {
    display: flex;
    justify-content: space-between;
    font-size: 0.78rem;
    color: var(--src-head);
    margin-bottom: 0.4rem;
    font-weight: 700;
}

.status-pill {
    display: inline-block;
    padding: 0.24rem 0.8rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
}

.status-ready {
    background: var(--primary-soft);
    color: var(--primary-text);
}

.status-idle {
    background: var(--idle-bg);
    color: var(--idle-text);
}

.footer {
    text-align: center;
    color: var(--muted);
    font-size: 0.82rem;
    margin-top: 2.8rem;
    padding-top: 1.1rem;
    position: relative;
}

.footer::before {
    content: "";
    position: absolute;
    top: 0;
    left: 20%;
    right: 20%;
    height: 2px;
    border-radius: 2px;
    background: var(--hero-grad);
    opacity: 0.55;
}

div[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 0.35rem;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 0.35rem;
    width: fit-content;
    box-shadow: var(--shadow);
}

div[data-testid="stTabs"] button[role="tab"] {
    color: var(--muted);
    font-weight: 700;
    font-size: 0.95rem;
    padding: 0.5rem 1.25rem;
    border-radius: 12px;
    height: auto;
    transition: background 0.15s ease, color 0.15s ease;
}

div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    background: var(--btn-grad);
    color: var(--btn-text);
    box-shadow: var(--btn-glow);
}

div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] p {
    color: var(--btn-text) !important;
}

div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
div[data-testid="stTabs"] [data-baseweb="tab-border"] {
    display: none;
}

div[data-testid="stTabs"] [data-baseweb="tab-panel"] {
    padding-top: 1.3rem;
}

div.stButton > button,
div.stDownloadButton > button {
    background: var(--surface);
    color: var(--text);
    border: 1px solid var(--border-strong);
    border-radius: 14px;
    font-weight: 700;
    padding: 0.55rem 1.1rem;
    transition: border-color 0.15s ease, color 0.15s ease, transform 0.15s ease, box-shadow 0.15s ease;
}

div.stButton > button:hover,
div.stDownloadButton > button:hover {
    border-color: var(--primary);
    color: var(--primary);
    transform: translateY(-1px);
}

div.stButton > button:disabled {
    opacity: 0.5;
}

button[kind="primary"],
button[data-testid="stBaseButton-primary"] {
    background: var(--btn-grad) !important;
    color: var(--btn-text) !important;
    border: none !important;
    box-shadow: var(--btn-glow);
}

button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover {
    filter: brightness(1.06);
    color: var(--btn-text) !important;
    transform: translateY(-1px);
}

button[kind="primary"] p,
button[data-testid="stBaseButton-primary"] p {
    color: var(--btn-text) !important;
}

div.stButton > button p,
div.stDownloadButton > button p {
    color: inherit;
}

[class*="st-key-suggest_"] button {
    background: var(--primary-soft);
    color: var(--primary-text);
    border: 1px solid transparent;
    border-radius: 999px;
    font-size: 0.88rem;
}

[class*="st-key-suggest_"] button:hover {
    border-color: var(--primary);
    color: var(--primary-text);
}

[data-testid="stRadio"] [role="radiogroup"] {
    gap: 0.5rem;
}

[data-testid="stRadio"] label[data-baseweb="radio"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 0.4rem 1rem 0.4rem 0.8rem;
    margin-right: 0;
    transition: border-color 0.15s ease, background 0.15s ease;
}

[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
    border-color: var(--primary);
    background: var(--primary-soft);
}

[data-testid="stRadio"] label[data-baseweb="radio"]:hover {
    border-color: var(--primary);
}

[data-testid="stFileUploaderDropzone"] {
    background: var(--surface2);
    border: 1.5px dashed var(--border-strong);
    border-radius: 16px;
}

[data-testid="stFileUploaderDropzone"] *,
[data-testid="stFileUploaderDropzoneInstructions"] * {
    color: var(--muted);
}

[data-testid="stFileUploaderDropzone"] button {
    color: var(--text);
}

[data-testid="stFileUploaderFile"] * {
    color: var(--text);
}

[data-baseweb="textarea"],
[data-baseweb="input"],
[data-baseweb="select"] > div,
[data-testid="stNumberInput"] > div > div {
    background: var(--surface2) !important;
    border-color: var(--border) !important;
    border-radius: 14px !important;
}

textarea,
input {
    background: var(--surface2) !important;
    color: var(--text) !important;
    -webkit-text-fill-color: var(--text) !important;
}

[data-testid="stNumberInput"] button {
    background: var(--surface2);
    color: var(--text);
    border-color: var(--border);
}

[data-testid="stExpander"] {
    background: var(--surface);
    border: 1px solid var(--border) !important;
    border-radius: 16px;
    overflow: hidden;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary * {
    color: var(--text);
    font-weight: 600;
}

[data-testid="stSlider"] [role="slider"] {
    background-color: var(--primary) !important;
}

[data-testid="stSlider"] [data-testid="stThumbValue"],
[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"] {
    color: var(--muted);
}

[data-testid="stSlider"] [data-testid="stThumbValue"] {
    color: var(--primary);
    font-weight: 700;
}

[data-testid="stChatMessage"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 1.05rem 1.2rem;
    box-shadow: var(--shadow);
    margin-bottom: 0.6rem;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: var(--primary-soft);
    border-color: transparent;
}

[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {
    background: transparent;
}

[data-testid="stChatInput"] {
    background: var(--surface);
    border: 1px solid var(--border-strong);
    border-radius: 18px;
    box-shadow: var(--shadow-lg);
}

[data-testid="stChatInput"] textarea,
[data-testid="stChatInput"] [data-baseweb="textarea"] {
    background: transparent !important;
    color: var(--text) !important;
}

[data-testid="stChatInput"] button {
    background: var(--btn-grad);
    color: var(--btn-text);
    border-radius: 12px;
}

[data-testid="stAlert"] {
    border-radius: 16px;
}

[data-testid="stAlert"] * {
    color: var(--text);
}

[data-testid="stSpinner"] * {
    color: var(--muted);
}

[data-testid="stStatus"],
[data-testid="stStatusWidget"] {
    border-radius: 16px;
}

.st-key-summary_box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 6px solid var(--primary);
    border-radius: 18px;
    padding: 1.4rem 1.6rem;
    box-shadow: var(--shadow);
}

@media (max-width: 900px) {
    .stats { grid-template-columns: repeat(2, 1fr); }
    .flow { grid-template-columns: 1fr; }
    .sample-card { min-height: 0; }
    .hero { flex-direction: column; align-items: flex-start; padding: 1.5rem; }
    .hero h1 { font-size: 2rem; }
    .hero-visual { display: none; }
}
"""

st.set_page_config(
    page_title=APP_NAME,
    page_icon="📑",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()


def markup(content):
    flattened = re.sub(r"\s*\n\s*", " ", content.strip())
    st.markdown(flattened, unsafe_allow_html=True)


def safe(text):
    return html.escape(text).replace("$", "&#36;")


def inject_styles():
    scheme = "dark" if st.session_state["dark_mode"] else "light"
    palette = PALETTES[scheme]
    variables = ":root {" + "".join(
        f"--{key.replace('_', '-')}: {value};" for key, value in palette.items()
    ) + f"--scheme: {scheme};" + "}"
    st.markdown(f"<style>{variables}{STATIC_CSS}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)


@st.cache_resource(show_spinner=False)
def get_client(api_key):
    return genai.Client(api_key=api_key)


@st.cache_data(show_spinner=False)
def read_sample(file_name):
    path = SAMPLES_DIR / file_name
    if not path.exists():
        return None
    return path.read_bytes()


@st.cache_data(show_spinner=False)
def sample_page_count(file_name):
    data = read_sample(file_name)
    if data is None:
        return 0
    return len(PdfReader(io.BytesIO(data)).pages)


def available_samples():
    return [sample for sample in SAMPLES if (SAMPLES_DIR / sample["file"]).exists()]


def init_state():
    defaults = {
        "doc": None,
        "chat_history": [],
        "summaries": {},
        "pending_question": None,
        "sample_choice": None,
        "uploader_key": 0,
        "dark_mode": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_session():
    uploader_key = st.session_state.get("uploader_key", 0) + 1
    for key in ["doc", "chat_history", "summaries", "pending_question", "sample_choice"]:
        st.session_state.pop(key, None)
    init_state()
    st.session_state["uploader_key"] = uploader_key


def choose_sample(file_name):
    st.session_state["sample_choice"] = file_name
    st.session_state["uploader_key"] += 1


def split_text(text, chunk_size, overlap):
    overlap = min(overlap, chunk_size - 1)
    step = max(chunk_size - overlap, 1)
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start:start + chunk_size]
        if chunk.strip():
            chunks.append(chunk.strip())
        start += step
    return chunks


def extract_pdf(data):
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            raise ValueError("This PDF is password protected. Remove the password and upload it again.")
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return pages


def build_index(chunks):
    model = load_embedding_model()
    embeddings = model.encode(chunks, show_progress_bar=False)
    embeddings = np.array(embeddings).astype("float32")
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return embeddings, index


def resolve_source(uploaded_file):
    if uploaded_file is not None:
        st.session_state["sample_choice"] = None
        return uploaded_file.name, uploaded_file.getvalue(), None
    choice = st.session_state.get("sample_choice")
    sample = SAMPLE_LOOKUP.get(choice) if choice else None
    if sample:
        data = read_sample(sample["file"])
        if data:
            return sample["file"], data, sample
        st.session_state["sample_choice"] = None
    return None


def process_document(name, data, chunk_size, overlap):
    file_hash = hashlib.md5(data).hexdigest()
    signature = f"{file_hash}-{chunk_size}-{overlap}"

    current = st.session_state.get("doc")
    if current and current["signature"] == signature:
        return current

    with st.status("Preparing your document", expanded=True) as status:
        st.write("Reading pages")
        pages = extract_pdf(data)
        text = "\n".join(page for page in pages if page.strip())
        if not text.strip():
            status.update(label="No readable text found", state="error")
            raise ValueError("No readable text found in this PDF. Upload a text-based PDF instead of a scanned image.")

        st.write("Splitting text into searchable passages")
        chunks = split_text(text, chunk_size, overlap)
        if not chunks:
            status.update(label="Could not split the document", state="error")
            raise ValueError("No text chunks could be created from this PDF.")

        st.write("Building the semantic search index")
        embeddings, index = build_index(chunks)
        status.update(label="Document ready", state="complete", expanded=False)
    st.toast(f"{name} is ready. Ask your first question.", icon="✅")

    words = len(text.split())
    doc = {
        "signature": signature,
        "file_hash": file_hash,
        "name": name,
        "size_kb": len(data) / 1024,
        "pages": len(pages),
        "text": text,
        "words": words,
        "chunks": chunks,
        "embeddings": embeddings,
        "index": index,
        "reading_minutes": max(1, round(words / 200)),
    }

    if not current or current["file_hash"] != file_hash:
        st.session_state["chat_history"] = []
        st.session_state["summaries"] = {}

    st.session_state["doc"] = doc
    return doc


def generate(client, prompt):
    response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    return (response.text or "").strip()


def stream_generate(client, prompt):
    for chunk in client.models.generate_content_stream(model=MODEL_NAME, contents=prompt):
        if chunk.text:
            yield chunk.text


def build_summary_prompt(text, style):
    instruction = SUMMARY_STYLES[style]
    return (
        "Summarize the following PDF document.\n\n"
        f"{instruction}\n\n"
        "Use simple and clear language. Avoid unnecessary repetition. "
        "Only use information present in the document.\n\n"
        f"PDF Content:\n{text[:MAX_SUMMARY_CHARS]}"
    )


def retrieve(doc, question, top_k):
    model = load_embedding_model()
    query = np.array(model.encode([question], show_progress_bar=False)).astype("float32")
    faiss.normalize_L2(query)
    count = min(top_k, len(doc["chunks"]))
    scores, indices = doc["index"].search(query, count)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            results.append(
                {
                    "text": doc["chunks"][idx],
                    "score": float(max(score, 0.0)),
                    "position": int(idx) + 1,
                }
            )
    return results


def build_answer_prompt(question, sources, history):
    context = "\n\n".join(source["text"] for source in sources)
    recent = history[-HISTORY_TURNS:]
    conversation = "\n".join(
        f"{'User' if item['role'] == 'user' else 'Assistant'}: {item['content']}" for item in recent
    )
    return (
        "You are a precise PDF question-answering assistant.\n"
        "Answer the user's question using only the information in the PDF context.\n"
        "If the answer is not available in the context, say that it was not found in the uploaded PDF.\n"
        "Use the earlier conversation only to understand follow-up questions.\n"
        "Keep the answer clear and well organised.\n\n"
        f"Earlier conversation:\n{conversation or 'None'}\n\n"
        f"PDF Context:\n{context}\n\n"
        f"User Question:\n{question}\n\n"
        "Answer:"
    )


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources used ({len(sources)})"):
        for source in sources:
            relevance = int(round(source["score"] * 100))
            markup(
                f"""
                <div class="source-card">
                    <div class="source-head">
                        <span>Passage {source['position']}</span>
                        <span>Relevance {relevance}%</span>
                    </div>
                    <mark>{safe(source['text'])}</mark>
                </div>
                """
            )


def render_sidebar():
    with st.sidebar:
        markup(
            f"""
            <div class="brand">
                <div class="brand-mark">📑</div>
                <div>
                    <div class="brand-name">{APP_NAME}</div>
                    <div class="brand-sub">Summaries and Q&amp;A for your documents</div>
                </div>
            </div>
            """
        )

        st.toggle("Dark mode", key="dark_mode")

        st.divider()
        markup('<div class="side-title">Your document</div>')

        uploaded_file = st.file_uploader(
            "Upload a PDF",
            type=["pdf"],
            key=f"uploader_{st.session_state['uploader_key']}",
            label_visibility="collapsed",
            help="Text-based PDFs work best. Scanned images are not supported.",
        )

        samples = available_samples()
        if samples:
            st.write("")
            markup('<div class="side-title">Or try a sample</div>')
            markup('<div class="side-hint">AI and machine learning documents, ready for a quick demo.</div>')
            active = st.session_state.get("sample_choice")
            for sample in samples:
                st.button(
                    f"{sample['icon']}  {sample['title']}",
                    key=f"side_{sample['file']}",
                    use_container_width=True,
                    type="primary" if active == sample["file"] else "secondary",
                    on_click=choose_sample,
                    args=(sample["file"],),
                )

        st.write("")
        has_content = st.session_state["doc"] is not None or uploaded_file is not None
        if st.button("Start over", use_container_width=True, disabled=not has_content):
            reset_session()
            st.rerun()

        st.write("")
        with st.expander("Search settings"):
            chunk_size = st.slider("Passage length (characters)", 300, 1500, 800, 100)
            overlap = st.slider("Passage overlap (characters)", 0, 300, 150, 25)
            top_k = st.slider("Passages used per answer", 1, 8, 3)

    return uploaded_file, chunk_size, overlap, top_k


def render_sidebar_status():
    with st.sidebar:
        st.divider()
        if st.session_state.get("doc"):
            markup('<span class="status-pill status-ready">Document ready</span>')
            st.caption(f"{len(st.session_state['chat_history']) // 2} question(s) asked in this session")
        else:
            markup('<span class="status-pill status-idle">Waiting for a document</span>')

        st.write("")
        with st.expander("About this project"):
            st.markdown(
                "This assistant uses **Retrieval-Augmented Generation (RAG)**. "
                "Text is extracted from the PDF, split into overlapping passages, embedded, "
                "and indexed in FAISS. For each question the closest passages are retrieved "
                "and sent to Gemini, which writes an answer grounded in the document."
            )
            st.caption(f"Answers by {MODEL_NAME}. Search by {EMBEDDING_MODEL}.")


def render_hero():
    markup(
        f"""
        <div class="hero">
            <div class="hero-text">
                <h1>{APP_NAME}</h1>
                <p>{APP_TAGLINE}</p>
                <div class="chips">
                    <span class="chip">Instant summaries</span>
                    <span class="chip">Grounded answers</span>
                    <span class="chip">Highlighted sources</span>
                    <span class="chip">Built-in AI and ML samples</span>
                </div>
            </div>
        </div>
        """
    )


def render_sample_cards(samples):
    markup(
        """
        <div class="section-head">Try it with a sample</div>
        <div class="section-sub">No PDF handy? Open an AI and machine learning document and start asking questions straight away.</div>
        """
    )
    columns = st.columns(len(samples), gap="medium")
    for column, sample in zip(columns, samples):
        pages = sample_page_count(sample["file"])
        with column:
            markup(
                f"""
                <div class="card sample-card">
                    <div class="card-icon" style="background: {sample['gradient']};">{sample['icon']}</div>
                    <h3>{sample['title']}</h3>
                    <p>{sample['description']}</p>
                    <div class="tag-row">
                        <span class="tag">{pages} pages</span>
                        <span class="tag tag-outline" style="color: {sample['accent']}; border-color: {sample['accent']};">{sample['level']}</span>
                    </div>
                </div>
                """
            )
            st.button(
                "Open this sample",
                key=f"land_{sample['file']}",
                type="primary",
                use_container_width=True,
                on_click=choose_sample,
                args=(sample["file"],),
            )


def render_empty_state():
    samples = available_samples()
    if samples:
        render_sample_cards(samples)
    else:
        markup(
            '<div class="empty-note">Upload a PDF from the sidebar to begin. '
            'To enable the built-in samples, keep the samples folder next to app.py.</div>'
        )

    markup(
        """
        <div class="card" style="margin-top: 1.4rem;">
            <h3>How it works</h3>
            <div class="flow">
                <div class="flow-step">
                    <div class="flow-index">1</div>
                    <div><strong>Upload</strong><span>Add a PDF and its text is extracted page by page.</span></div>
                </div>
                <div class="flow-step">
                    <div class="flow-index">2</div>
                    <div><strong>Index</strong><span>The document is split into passages and embedded for semantic search.</span></div>
                </div>
                <div class="flow-step">
                    <div class="flow-index">3</div>
                    <div><strong>Ask</strong><span>The best matching passages are sent to Gemini to write a grounded answer.</span></div>
                </div>
            </div>
        </div>
        """
    )


def render_document_header(doc, sample):
    if sample:
        title = safe(sample["title"])
        meta = f"{safe(doc['name'])}, {doc['size_kb']:.1f} KB"
        pill = '<span class="tag">Sample document</span>'
        icon = sample["icon"]
        icon_style = f"background: {sample['gradient']}; box-shadow: 0 8px 18px rgba(15, 27, 51, 0.16);"
    else:
        title = safe(doc["name"])
        meta = f"{doc['size_kb']:.1f} KB PDF"
        pill = ""
        icon = "📄"
        icon_style = ""

    markup(
        f"""
        <div class="docbar">
            <div class="docbar-icon" style="{icon_style}">{icon}</div>
            <div>
                <div class="title-row"><div class="doc-title">{title}</div>{pill}</div>
                <div class="doc-meta">{meta}</div>
            </div>
        </div>
        <div class="stats">
            <div class="stat">
                <div class="stat-icon tint-teal">📚</div>
                <div><div class="stat-value">{doc['pages']:,}</div><div class="stat-label">Pages</div></div>
            </div>
            <div class="stat">
                <div class="stat-icon tint-indigo">🔤</div>
                <div><div class="stat-value">{doc['words']:,}</div><div class="stat-label">Words</div></div>
            </div>
            <div class="stat">
                <div class="stat-icon tint-amber">🧩</div>
                <div><div class="stat-value">{len(doc['chunks']):,}</div><div class="stat-label">Searchable passages</div></div>
            </div>
            <div class="stat">
                <div class="stat-icon tint-pink">⏱️</div>
                <div><div class="stat-value">{doc['reading_minutes']} min</div><div class="stat-label">Reading time</div></div>
            </div>
        </div>
        """
    )


def render_summary_tab(doc, client):
    markup('<div class="section-title">Summary</div>')
    st.caption("Pick a style and generate. Each style is saved so you can switch back without waiting again.")

    left, right = st.columns([3, 1], vertical_alignment="bottom")
    with left:
        style = st.radio(
            "Summary style",
            list(SUMMARY_STYLES.keys()),
            horizontal=True,
            label_visibility="collapsed",
        )
    with right:
        generate_clicked = st.button("Generate summary", type="primary", use_container_width=True)

    if len(doc["text"]) > MAX_SUMMARY_CHARS:
        st.info(f"This document is long, so the summary is based on the first {MAX_SUMMARY_CHARS:,} characters.")

    if generate_clicked:
        try:
            with st.spinner("Writing your summary"):
                summary = generate(client, build_summary_prompt(doc["text"], style))
            if summary:
                st.session_state["summaries"][style] = summary
            else:
                st.warning("Gemini returned an empty summary. Try again.")
        except Exception as error:
            st.error(f"Summary generation failed: {error}")

    saved = st.session_state["summaries"].get(style)
    if saved:
        with st.container(key="summary_box"):
            st.markdown(saved)
        st.write("")
        st.download_button(
            "Download summary",
            data=saved,
            file_name=f"{os.path.splitext(doc['name'])[0]}_summary.txt",
            mime="text/plain",
        )
    else:
        markup('<div class="empty-note">No summary yet for this style. Select Generate summary to create one.</div>')


def chat_transcript():
    lines = []
    for item in st.session_state["chat_history"]:
        speaker = "You" if item["role"] == "user" else "Assistant"
        lines.append(f"{speaker}: {item['content']}\n")
    return "\n".join(lines)


def render_chat_tab(doc, client, top_k, suggestions):
    markup('<div class="section-title">Ask your document</div>')
    st.caption("Answers come only from the PDF. Follow-up questions are understood in context.")

    history = st.session_state["chat_history"]

    if not history:
        cols = st.columns(len(suggestions))
        for column, suggestion in zip(cols, suggestions):
            with column:
                if st.button(suggestion, use_container_width=True, key=f"suggest_{suggestion}"):
                    st.session_state["pending_question"] = suggestion
                    st.rerun()
    else:
        action_left, action_right, _ = st.columns([1, 1, 3])
        with action_left:
            if st.button("Clear chat", use_container_width=True):
                st.session_state["chat_history"] = []
                st.rerun()
        with action_right:
            st.download_button(
                "Download chat",
                data=chat_transcript(),
                file_name=f"{os.path.splitext(doc['name'])[0]}_chat.txt",
                mime="text/plain",
                use_container_width=True,
            )

    for item in history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
            if item["role"] == "assistant":
                render_sources(item.get("sources", []))

    typed_question = st.chat_input("Ask a question about your PDF")
    pending = st.session_state.pop("pending_question", None)
    question = typed_question or pending

    if question:
        with st.chat_message("user"):
            st.markdown(question)

        try:
            with st.chat_message("assistant"):
                with st.spinner("Searching the document"):
                    sources = retrieve(doc, question, top_k)
                if sources:
                    answer = st.write_stream(
                        stream_generate(client, build_answer_prompt(question, sources, history))
                    )
                    if not answer or not answer.strip():
                        answer = "I could not generate an answer."
                        st.markdown(answer)
                else:
                    answer = "No relevant information was found in the uploaded PDF."
                    st.markdown(answer)
                render_sources(sources)
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": answer, "sources": sources})
        except Exception as error:
            st.error(f"Question answering failed: {error}")


def render_document_tab(doc):
    markup('<div class="section-title">Document text</div>')
    st.caption("The text extracted from your PDF, and the passages it was split into.")

    view = st.radio(
        "View",
        ["Full text", "Passage explorer"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if view == "Full text":
        st.text_area("Extracted text", doc["text"], height=420, label_visibility="collapsed")
        st.download_button(
            "Download extracted text",
            data=doc["text"],
            file_name=f"{os.path.splitext(doc['name'])[0]}_text.txt",
            mime="text/plain",
        )
    else:
        total = len(doc["chunks"])
        number = st.number_input("Passage number", min_value=1, max_value=total, value=1, step=1)
        st.text_area(
            f"Passage {number} of {total}",
            doc["chunks"][number - 1],
            height=220,
        )
        st.caption(
            f"Embedding size: {doc['embeddings'].shape[1]} dimensions. "
            f"Index holds {doc['embeddings'].shape[0]:,} vectors."
        )


def render_footer():
    markup(
        f"""
        <div class="footer">
            {APP_NAME}. Built with Streamlit, PyPDF, Sentence-Transformers, FAISS and Google Gemini.
        </div>
        """
    )


def run(client, uploaded_file, chunk_size, overlap, top_k):
    source = resolve_source(uploaded_file)

    if source is None:
        render_empty_state()
        return

    name, data, sample = source

    try:
        doc = process_document(name, data, chunk_size, overlap)
    except Exception as error:
        st.error(f"Could not read this PDF: {error}")
        return

    render_document_header(doc, sample)
    suggestions = sample["questions"] if sample else GENERIC_QUESTIONS

    summary_tab, chat_tab, text_tab = st.tabs(["Summary", "Chat", "Document text"])

    with summary_tab:
        render_summary_tab(doc, client)

    with chat_tab:
        render_chat_tab(doc, client, top_k, suggestions)

    with text_tab:
        render_document_tab(doc)


def main():
    init_state()
    inject_styles()

    api_key = os.getenv("GEMINI_API_KEY")
    inputs = render_sidebar()
    render_hero()

    if not api_key:
        st.error("Gemini API key not found. Add GEMINI_API_KEY to your .env file and restart the app.")
        st.stop()

    client = get_client(api_key)
    run(client, *inputs)

    render_sidebar_status()
    render_footer()


main()