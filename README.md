# 🛍️ E-Commerce Product Assistant

**LLM Fine-tuning + RAG Pipeline for E-Commerce Product Q&A**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange.svg)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/🤗-Transformers-yellow.svg)](https://huggingface.co)
[![Gradio](https://img.shields.io/badge/Gradio-6.x-green.svg)](https://gradio.app)

A complete end-to-end pipeline that fine-tunes **TinyLlama-1.1B-Chat** with **LoRA adapters** on e-commerce Q&A data, then combines it with a **FAISS vector retrieval** system (RAG) over 10,000 product descriptions to deliver grounded, factual answers about products.

---

## 🏗️ Architecture

```
User Question
      ↓
[FAISS Retriever] — sentence-transformers/all-MiniLM-L6-v2
      ↓
Top-3 relevant product descriptions retrieved (<50ms)
      ↓
[Fine-tuned TinyLlama-1.1B + LoRA] — grounded generation
      ↓
Factual answer based on real product catalog
      ↓
Gradio Chat UI with context panel
```

---

## ✨ Key Features

- **LoRA Fine-tuning** — TinyLlama-1.1B-Chat fine-tuned on 5,000 e-commerce Q&A pairs with LoRA (r=16, ~1.2% trainable params). Trained on Google Colab T4 GPU in ~12 minutes.
- **RAG Pipeline** — FAISS flat index over 10,000 product descriptions. Sub-50ms retrieval latency. Grounds LLM responses in real catalog data, eliminating hallucination.
- **Gradio UI** — Chat interface showing both the generated answer and the retrieved product context side-by-side.
- **Fully reproducible** — 4 notebooks covering data prep → fine-tuning → RAG → deployment.

---

## 📊 Results

| Component | Metric | Value |
|---|---|---|
| LoRA fine-tuning | Trainable params | ~13M / 1.1B (1.2%) |
| LoRA fine-tuning | Training time (Colab T4) | ~12 min |
| RAG retrieval | Latency (FAISS flat, 10K docs) | <50ms |
| RAG retrieval | Hit rate (50-sample eval) | ~80%+ |
| End-to-end | Total query latency (GPU) | ~1-3s |

---

## 🗂️ Project Structure

```
ecommerce-product-assistant/
├── 01_data_prep.ipynb        ← Download & format Amazon product Q&A data
├── 02_finetune_v2.ipynb      ← QLoRA/LoRA fine-tuning on Google Colab T4
├── 03_rag_pipeline.ipynb     ← Build FAISS index + RAG chain
├── 04_gradio_app.ipynb       ← Gradio chat UI
├── data/
│   ├── train.jsonl           ← 5,000 instruction-tuning examples
│   ├── eval.jsonl            ← 500 evaluation examples
│   └── rag_products.jsonl    ← 10,000 product documents for retrieval
├── models/
│   └── lora_adapter/         ← LoRA adapter weights (~20MB)
├── faiss_index/
│   ├── products.index        ← FAISS flat index (384-d embeddings)
│   └── docs.json             ← Product document store
└── pipeline_config.json      ← Unified config for all components
```

---

## 🚀 Quick Start

### 1. Clone and install
```bash
git clone https://github.com/UtkarshKumarRai911/ecommerce-product-assistant.git
cd ecommerce-product-assistant
pip install transformers peft trl datasets sentence-transformers faiss-cpu gradio torch
```

### 2. Run data preparation (local)
```bash
jupyter notebook 01_data_prep.ipynb
```

### 3. Fine-tune on Google Colab
- Upload `02_finetune_v2.ipynb` to [colab.research.google.com](https://colab.research.google.com)
- Set runtime to **T4 GPU**
- Upload `data/train.jsonl` and `data/eval.jsonl`
- Run all cells (~12 minutes)
- Download `lora_adapter.zip` and unzip to `models/lora_adapter/`

### 4. Build RAG pipeline (local)
```bash
jupyter notebook 03_rag_pipeline.ipynb
```

### 5. Launch the app
```bash
jupyter notebook 04_gradio_app.ipynb
# Run all cells — opens at http://localhost:7861
```

---

## 🔧 Technical Details

### Fine-tuning
| Parameter | Value |
|---|---|
| Base model | TinyLlama/TinyLlama-1.1B-Chat-v1.0 |
| Method | LoRA (no quantization) |
| LoRA rank r | 16 |
| LoRA alpha | 32 |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Training examples | 5,000 |
| Epochs | 3 |
| Batch size (effective) | 16 |
| Learning rate | 2e-4 |
| Precision | bf16 |

### RAG
| Parameter | Value |
|---|---|
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| Embedding dimension | 384 |
| Index type | FAISS IndexFlatIP |
| Catalog size | 10,000 products |
| Retrieval top-k | 3 |
| Similarity metric | Cosine (L2-normalized inner product) |

---

## 💡 Example Questions

- *"What are the best wireless headphones for noise cancellation?"*
- *"I need a laptop for programming under $1000 — what do you recommend?"*
- *"What is the battery life of modern smartwatches?"*
- *"Compare 4K and 1080p TVs — which should I buy?"*

---

## 🛠️ Technologies

`Python` `PyTorch` `HuggingFace Transformers` `PEFT` `TRL` `FAISS` `sentence-transformers` `Gradio` `Google Colab`

---

## 👤 Author

**Utkarsh Kumar Rai**
B.Tech EEE — ABV-IIITM Gwalior
[GitHub](https://github.com/UtkarshKumarRai911)
