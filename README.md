# Oncura

Multi-modal TCGA cancer classification — research code and a **browser demo**.

## Live demo (one click)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=rstil2/cancer-alpha&branch=main&mainModule=streamlit_app.py)

If redeploying: Main file path must be **`streamlit_app.py`** (repo root). App URL: **oncura-demo**. Public link:

**https://oncura-demo.streamlit.app**

Research demo only — not for clinical use.

## Run locally

```bash
git clone https://github.com/rstil2/cancer-alpha.git
cd cancer-alpha
./start_demo.sh
```

Open **http://localhost:8501**

Details: [demo/](demo/)

---

## Research

Study 2: LightGBM **98.4%** balanced accuracy (n=1,248 TCGA) — [`src/pipeline/`](src/pipeline/)  
Manuscript: [JBI PDF](science/Combined_Manuscript_JBI.pdf) · [bioRxiv](https://www.biorxiv.org/content/10.1101/2025.07.22.666135v1)  
Numbers: [docs/CANONICAL.md](docs/CANONICAL.md)

---

**Research only.** Not for clinical use. · [LICENSE](LICENSE)
