# Day 04 — Gut Microbiome Enterotype Classifier
### 🧬 30 Days of Bioinformatics | Subhadip Jana

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![License](https://img.shields.io/badge/License-MIT-yellow)

> Unsupervised classification of gut microbiome samples into distinct community types (enterotypes) using Jensen-Shannon Divergence + KMeans clustering with silhouette optimization.

---

## 📊 Dashboard
![Dashboard](outputs/enterotype_dashboard.png)

---

## 🔬 What Are Enterotypes?
Enterotypes are distinct gut microbiome "community types" first described by Arumugam et al. (2011) in *Nature*. Classically driven by:
- **ET1** — *Bacteroides* dominant
- **ET2** — *Prevotella* dominant
- **ET3** — *Ruminococcus* dominant

---

## 📈 Methods
| Method | Purpose |
|--------|---------|
| **Jensen-Shannon Divergence** | Probabilistic distance between microbiome profiles |
| **PCoA** | 2D ordination for visualization |
| **KMeans (k=2–5)** | Unsupervised clustering |
| **Silhouette Score** | Optimal k selection |
| **Silhouette per sample** | Cluster quality visualization |

---

## 📊 Key Results

| Enterotype | n | Dominant Taxon | LGG/Placebo | Shannon |
|------------|---|----------------|-------------|---------|
| **ET1-Bacteroides** | 18 | *Bacteroides vulgatus* | 4/14 | 4.101 |
| **ET3-Ruminococcus** | 9 | *Ruminococcus obeum* | 4/5 | 4.132 |
| **ET4-Faecalibacterium** | 17 | *F. prausnitzii* | 8/9 | 4.135 |

- **Optimal k = 4** (Silhouette = 0.3499)
- ET1-Bacteroides enriched in Placebo group (14/18 samples)
- ET4-Faecalibacterium more balanced between groups

---

## 🚀 How to Run
```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn
python enterotype_classifier.py
```

---

## 📁 Structure
```
day04-enterotype-classifier/
├── enterotype_classifier.py
├── data/
│   ├── otu_table.csv
│   └── metadata.csv
├── outputs/
│   ├── jsd_matrix.csv
│   ├── enterotype_assignments.csv
│   └── enterotype_dashboard.png
└── README.md
```

---

## 🔗 Part of #30DaysOfBioinformatics
**Author:** Subhadip Jana | [GitHub](https://github.com/SubhadipJana1409) | [LinkedIn](https://linkedin.com/in/subhadip-jana1409)
