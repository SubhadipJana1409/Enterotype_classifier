"""
================================================================
Day 04 — Gut Microbiome Enterotype Classifier (REAL DATA)
Author  : Subhadip Jana
Dataset : peerj32 — LGG Probiotic vs Placebo
          44 samples × 130 real gut taxa

What are Enterotypes?
  Enterotypes are distinct gut microbiome "community types"
  first described by Arumugam et al. (2011) in Nature.
  Classically 3 enterotypes:
    • ET1: Bacteroides-driven
    • ET2: Prevotella-driven
    • ET3: Ruminococcus-driven

Methods:
  • Jensen-Shannon Divergence distance matrix
  • PAM clustering (k=2,3,4) with silhouette selection
  • KMeans as alternative
  • PCoA visualization of enterotypes
  • Dominant taxon identification per cluster
  • Silhouette score optimization
  • Classification of each sample into enterotype
================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy.spatial.distance import jensenshannon
from scipy.stats import kruskal
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.preprocessing import normalize
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# ─────────────────────────────────────────────────────────────
# SECTION 1: LOAD DATA
# ─────────────────────────────────────────────────────────────

print("🔬 Loading peerj32 dataset...")
otu_raw = pd.read_csv("data/otu_table.csv", index_col=0)
meta    = pd.read_csv("data/metadata.csv",  index_col=0)

otu_df  = otu_raw.T.astype(float)
taxa    = otu_df.columns.tolist()

# Relative abundance (proportions — required for JSD)
rel_df  = otu_df.div(otu_df.sum(axis=1), axis=0)
# Add small pseudocount to avoid log(0) in JSD
rel_df  = rel_df + 1e-10
rel_df  = rel_df.div(rel_df.sum(axis=1), axis=0)

group  = meta["group"]
time   = meta["time"].astype(str)

print(f"✅ {len(otu_df)} samples × {len(taxa)} taxa")

# ─────────────────────────────────────────────────────────────
# SECTION 2: JENSEN-SHANNON DIVERGENCE DISTANCE MATRIX
# ─────────────────────────────────────────────────────────────

print("\n📐 Computing Jensen-Shannon Divergence matrix...")

def jsd_matrix(df):
    """Pairwise Jensen-Shannon Divergence distance matrix."""
    arr = df.values
    n   = arr.shape[0]
    dm  = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            d = jensenshannon(arr[i], arr[j])
            dm[i,j] = dm[j,i] = d
    return pd.DataFrame(dm, index=df.index, columns=df.index)

jsd_dm = jsd_matrix(rel_df)
jsd_dm.to_csv("outputs/jsd_matrix.csv")
print("✅ JSD distance matrix computed")

# ─────────────────────────────────────────────────────────────
# SECTION 3: PCoA FOR VISUALIZATION
# ─────────────────────────────────────────────────────────────

def pcoa(dist_matrix):
    D  = dist_matrix.values.copy()
    n  = D.shape[0]
    H  = np.eye(n) - np.ones((n,n))/n
    B  = -0.5 * H @ (D**2) @ H
    eigvals, eigvecs = np.linalg.eigh(B)
    idx     = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]; eigvecs = eigvecs[:,idx]
    pos     = eigvals > 0
    eigvals = eigvals[pos]; eigvecs = eigvecs[:,pos]
    coords  = eigvecs * np.sqrt(eigvals)
    var_exp = eigvals / eigvals.sum() * 100
    ncols   = min(5, coords.shape[1])
    return pd.DataFrame(coords[:,:ncols], index=dist_matrix.index,
                        columns=[f"PC{i+1}" for i in range(ncols)]), var_exp

print("\n🔭 Running PCoA on JSD matrix...")
pcoa_coords, pcoa_var = pcoa(jsd_dm)
print(f"✅ PC1={pcoa_var[0]:.1f}%  PC2={pcoa_var[1]:.1f}%")

# ─────────────────────────────────────────────────────────────
# SECTION 4: OPTIMAL K SELECTION (Silhouette Score)
# ─────────────────────────────────────────────────────────────

print("\n🔍 Finding optimal number of enterotypes...")

# Use PCoA coordinates as features for clustering
X = pcoa_coords[["PC1","PC2","PC3"]].values if "PC3" in pcoa_coords.columns \
    else pcoa_coords[["PC1","PC2"]].values

sil_scores = {}
models     = {}
for k in range(2, 6):
    km    = KMeans(n_clusters=k, random_state=42, n_init=50)
    labels = km.fit_predict(X)
    sil   = silhouette_score(X, labels)
    sil_scores[k] = sil
    models[k]     = (km, labels)
    print(f"   k={k}: Silhouette={sil:.4f}")

best_k      = max(sil_scores, key=sil_scores.get)
best_model, best_labels = models[best_k]
print(f"\n✅ Optimal k={best_k} (Silhouette={sil_scores[best_k]:.4f})")

# ─────────────────────────────────────────────────────────────
# SECTION 5: ASSIGN ENTEROTYPES
# ─────────────────────────────────────────────────────────────

# Classic enterotype names based on dominant taxon per cluster
pcoa_coords["Cluster"] = best_labels

# Find dominant taxon per cluster
cluster_taxa = {}
for c in range(best_k):
    idx        = np.where(best_labels == c)[0]
    cluster_mean = rel_df.iloc[idx].mean()
    dominant   = cluster_mean.idxmax()
    cluster_taxa[c] = dominant
    print(f"   Cluster {c}: dominant = {dominant}")

# Map cluster → enterotype name
def get_et_name(dominant):
    d = dominant.lower()
    if "bacteroides" in d:  return "ET1-Bacteroides"
    if "prevotella"  in d:  return "ET2-Prevotella"
    if "ruminococcus" in d or "clostridium" in d: return "ET3-Ruminococcus"
    return f"ET{list(cluster_taxa.values()).index(dominant)+1}-{dominant.split()[0][:12]}"

et_map  = {c: get_et_name(t) for c, t in cluster_taxa.items()}
pcoa_coords["Enterotype"] = pcoa_coords["Cluster"].map(et_map)
pcoa_coords["Group"]      = group.values
pcoa_coords["Time"]       = time.values

# Save results
results_df = pcoa_coords[["Enterotype","Cluster","Group","Time"]].copy()
results_df["Dominant_Taxon"] = results_df["Cluster"].map(cluster_taxa)
results_df.to_csv("outputs/enterotype_assignments.csv")
print("\n✅ Enterotype assignments saved")

print("\n📊 Enterotype distribution:")
print(results_df["Enterotype"].value_counts().to_string())
print("\nEnterotype × Group:")
print(pd.crosstab(results_df["Enterotype"], results_df["Group"]).to_string())

# ─────────────────────────────────────────────────────────────
# SECTION 6: STATISTICAL TEST (Enterotype vs Group)
# ─────────────────────────────────────────────────────────────

# Shannon diversity per enterotype
def shannon(c):
    c = c[c > 0]; p = c/c.sum()
    return -np.sum(p * np.log(p))

shannon_vals = rel_df.apply(lambda row: shannon(row.values), axis=1)
results_df["Shannon"] = shannon_vals.values

groups_data = [results_df[results_df["Cluster"]==c]["Shannon"].values
               for c in range(best_k)]
if len(groups_data) > 1 and all(len(g) > 0 for g in groups_data):
    _, kw_p = kruskal(*groups_data)
    print(f"\nShannon diversity across enterotypes: KW p={kw_p:.4f}")

# ─────────────────────────────────────────────────────────────
# SECTION 7: DASHBOARD
# ─────────────────────────────────────────────────────────────

print("\n🎨 Generating dashboard...")

ET_COLORS = ["#E74C3C","#3498DB","#2ECC71","#9B59B6"]
et_names  = sorted(results_df["Enterotype"].unique())
et_pal    = {et: ET_COLORS[i] for i, et in enumerate(et_names)}

fig = plt.figure(figsize=(22, 18))
fig.suptitle(
    "Gut Microbiome Enterotype Classification — REAL DATA\n"
    "LGG Probiotic vs Placebo | peerj32 dataset\n"
    f"44 samples × 130 taxa | KMeans (k={best_k}, JSD distance)",
    fontsize=15, fontweight="bold", y=0.99
)

# ── Plot 1: PCoA colored by Enterotype ──
ax1 = fig.add_subplot(3, 3, 1)
for et, color in et_pal.items():
    sub = pcoa_coords[pcoa_coords["Enterotype"]==et]
    ax1.scatter(sub["PC1"], sub["PC2"], c=color, label=et,
                s=120, alpha=0.85, edgecolors="white", linewidth=0.8)
    # Add cluster centroid
    ax1.scatter(sub["PC1"].mean(), sub["PC2"].mean(),
                c=color, s=300, marker="*", edgecolors="black", linewidth=1.2)
ax1.set_xlabel(f"PC1 ({pcoa_var[0]:.1f}%)")
ax1.set_ylabel(f"PC2 ({pcoa_var[1]:.1f}%)")
ax1.set_title("PCoA — Enterotype Clusters\n(JSD distance, ★ = centroid)",
              fontweight="bold", fontsize=10)
ax1.legend(fontsize=8); ax1.axhline(0,color="gray",lw=0.5); ax1.axvline(0,color="gray",lw=0.5)

# ── Plot 2: PCoA colored by Group ──
ax2 = fig.add_subplot(3, 3, 2)
PAL_GROUP = {"LGG":"#E74C3C","Placebo":"#3498DB"}
for g, color in PAL_GROUP.items():
    sub = pcoa_coords[pcoa_coords["Group"]==g]
    # Mark enterotype with shape
    ax2.scatter(sub["PC1"], sub["PC2"], c=color, label=g,
                s=100, alpha=0.8, edgecolors="white", linewidth=0.5)
ax2.set_xlabel(f"PC1 ({pcoa_var[0]:.1f}%)")
ax2.set_ylabel(f"PC2 ({pcoa_var[1]:.1f}%)")
ax2.set_title("PCoA — Colored by Treatment Group\n(LGG vs Placebo)",
              fontweight="bold", fontsize=10)
ax2.legend(fontsize=9)
ax2.axhline(0,color="gray",lw=0.5); ax2.axvline(0,color="gray",lw=0.5)

# ── Plot 3: Silhouette score optimization ──
ax3 = fig.add_subplot(3, 3, 3)
ks   = list(sil_scores.keys())
sils = list(sil_scores.values())
bars = ax3.bar(ks, sils, color=["#2ECC71" if k==best_k else "#BDC3C7" for k in ks],
               edgecolor="black", linewidth=0.8)
for bar, val in zip(bars, sils):
    ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
             f"{val:.3f}", ha="center", fontsize=9, fontweight="bold")
ax3.set_xlabel("Number of Clusters (k)")
ax3.set_ylabel("Silhouette Score")
ax3.set_title(f"Optimal k Selection\n(Best k={best_k} highlighted)",
              fontweight="bold", fontsize=10)
ax3.set_xticks(ks)

# ── Plot 4: Enterotype × Group crosstab heatmap ──
ax4 = fig.add_subplot(3, 3, 4)
ct = pd.crosstab(results_df["Enterotype"], results_df["Group"])
sns.heatmap(ct, ax=ax4, annot=True, fmt="d", cmap="YlOrRd",
            linewidths=0.5, cbar_kws={"label":"Sample count"})
ax4.set_title("Enterotype × Treatment Group\n(Sample counts)",
              fontweight="bold", fontsize=10)
ax4.set_xlabel("Group"); ax4.set_ylabel("Enterotype")

# ── Plot 5: Shannon diversity per enterotype ──
ax5 = fig.add_subplot(3, 3, 5)
sns.boxplot(data=results_df, x="Enterotype", y="Shannon",
            palette=et_pal, width=0.5, ax=ax5, linewidth=1.5,
            flierprops={"marker":"o","markersize":4})
sns.stripplot(data=results_df, x="Enterotype", y="Shannon",
              palette=et_pal, size=5, jitter=True, alpha=0.7, ax=ax5)
ax5.set_title("Shannon Diversity per Enterotype",
              fontweight="bold", fontsize=10)
ax5.set_xlabel(""); ax5.set_ylabel("Shannon Entropy")
ax5.tick_params(axis="x", labelsize=8)

# ── Plot 6: Top taxa per enterotype (heatmap) ──
ax6 = fig.add_subplot(3, 3, 6)
# Get top 5 taxa per enterotype
top_taxa = set()
for c in range(best_k):
    idx  = np.where(best_labels == c)[0]
    top5 = rel_df.iloc[idx].mean().nlargest(5).index.tolist()
    top_taxa.update(top5)
top_taxa = list(top_taxa)

# Mean abundance per enterotype
et_means = {}
for et in et_names:
    idx = results_df[results_df["Enterotype"]==et].index
    et_means[et] = rel_df.loc[idx, top_taxa].mean()
et_mean_df = pd.DataFrame(et_means).T
et_mean_df.columns = [t.replace("et rel.","").strip()[:20] for t in top_taxa]

sns.heatmap(et_mean_df, ax=ax6, cmap="YlOrRd", annot=True,
            fmt=".3f", linewidths=0.5,
            cbar_kws={"label":"Mean Rel. Abundance"})
ax6.set_title("Top Taxa Mean Abundance\nper Enterotype",
              fontweight="bold", fontsize=10)
ax6.tick_params(axis="x", labelsize=7, rotation=45)
ax6.tick_params(axis="y", labelsize=8)

# ── Plot 7: Silhouette per sample ──
ax7 = fig.add_subplot(3, 3, 7)
sil_vals = silhouette_samples(X, best_labels)
y_lower  = 10
for c in range(best_k):
    c_sil = np.sort(sil_vals[best_labels==c])
    y_upper = y_lower + len(c_sil)
    ax7.fill_betweenx(np.arange(y_lower, y_upper),
                      0, c_sil, alpha=0.7, color=ET_COLORS[c],
                      label=et_map[c])
    y_lower = y_upper + 5
ax7.axvline(sil_scores[best_k], color="red", lw=2, linestyle="--",
            label=f"Avg={sil_scores[best_k]:.3f}")
ax7.set_xlabel("Silhouette Coefficient")
ax7.set_ylabel("Sample")
ax7.set_title(f"Silhouette Plot\n(k={best_k})", fontweight="bold", fontsize=10)
ax7.legend(fontsize=8)

# ── Plot 8: Enterotype distribution bar ──
ax8 = fig.add_subplot(3, 3, 8)
et_counts = results_df["Enterotype"].value_counts()
bars = ax8.bar(et_counts.index, et_counts.values,
               color=[et_pal[e] for e in et_counts.index],
               edgecolor="black", linewidth=0.8)
for bar, val in zip(bars, et_counts.values):
    ax8.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.2,
             str(val), ha="center", fontweight="bold", fontsize=11)
ax8.set_ylabel("Number of Samples")
ax8.set_title("Enterotype Distribution", fontweight="bold", fontsize=10)
ax8.tick_params(axis="x", labelsize=8)

# ── Plot 9: Summary table ──
ax9 = fig.add_subplot(3, 3, 9)
ax9.axis("off")
rows = []
for et in et_names:
    sub    = results_df[results_df["Enterotype"]==et]
    dom    = sub["Dominant_Taxon"].iloc[0]
    dom    = dom.replace("et rel.","").strip()[:20]
    n_lgg  = (sub["Group"]=="LGG").sum()
    n_plc  = (sub["Group"]=="Placebo").sum()
    sh_mean= sub["Shannon"].mean()
    rows.append([et, str(len(sub)), dom, f"{n_lgg}/{n_plc}", f"{sh_mean:.3f}"])

rows += [
    ["Optimal k",       str(best_k),        "", "", ""],
    ["Best Silhouette", f"{sil_scores[best_k]:.4f}", "", "", ""],
    ["Distance metric", "JSD",              "", "", ""],
    ["Algorithm",       "KMeans",           "", "", ""],
]
tbl = ax9.table(
    cellText=rows,
    colLabels=["Enterotype","n","Dominant Taxon","LGG/Plac","Shannon"],
    cellLoc="center", loc="center"
)
tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1.3, 2.0)
for j in range(5):
    tbl[(0,j)].set_facecolor("#BDC3C7")
for i, et in enumerate(et_names, 1):
    tbl[(i,-1 if False else 0)].set_facecolor(et_pal[et])
    tbl[(i,0)].set_text_props(color="white", fontweight="bold")
ax9.set_title("Enterotype Summary", fontweight="bold", fontsize=11, pad=20)

plt.tight_layout(rect=[0,0,1,0.96])
plt.savefig("outputs/enterotype_dashboard.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ Dashboard saved → outputs/enterotype_dashboard.png")

# ─────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────

print("\n" + "="*55)
print("FINAL SUMMARY")
print("="*55)
print(f"Optimal enterotypes (k)  : {best_k}")
print(f"Best silhouette score    : {sil_scores[best_k]:.4f}")
for et in et_names:
    sub = results_df[results_df["Enterotype"]==et]
    print(f"\n{et}:")
    print(f"  Samples     : {len(sub)}")
    print(f"  LGG/Placebo : {(sub['Group']=='LGG').sum()}/{(sub['Group']=='Placebo').sum()}")
    print(f"  Dominant    : {sub['Dominant_Taxon'].iloc[0]}")
    print(f"  Shannon     : {sub['Shannon'].mean():.3f}")
print("\n✅ All outputs saved!")
