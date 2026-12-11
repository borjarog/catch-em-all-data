# 🎮 Catch ’Em All with Data – Pokémon Stats Analysis

[![Python](https://img.shields.io/badge/Python-blue.svg)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Library-F7931E.svg)](https://scikit-learn.org/)
[![xgboost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-82b74b.svg)](https://xgboost.ai/)

---

## 📌 Project Overview
This project explores the **Pokémon universe with Data Science**, using data pulled directly from the [PokéAPI](https://pokeapi.co/).  
The dataset includes **1,025 Pokémon** (Generations I–IX) with **20 variables**, covering stats, types, generation, height/weight, growth rate, legendary/mythical status, etc.

Our central research question:

👉 *Can we predict if a Pokémon is Legendary using only its battle stats?*

Alongside classification, we also apply **unsupervised learning** to explore Pokémon distributions.

---

## 🎯 Objectives
- Build machine learning models to classify **Legendary vs. Non-Legendary** Pokémon.  
- Compare “honest” models using only battle stats vs. “shortcut” models using game-design variables (capture rate, base experience, growth rate).  
- Use **interpretability methods** (feature importances & SHAP) to understand what defines a Legendary.  
- Explore clustering (PCA + KMeans/DBSCAN) to reveal patterns in Pokémon stats.  

---

## 📊 Methodology

### 🔹 Data Collection
- Data fetched automatically from **PokéAPI** using Python requests.  
- Consolidated into a clean dataset (`pokemon_all.csv`).  

### 🔹 Exploratory Data Analysis
- Distribution of stats across generations and types.  
- Correlations and scatter plots (e.g., Attack vs. Defense by Type).  
- PCA biplots colored by categorical attributes (growth rate, type).  

### 🔹 Classification Models
- Logistic Regression, Random Forest, XGBoost.  
- Hyperparameter tuning with `GridSearchCV`.  
- Metrics: Precision, Recall, F1, ROC-AUC, Confusion Matrix.  
- Comparison between:
  - **Model A**: battle stats + physical attributes.  
  - **Model B**: adding game-design variables (leads to near-perfect but misleading performance).  

### 🔹 Interpretability
- Feature Importances (Random Forest, XGBoost).  
- SHAP values to highlight key stats driving “legendary” predictions.  

### 🔹 Clustering
- PCA for dimensionality reduction.  
- KMeans and DBSCAN clustering to detect natural groups.  
- Evaluation with Silhouette Score, Adjusted Rand Index (ARI), and Normalized Mutual Information (NMI).  

---

## 📈 Key Results
- **Models without game-design variables** (battle stats, height, weight and growth rate) reached ROC-AUC **0.96–0.98** on the test set (205 Pokémon, 14 legendaries), showing that legendaries are statistically distinct.  
- Adding **game-design variables** (capture rate, base experience) pushes ROC-AUC to **0.97–1.00** and XGBoost's F1 for legendaries from **0.61 to 0.89**, but introduces **data leakage**.  
- SHAP analysis confirmed that **Speed, HP, and Special Attack** are the most influential battle stats for distinguishing legendaries.  
- PCA + clustering showed that legendaries often appear on the **edges of stat space**, while mythicals blend more into regular Pokémon clusters.  

---

## 🖼️ Example Visualizations
<p align="center">
  <img src="results/figures/shap.png" alt="SHAP summary for XGBoost" width="600"/><br>
  <em>SHAP summary plot for XGBoost – growth_rate_slow, Speed, HP, and Special Attack strongly contribute to predicting legendaries.</em>
</p>

<p align="center">
  <img src="results/figures/biplot_by_grate_PCA.png" alt="PCA biplot by Growth Rate" width="600"/><br>
  <em>PCA biplot colored by Growth Rate – clear separation of Pokémon with 'slow' growth (includes most legendaries).</em>
</p>

<p align="center">
  <img src="results/figures/attack_vs_defense_by_type1.png" alt="Boxplot by Type and Stat" width="800"/><br>
  <em>Distribution of attack and defense values by primary type – showing how stat profiles vary systematically across types.</em>
</p>

---

## 🗂️ Repository Structure

```
catch-em-all-data/
│── data/ 
│── notebooks/
│ ├── 01_fetch_data.ipynb                 # Data fetching from PokéAPI
│ ├── 02_exploration.ipynb                # Exploratory Data Analysis (EDA)
│ └── 03_modeling.ipynb                   # Classification & Clustering
│── results/ # Figures and visualizations
│── requirements.txt # Dependencies
│── README.md # Project documentation
```

---

## 🧠 Lessons Learned
- **Feature selection matters**: including capture rate or growth rate leads to unrealistic models.  
- **Interpretability is key**: SHAP explains not just “what works” but “why it works.”  
- **Unsupervised learning is exploratory**: results depend heavily on algorithm choice and parameter tuning.  

---

## 🚀 How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com/borjarog/catch-em-all-data.git
   cd catch-em-all-data
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch Jupyter and open the notebooks:
   ```bash
   jupyter notebook
   ```
---

## Author
- Borja Rodrigo Garrido
