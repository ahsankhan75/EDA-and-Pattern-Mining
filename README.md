# EDA and Pattern Mining

A two-part data science project covering **Exploratory Data Analysis (EDA)** on unstructured Urdu text and structured medical tabular data, followed by **Frequent Pattern Mining** using brute-force search, a from-scratch Apriori implementation, and library-based Apriori / FP-Growth with association rule mining, performance benchmarking, sampling analysis, and pattern evaluation.

This repository is organized as two Jupyter notebooks with supporting datasets and a Urdu stopwords file. Everything is self-contained: data loading, cleaning, analysis, visualizations, algorithm implementations, and written interpretations live in the notebooks.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Repository Structure & Navigation Guide](#repository-structure--navigation-guide)
3. [Part 1 — Exploratory Data Analysis (`EDA.ipynb`)](#part-1--exploratory-data-analysis-edaiipynb)
4. [Part 2 — Pattern Mining (`Pattern_Mining.ipynb`)](#part-2--pattern-mining-pattern_miningipynb)
5. [Theoretical Foundations](#theoretical-foundations)
6. [How Theory Was Applied in This Project](#how-theory-was-applied-in-this-project)
7. [Key Results & Insights](#key-results--insights)
8. [Setup & Running the Project](#setup--running-the-project)
9. [Dependencies](#dependencies)
10. [Data Sources & Attribution](#data-sources--attribution)
11. [Suggested Reading Order for Visitors](#suggested-reading-order-for-visitors)

---

## Project Overview

| Component | Notebook | Datasets | Core Skills |
|-----------|----------|----------|-------------|
| **Part 1: EDA** | `EDA.ipynb` | `Combined .csv`, `heart.csv` | Text EDA, NLP preprocessing, statistical summaries, univariate/bivariate/multivariate analysis, outlier detection, feature engineering |
| **Part 2: Pattern Mining** | `Pattern_Mining.ipynb` | `groceries.csv`, `Dataset.csv` | Brute-force itemset mining, custom Apriori, mlxtend Apriori/FP-Growth, association rules, runtime comparison, sampling, closed patterns, lift & chi-square |

### What This Project Demonstrates

- **Text vs. tabular EDA**: contrasting methodologies for unstructured Urdu news and structured heart disease records.
- **Algorithm understanding**: implementing Apriori from first principles before using production libraries.
- **Practical pattern mining**: mining co-purchase patterns, generating association rules, and evaluating them with support, confidence, lift, and chi-square.
- **Experimental rigor**: comparing algorithms on runtime, testing the effect of minimum support/confidence thresholds, and validating whether a 50% random sample preserves discovered patterns.

---

## Repository Structure & Navigation Guide

```
EDA and Pattern Mining/
│
├── EDA.ipynb                 # Part 1: Exploratory Data Analysis (68 cells)
├── Pattern_Mining.ipynb      # Part 2: Frequent Pattern Mining (93 cells)
│
├── Combined .csv             # Urdu fake/true news articles (10,083 rows)
├── heart.csv                 # Heart disease patient records (1,025 rows)
├── groceries.csv             # Market basket transactions — German groceries (700 rows)
├── Dataset.csv               # Market basket transactions — Indian grocery items (12,526 rows)
└── stop_words.txt            # Urdu stopwords list (385 words)
```

### Quick File Reference

| File | Type | Used In | Purpose |
|------|------|---------|---------|
| `EDA.ipynb` | Notebook | — | All exploratory analysis for Urdu news and heart disease data |
| `Pattern_Mining.ipynb` | Notebook | — | All frequent pattern mining tasks and evaluations |
| `Combined .csv` | Data | `EDA.ipynb` → Task 1 | Urdu news headlines/articles with FAKE/TRUE labels |
| `heart.csv` | Data | `EDA.ipynb` → Task 2 | Cleveland heart disease dataset (14 clinical features) |
| `groceries.csv` | Data | `Pattern_Mining.ipynb` → Task 1 | Comma-separated items per transaction for manual mining |
| `Dataset.csv` | Data | `Pattern_Mining.ipynb` → Tasks 2–3 | Headerless, variable-length transaction file for library-based mining |
| `stop_words.txt` | Resource | `EDA.ipynb` → Task 1 (j, k) | Urdu stopwords for text filtering before word clouds |

---

## Part 1 — Exploratory Data Analysis (`EDA.ipynb`)

**68 cells** organized into two major tasks. Markdown cells contain assignment questions; code cells perform the analysis; several markdown cells contain detailed written answers.

### Notebook Map — `EDA.ipynb`

| Cell Range | Section | What to Look At |
|------------|---------|-----------------|
| 0–1 | Title & Task 1 intro | Assignment framing |
| 2 | Imports | `pandas`, `matplotlib`, `LughaatNLP`, `WordCloud`, `spaCy` |
| 3–7 | **Task 1a** — Load & clean Urdu data | `pd.read_csv('Combined .csv')`, label fixing, shape validation `(10083, 2)` |
| 8–9 | **Task 1b** — Label distribution | Bar chart of FAKE vs TRUE counts |
| 10–11 | **Task 1c** — Character length histogram | `char_length` feature engineering |
| 12–13 | **Task 1d** — Descriptive stats by label (chars) | `groupby` aggregation |
| 14–15 | **Task 1e** — Word count stats | `str.split().str.len()` |
| 16–17 | **Task 1f** — Overlapping word-count histograms | Fake vs True comparison |
| 18–19 | **Task 1g** — Top 20 words per label | `collections.Counter` |
| 20–21 | **Task 1h** — Unique word count histograms | Vocabulary richness by label |
| 22–29 | **Task 1i–k** — Word clouds | Raw, stopword-filtered (split), stopword-filtered (spaCy) |
| 30 | Tokenization comparison answer | `split()` vs spaCy for Urdu |
| 31–32 | Task 2 intro & imports | `seaborn`, `numpy` added |
| 33–36 | **Section 1** — Load heart data, missing values | `heart.csv`, heatmap of nulls |
| 37–38 | **Section 2** — Variable categorization | Continuous / discrete / categorical classification |
| 39–40 | **Section 3a** — Descriptive statistics | `.describe()`, skewness, kurtosis |
| 41–42 | **Section 3b** — Univariate numerical | Histograms + KDE, box plots |
| 43–44 | **Section 3c** — Univariate categorical | Count plots, pie charts, frequency tables |
| 45–46 | **Section 4a** — Correlation analysis | Heatmap, scatter plots for correlated pairs |
| 47–48 | **Section 4b** — Grouped analysis by target | Box plots, violin plots, group statistics |
| 49–50 | **Section 5a** — Pair plot | `sns.pairplot` colored by disease status |
| 51–52 | **Section 5b** — Advanced viz | Pivot heatmap, bubble chart |
| 53–54 | **Section 6** — Outlier detection | IQR method, Z-score (|z| > 3) |
| 55–56 | **Section 7** — Feature engineering | `age_group`, `risk_score`, binned features |
| 57–61 | **Final summary** | 2×3 dashboard, statistics table, written findings |
| 62–66 | **Final analysis questions** | 4 detailed Q&A responses comparing approaches |

---

### Task 1: Urdu Fake News EDA

**Dataset:** `Combined .csv` — sourced from the [Ax-to-Grind Urdu Dataset](https://github.com/Sheetal83/Ax-to-Grind-Urdu-Dataset)

| Property | Value |
|----------|-------|
| Rows (after cleaning) | 10,083 |
| Columns | `News Items` (Urdu text), `Label` (FAKE / TRUE) |
| Label balance | FAKE: 5,053 · TRUE: 5,030 |

#### Data Cleaning Pipeline (Cells 4–6)

1. **Load** with `index_col=0` to drop the serial number column.
2. **Drop** rows with missing values.
3. **Strip whitespace** from labels (e.g., `" Fake"` → `"FAKE"`).
4. **Remove duplicate header row** introduced when multiple CSVs were merged (row where label column equals `"Label"`).
5. **Validate** final shape is `(10083, 2)`.

#### Analyses Performed

| Analysis | Method | Key Finding |
|----------|--------|-------------|
| Label distribution | Bar chart | Nearly perfectly balanced dataset |
| Character length | Histogram + groupby stats | FAKE articles are much longer (avg ~529 chars) than TRUE (avg ~172 chars) |
| Word count | `split()` tokenization | FAKE avg ~116 words vs TRUE avg ~34 words |
| Top words | `Counter` per label | Different vocabulary profiles between fake and real news |
| Unique word count | `len(set(tokens))` per article | Vocabulary diversity differs by label |
| Word clouds | `WordCloud` with Urdu font | Visual frequency maps before and after stopword removal |
| Stopword removal | `stop_words.txt` + `LughaatNLP.normalize()` | Cleaner semantic signal in word clouds |
| Tokenization comparison | `split()` vs `spaCy` blank Urdu model | spaCy separates punctuation; `split()` keeps punctuation attached to tokens |

#### NLP Tools Used

- **[LughaatNLP](https://github.com/Lughaat/LughaatNLP)**: Urdu text normalization (handling Unicode variants, diacritics).
- **spaCy** (`nlp = spacy.blank('ur')`): Linguistically aware tokenization.
- **WordCloud**: Visual word frequency with a Nastaleeq Urdu font (`Jameel Noori Nastaleeq`).

---

### Task 2: Heart Disease EDA

**Dataset:** `heart.csv` — [UCI Heart Disease / Kaggle Heart Disease](https://www.kaggle.com/datasets/ronitf/heart-disease-uci)

| Property | Value |
|----------|-------|
| Rows | 1,025 (303 original + additional records) |
| Columns | 14 (13 features + `target`) |
| Missing values | 0 |
| Target balance | Disease (1): 526 · No disease (0): 499 |

#### Variable Classification

| Type | Columns |
|------|---------|
| **Continuous** | `trestbps`, `chol`, `thalach`, `oldpeak` |
| **Discrete** | `age` |
| **Categorical** | `sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`, `target` |

#### EDA Sections Completed

1. **Data loading & quality** — `.info()`, `.describe()`, missing value heatmap (none found).
2. **Univariate analysis** — Histograms with KDE overlays, box plots for outlier visualization, count/pie charts for categoricals.
3. **Bivariate analysis** — Correlation heatmap; grouped box/violin plots by `target`.
4. **Multivariate analysis** — `pairplot` on key variables (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`); advanced heatmap of mean values by target × chest pain type; bubble chart.
5. **Outlier detection** — IQR fences and Z-score thresholding on all numerical columns.
6. **Feature engineering**:
   - `age_group`: Young (<40), Middle-aged (40–55), Senior (>55)
   - `risk_score`: Composite score from high blood pressure, cholesterol, fasting blood sugar, exercise angina, and ST depression
7. **Summary dashboard** — 2×3 subplot grid with target distribution, age by target, risk score, correlation heatmap, thalach violin plot, and cholesterol box plot.

#### Top 5 Heart Disease Insights

1. **`thalach` (max heart rate)** is a strong differentiator — higher in patients with disease (~158 bpm median) vs without (~139 bpm).
2. **`oldpeak` (ST depression)** shows a counterintuitive pattern — higher values associate more with *no* disease in this dataset.
3. **Age groups** — seniors have higher disease prevalence.
4. **Chest pain type (`cp`)** interacts with other features in the advanced heatmap.
5. **Cholesterol outliers** exist but were retained as clinically plausible extremes.

---

## Part 2 — Pattern Mining (`Pattern_Mining.ipynb`)

**93 cells** across three tasks, progressing from manual implementation to library-based mining, benchmarking, and statistical pattern evaluation.

### Notebook Map — `Pattern_Mining.ipynb`

| Cell Range | Section | What to Look At |
|------------|---------|-----------------|
| 0–2 | Imports | `mlxtend`, `networkx`, `matplotlib`, `seaborn` |
| 3–8 | **Task 1** — Load & preprocess `groceries.csv` | Transaction parsing, `TransactionEncoder` |
| 9–11 | **Q1: Brute-force** | `itertools.combinations`, min_support = 5% |
| 12–22 | **Q2: Custom Apriori** | `createC1`, `selectLk`, `createCk`, `apriori_custom` |
| 23–25 | **Task 2 setup** — Load `Dataset.csv` | Line-by-line CSV parsing (no header, variable columns) |
| 26–37 | **Task 2 Q1: mlxtend Apriori** | Support thresholds 1%, 3%, 5% + association rules |
| 38–47 | **Task 2 Q2: FP-Growth** | Same support thresholds + association rules |
| 48–50 | **Task 2 Q3: Runtime comparison** | Timed benchmark plot |
| 51–61 | **Task 2 Q4: Evaluation takeaways** | Written answers on performance & parameters |
| 62–80 | **Task 2 Q5: 50% sampling analysis** | Sample creation, re-run both algorithms, comparison viz |
| 81–90 | **Task 3: Closed patterns & evaluation** | Closed itemset filter, lift, chi-square |
| 91–92 | Closing | Empty cell + sign-off |

---

### Task 1: Manual Frequent Pattern Mining on `groceries.csv`

**Dataset:** German grocery store transactions (popular ML teaching dataset)

| Property | Value |
|----------|-------|
| Transactions | 700 |
| Unique items | 152 |
| Avg items/transaction | ~4.0 |
| Format | Single `Items` column, comma-separated products |

#### Step-by-Step Pipeline

```
groceries.csv
    → Parse each row into a list of items
    → EDA: transaction lengths, top-20 item frequencies, length distribution plot
    → One-hot encode via TransactionEncoder (for later tasks)
    → Brute-force mining (combinations of size 1–3)
    → Custom Apriori implementation
```

#### Question 1: Brute-Force Approach (Cells 9–11)

- Enumerates all combinations of itemset sizes 1, 2, and 3 using `itertools.combinations`.
- Counts transactions where each combination is a subset.
- Filters by `min_support = 0.05` (5%).
- **Result:** 24 frequent itemsets found.
- **Top item:** `whole milk` (support = 0.2514, appears in 25.14% of transactions).

#### Question 2: From-Scratch Apriori (Cells 12–22)

Custom functions (no `mlxtend` allowed in this section):

| Function | Role |
|----------|------|
| `createC1(dataSet)` | Generate candidate 1-itemsets |
| `selectLk(dataSet, Ck, minSupport)` | Scan database, count support, return frequent k-itemsets |
| `createCk(Lk, k)` | Join step — generate candidate (k)-itemsets from frequent (k−1)-itemsets |
| `apriori_custom(dataSet, minSupport)` | Full iterative Apriori loop |

**Results:**

| Min Support | Total Frequent Itemsets | Notable Patterns |
|-------------|------------------------|------------------|
| 0.01 (1%) | 314 | `whole milk` (0.2514), `{other vegetables, whole milk}` (0.0643) |
| 0.10 (10%) | 7 | Only the most dominant single items survive |

---

### Task 2: Library-Based Mining on `Dataset.csv`

**Dataset:** Indian grocery transaction data (headerless CSV)

| Property | Value |
|----------|-------|
| Transactions | 12,526 |
| Unique items | 12 |
| Avg items/transaction | ~5.2 |
| Items | Milk, Ghee, Coffee Powder, Yogurt, Bread, Sweet, Sugar, Butter, Cheese, Panner, Lassi, Tea Powder |

Each row is read line-by-line and split on commas (variable number of items per transaction).

#### Apriori via mlxtend (Cells 26–37)

Frequent itemsets mined at three support thresholds; association rules generated with varying confidence cutoffs:

| Min Support | Frequent Itemsets | Min Confidence | Association Rules |
|-------------|-------------------|----------------|-------------------|
| 1% | 1,835 | 0.30 | Thousands of rules |
| 3% | 793 | 0.25 | 2,774 rules |
| 5% | 298 | 0.20 | 1,446 rules |

#### FP-Growth via mlxtend (Cells 38–47)

Produces **identical itemset counts** to Apriori at each support level (as expected — both are exact algorithms):

| Min Support | Frequent Itemsets |
|-------------|-------------------|
| 1% | 1,835 |
| 3% | 793 |
| 5% | 298 |

#### Runtime Comparison (Cells 48–50)

| Min Support | Apriori (seconds) | FP-Growth (seconds) |
|-------------|-------------------|---------------------|
| 1% | 0.1385 | 23.7252 |
| 3% | 0.0502 | 9.5981 |
| 5% | 0.0221 | 3.4132 |

**Observation:** On this sparse, low-item-count dataset, Apriori is dramatically faster because FP-Growth's tree construction overhead dominates. FP-Growth typically wins on dense datasets with many frequent patterns — here the opposite holds.

#### 50% Sampling Analysis (Cells 62–80)

- Random 50% sample with `random_state=42`.
- Both algorithms re-run at 1%, 3%, 5% support.
- **Speedup:** Apriori ~1.4–1.7× faster; FP-Growth ~2× faster.
- **Pattern stability:** Top-20 overlap = **80%** (16/20 patterns shared).
- **Itemset counts:** Nearly identical between full and sample datasets at all thresholds.

---

### Task 3: Closed Patterns & Statistical Evaluation (Cells 81–90)

#### Closed Itemset Mining

An itemset X is **closed** if no proper superset of X has the same support.

- Mined at 5% support → 298 frequent itemsets.
- All top single-item patterns (Milk, Ghee, Coffee Powder, etc.) are closed because no superset shares their exact support (~44% each).

#### Pattern Evaluation Metrics

| Metric | Formula / Meaning | Application in Project |
|--------|-------------------|------------------------|
| **Support** | P(A ∩ B) — frequency of itemset in transactions | Primary filter for frequent itemsets |
| **Confidence** | P(B\|A) = support(A∪B) / support(A) | Association rule strength threshold |
| **Lift** | confidence(A→B) / support(B) | Measures correlation vs. independence; lift > 1 = positive association |
| **Chi-square** | N × (P(AB) − P(A)P(B))² / (P(A)P(B)(1−P(A))(1−P(B))) | Tests statistical independence of item co-occurrence |

**Observation:** Because all 12 items appear in ~44% of transactions independently, most lift values cluster near 1.0 and chi-square values are low — indicating near-independence despite high individual frequency. This is a dataset characteristic (items co-occur broadly rather than in specific correlated bundles).

---

## Theoretical Foundations

### 1. Exploratory Data Analysis (EDA)

EDA is the process of systematically examining a dataset before modeling. Its goals:

- **Understand structure** — dimensions, types, missingness.
- **Summarize distributions** — central tendency, spread, shape (skewness, kurtosis).
- **Discover relationships** — correlations, group differences.
- **Detect anomalies** — outliers, data quality issues.
- **Generate hypotheses** — features worth modeling, transformations needed.

EDA differs by data type:

| Aspect | Text (Urdu News) | Tabular (Heart Disease) |
|--------|------------------|------------------------|
| Primary unit | Tokens, sentences | Rows, columns |
| Key metrics | Length, word frequency, vocabulary richness | Mean, median, correlation, distribution shape |
| Preprocessing | Normalization, stopword removal, tokenization | Missing value handling, type casting, binning |
| Visualization | Histograms of lengths, word clouds | Box plots, heatmaps, pair plots, violin plots |

### 2. Frequent Pattern Mining

**Market basket analysis** discovers which items frequently appear together in transactions.

#### Core Concepts

- **Itemset**: A set of one or more items (e.g., {Milk, Bread}).
- **Support**: Fraction of transactions containing the itemset.

$$\text{support}(X) = \frac{|\{t \in T : X \subseteq t\}|}{|T|}$$

- **Confidence** (for rule A → B):

$$\text{confidence}(A \rightarrow B) = \frac{\text{support}(A \cup B)}{\text{support}(A)}$$

- **Lift**:

$$\text{lift}(A \rightarrow B) = \frac{\text{confidence}(A \rightarrow B)}{\text{support}(B)}$$

- **Closed itemset**: No superset has the same support — a compact representation of frequent patterns.
- **Chi-square test**: Evaluates whether co-occurrence is statistically significant or explainable by chance.

### 3. Apriori Algorithm

**Key principle (Apriori property):** If an itemset is infrequent, all its supersets must also be infrequent. Conversely, if an itemset is frequent, all its subsets must be frequent.

**Algorithm steps:**

```
1. C₁ = all single items
2. L₁ = {c ∈ C₁ : support(c) ≥ min_support}
3. k = 2
4. While L_{k-1} ≠ ∅:
     a. C_k = candidates generated by joining L_{k-1}
     b. L_k = {c ∈ C_k : support(c) ≥ min_support}
     c. k = k + 1
5. Return ⋃ L_k
```

**Complexity concern:** Multiple database scans; candidate generation can explode on dense data.

### 4. FP-Growth Algorithm

Builds a **compact FP-tree** (Frequent Pattern tree) in two passes:

1. **First scan:** Count item frequencies, filter by min_support, order items by frequency.
2. **Second scan:** Insert each transaction into the FP-tree.
3. **Mining:** Recursively mine conditional FP-trees for patterns.

**Advantage:** Avoids explicit candidate generation; typically faster on dense datasets.
**Disadvantage:** Tree construction overhead can dominate on sparse, low-pattern datasets (as observed in this project).

### 5. Brute-Force Baseline

Enumerates all possible itemset combinations up to a fixed size and checks each against every transaction. Simple but computationally expensive — serves as a correctness baseline and teaching tool.

---

## How Theory Was Applied in This Project

### EDA Theory → Practice

| Theory | Application in `EDA.ipynb` |
|--------|---------------------------|
| Distribution analysis | Histograms of character/word counts; KDE overlays on heart disease features |
| Group comparison | `groupby(label)` for Urdu stats; violin/box plots by `target` for heart data |
| Correlation analysis | Pearson correlation heatmap; scatter plots for \|r\| > 0.3 |
| Outlier theory (IQR, Z-score) | Applied to all numerical heart features; documented counts per method |
| Feature engineering theory | Created `age_group` (binning), `risk_score` (domain-driven composite) |
| NLP preprocessing theory | Unicode normalization, stopword filtering, tokenization strategy comparison |
| Visualization best practices | Consistent color coding (steelblue/salmon), labeled axes, annotated dashboards |

### Pattern Mining Theory → Practice

| Theory | Application in `Pattern_Mining.ipynb` |
|--------|--------------------------------------|
| Support thresholding | Swept 1%, 3%, 5%, 10% across both datasets to observe pattern explosion/contraction |
| Apriori property | Implemented join-and-prune in `createCk` / `selectLk` — infrequent subsets pruned before scanning |
| Candidate generation | Brute-force (combinations) vs Apriori (level-wise) vs FP-Growth (tree-based) |
| Association rules | Generated with `association_rules()` using confidence thresholds (0.2–0.3) |
| Algorithm complexity | Timed both algorithms; analyzed why Apriori wins on sparse data |
| Sampling theory | 50% random sample with fixed seed; measured speedup and pattern overlap |
| Closed pattern theory | Filtered itemsets where no superset shares identical support |
| Statistical independence | Computed lift and chi-square to test whether co-occurrences are meaningful |

---

## Key Results & Insights

### Urdu Fake News (EDA)

| Metric | FAKE | TRUE |
|--------|------|------|
| Avg character length | 528.6 | 171.8 |
| Avg word count | 115.8 | 34.4 |
| Max word count | 1,188 | 190 |

Fake news articles are systematically **longer and more verbose** than genuine articles — a potentially useful feature for a fake news classifier.

### Heart Disease (EDA)

- **`thalach`** emerged as the strongest single-feature differentiator between disease groups.
- **`oldpeak`** showed unexpected inverse association — worth investigating with domain experts.
- **`risk_score`** composite feature captures multi-factor cardiovascular risk.
- Recommended modeling features: `thalach`, `cp`, `oldpeak`, `exang`, `age`, `chol`.

### Groceries — Custom Mining

- `whole milk` dominates at 25.14% support.
- At 10% support, only 7 itemsets survive — illustrating how threshold choice drastically prunes results.
- Custom Apriori found 314 itemsets at 1% support, validating against brute-force top patterns.

### Indian Grocery — Library Mining

- 12 items with ~44% individual support each → near-uniform distribution.
- Lift ≈ 1.0 for most rules → items appear together at roughly chance levels given their high individual frequency.
- Apriori 170× faster than FP-Growth at 1% support on this specific dataset shape.

### Sampling Robustness

- 50% sample preserved 80% of top-20 patterns and nearly identical itemset counts.
- Validates sampling as a viable strategy for exploratory pattern mining on large, stable datasets.

---

## Setup & Running the Project

### Prerequisites

- Python 3.8+
- Jupyter Notebook or JupyterLab

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/EDA-and-Pattern-Mining.git
cd "EDA and Pattern Mining"

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows

# Install dependencies
pip install pandas numpy matplotlib seaborn wordcloud networkx mlxtend spacy LughaatNLP jupyter
python -m spacy download xx_ent_wiki_sm   # optional; project uses spacy.blank('ur')
```

### Urdu Font for Word Clouds

Cells 24 and 27–29 in `EDA.ipynb` reference a local Urdu Nastaleeq font:

```
font_path='/Users/ahsankhan7503/Library/Fonts/Jameel Noori Nastaleeq Regular.ttf'
```

**Before running on your machine**, update this path to a Nastaleeq font installed on your system, or download [Jameel Noori Nastaleeq](https://www.fonts.net/font/jameel-noori/nastaleeq) and point `font_path` to it. Without a valid Urdu font, word cloud cells will fail to render Arabic-script text correctly.

### Running the Notebooks

```bash
jupyter notebook EDA.ipynb
jupyter notebook Pattern_Mining.ipynb
```

**Recommended execution order:**

1. `EDA.ipynb` — Run all cells top to bottom (Task 1 then Task 2).
2. `Pattern_Mining.ipynb` — Run all cells sequentially; Task 2 depends on outputs from earlier cells for the sampling comparison section.

> **Note:** `Dataset.csv` has no header and variable columns per row. It is intentionally read line-by-line (not with `pd.read_csv` directly) to avoid parsing errors.

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `pandas` | Data loading, manipulation, groupby |
| `numpy` | Numerical operations |
| `matplotlib` | Base plotting |
| `seaborn` | Statistical visualizations (heatmaps, pair plots, violin plots) |
| `wordcloud` | Urdu word cloud generation |
| `spacy` | Urdu tokenization |
| `LughaatNLP` | Urdu text normalization |
| `mlxtend` | Apriori, FP-Growth, association rules, TransactionEncoder |
| `networkx` | Graph-based visualizations (imported for pattern networks) |
| `scipy` | Statistical functions (optional, referenced in EDA) |
| `jupyter` | Notebook runtime |

---

## Data Sources & Attribution

| Dataset | File | Source |
|---------|------|--------|
| Urdu Fake News | `Combined .csv` | [Ax-to-Grind Urdu Dataset](https://github.com/Sheetal83/Ax-to-Grind-Urdu-Dataset) by Sheetal83 |
| Urdu Stopwords | `stop_words.txt` | [Urdu Stop Words](https://github.com/SyedMuhammadMuhsinKarim/Urdu-Stop-Words) by SyedMuhammadMuhsinKarim |
| Heart Disease | `heart.csv` | [UCI Machine Learning Repository — Heart Disease](https://archive.ics.uci.edu/ml/datasets/heart+disease) / [Kaggle](https://www.kaggle.com/datasets/ronitf/heart-disease-uci) |
| German Groceries | `groceries.csv` | Commonly used ML course dataset (transactional market basket data) |
| Indian Grocery | `Dataset.csv` | Course-provided transactional dataset (12 product categories) |

---

## Suggested Reading Order for Visitors

If you are exploring this repository for the first time, follow this path:

### 1. Start Here — This README
Get the big picture: what was built, why, and where everything lives.

### 2. Skim the Notebook Titles
Open each notebook and read **only the markdown cells** first. They contain the assignment questions and written answers that explain the reasoning behind each step.

### 3. `EDA.ipynb` — Task 1 (Urdu Text)
- Cells 3–7: Understand the cleaning decisions (label whitespace, duplicate headers).
- Cells 8–21: Follow the progression from simple counts → distributions → vocabulary analysis.
- Cells 22–30: Compare the three word cloud approaches and read the tokenization answer.

### 4. `EDA.ipynb` — Task 2 (Heart Disease)
- Cells 33–40: Data structure and descriptive statistics.
- Cells 41–48: Univariate and bivariate visualizations — the core of tabular EDA.
- Cells 49–56: Multivariate analysis, outliers, and feature engineering.
- Cells 57–66: Summary dashboard and the four final analysis questions (best written section).

### 5. `Pattern_Mining.ipynb` — Task 1 (Manual Mining)
- Cells 3–8: Transaction preprocessing pipeline.
- Cells 9–11: Brute-force baseline — understand the computational cost.
- Cells 12–22: **Custom Apriori** — the most important algorithmic section.

### 6. `Pattern_Mining.ipynb` — Task 2 (Library Mining)
- Cells 25–37: mlxtend Apriori + association rules at multiple thresholds.
- Cells 38–50: FP-Growth + runtime comparison chart.
- Cells 51–61: Read the evaluation takeaways (markdown answers).
- Cells 62–80: Sampling experiment — compare tables and bar charts.

### 7. `Pattern_Mining.ipynb` — Task 3 (Evaluation)
- Cells 84–90: Closed itemsets, lift analysis, chi-square computation.

### 8. Data Files
- Open `Combined .csv` in a text editor to see raw Urdu text and labels.
- Open `groceries.csv` and `Dataset.csv` to understand transaction formats.
- Browse `stop_words.txt` to see the Urdu stopword list used in preprocessing.

---

## Project Architecture (High-Level Flow)

```mermaid
flowchart TD
    subgraph EDA["Part 1: EDA.ipynb"]
        A[Combined .csv] --> B[Clean & Normalize Urdu Text]
        B --> C[Text Statistics & Word Clouds]
        D[heart.csv] --> E[Variable Classification]
        E --> F[Univariate / Bivariate / Multivariate Analysis]
        F --> G[Outlier Detection & Feature Engineering]
        G --> H[Summary Dashboard & Written Findings]
    end

    subgraph PM["Part 2: Pattern_Mining.ipynb"]
        I[groceries.csv] --> J[Brute-Force Itemset Mining]
        J --> K[Custom Apriori Implementation]
        L[Dataset.csv] --> M[mlxtend Apriori]
        L --> N[mlxtend FP-Growth]
        M --> O[Association Rules]
        N --> O
        O --> P[Runtime Benchmark]
        P --> Q[50% Sampling Comparison]
        Q --> R[Closed Patterns + Lift + Chi-Square]
    end

    EDA --> PM
```

---

## License

This project was completed as an academic assignment. Dataset licenses follow their respective source repositories. If you reuse this work, please cite the original dataset authors linked above.

---

*Built with Python, Jupyter, pandas, mlxtend, and LughaatNLP.*
