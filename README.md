# 🏆 FIFA World Cup 2026 – Predictive Analytics & Deep Learning Simulator

This repository contains an end-to-end predictive machine learning and deep learning project designed to model, predict, and simulate the outcome of the **FIFA World Cup 2026** (the first tournament featuring the new 48-team expansion).

The model is trained on a rich historical dataset (1930–2022) of World Cup tournaments, utilizing engineered features such as dynamic Elo ratings, offensive/defensive strength coefficients, and tournament experience. 

---

## 📁 Project Structure

The project is modularized into three sequential Jupyter Notebooks, ensuring clean division between data analysis, classic machine learning modeling, and deep learning neural networks:

```
worldcup/
├── 📓 01_EDA.ipynb              # Exploratory Data Analysis & Dynamic Elo Ratings
├── 📓 02_ML_Simulation.ipynb    # Feature Engineering, Classic ML Models & Monte Carlo Simulation
├── 📓 03_Deep_Learning.ipynb    # PyTorch Neural Network (ANN) Implementation
├── 📋 requirements.txt          # Python dependencies
└── 📁 data-csv/                 # Historical World Cup datasets
```

---

## 🔬 Methodology & Architecture

### 1. Feature Engineering & Avoiding Data Leakage
To train models that generalize well, we engineered features representing team strength and experience at the *precise moment prior to each match*:
* **Dynamic Elo Rating:** A rating system updated game-by-game across the entire 964 World Cup matches:
  $$E_A = \frac{1}{1 + 10^{\frac{R_B - R_A}{400}}}$$
  $$R'_A = R_A + K \cdot (S_A - E_A)$$
  Where $K = 30$ and $S_A$ is the actual outcome (1 for a win, 0.5 for a draw, 0 for a loss).
* **Expanding Window Metrics:** To prevent data leakage (a common trap in sports forecasting), historical metrics like average goals scored (`attack_strength`), goals conceded (`defense_strength`), and winning rate (`historic_win_rate`) are computed using:
  $$\text{Feature}_t = \text{Shift}_1 \left( \text{ExpandingMean}(\text{Data}_{[0 \dots t]}) \right)$$
  This guarantees the model only learns from information available *before* the match kickoff.

### 2. Modeling & Evaluation
We framed the match prediction as a three-class classification problem ($0 = \text{Home Win}$, $1 = \text{Away Win}$, $2 = \text{Draw}$). Because home teams historically win $56.5\%$ of matches in the dataset, we applied **class-frequency balancing** to prevent models from defaulting to a naive home-win strategy.

| Model Architecture | Features | Test Accuracy | Characteristics |
|---|---|---|---|
| **Logistic Regression** | 13 scaled features | **50.26%** | Linear baseline, sensitive to scaling. |
| **Gradient Boosting** | 13 unscaled features | **53.37%** | Iterative boosting, prone to majority-class bias. |
| **Random Forest** | 13 unscaled features | **54.92%** | Bagging ensemble, highly robust to class imbalance. |
| **PyTorch MLP (Neural Net)** | 13 standardized features | **54.92%** | Non-linear deep neural network. |

*Note: In sports forecasting, where random variance is exceptionally high, a 3-class classification accuracy of $\approx 55\%$ is considered state-of-the-art.*

---

## 🧬 PyTorch Neural Network (Notebook 3)

The Artificial Neural Network (ANN) is implemented using PyTorch with a fully connected Multi-Layer Perceptron (MLP) architecture:
* **Inputs:** 13 standardized features.
* **Hidden Layers:** Layer 1 (64 neurons, ReLU) ➔ Dropout (30%) ➔ Layer 2 (32 neurons, ReLU) ➔ Dropout (30%).
* **Outputs:** 3 Logits (Home Win, Away Win, Draw).
* **Regularization:** Weighted Cross Entropy Loss (compensating for class imbalance) and Adam Optimizer ($lr=0.001$, $weight\_decay=1e-5$).

### Overfitting Diagnosis
Our training logs reveal a classic machine learning phenomenon:
* The **Training Loss** drops continuously to $\approx 0.79$.
* The **Test Loss** reaches its absolute minimum at **Epoch 17** ($\approx 1.00$) and begins to diverge upwards.
* **Early Stopping Point:** Epoch 17 represents the optimal model complexity. Beyond this point, the network begins memorizing the noise in the training set rather than general sports dynamics.

---

## 🌍 Monte Carlo Tournament Simulation (Notebook 2)

Using the best-performing model (Random Forest, $54.92\%$ accuracy), we simulated the official FIFA World Cup 2026 tournament format:
* **The 48-Team Format:** 12 groups of 4. The top 2 teams and the 8 best 3rd-placed teams qualify for the Round of 32.
* **Tie-Breaking:** Group standings are resolved by points, with Elo ratings serving as a proxy tie-breaker.
* **The Simulation Engine:** Instead of choosing the most probable outcome deterministically (which eliminates upsets), we simulated matches using probability sampling:
  $$\text{Outcome} \sim \text{Multinomial}(p_{\text{win}}, p_{\text{loss}}, p_{\text{draw}})$$
* **Monte Carlo Loop:** The entire tournament structure was simulated **1,000 times** to compute winning probabilities.

### 🏆 Top 10 World Cup 2026 Favorites:
1. **Argentina** (~14.8%)
2. **Germany** (~14.5%) — *High historical tournament stats bolster their Elo.*
3. **France** (~11.7%)
4. **Brazil** (~10.5%)
5. **Spain** (~7.4%)
6. **Portugal** (~7.4%)
7. **England** (~5.7%)
8. **Netherlands** (~4.1%)
9. **Belgium** (~3.3%)
10. **Croatia** (~2.8%)

---

## 🚀 Setup & Execution

1. Clone this repository:
   ```bash
   git clone https://github.com/your-username/worldcup-simulation.git
   cd worldcup-simulation
   ```
2. Set up virtual environment and install requirements:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Run the Jupyter Notebooks sequentially:
   - Start with [01_EDA.ipynb](01_EDA.ipynb) to inspect the data.
   - Run [02_ML_Simulation.ipynb](02_ML_Simulation.ipynb) to execute the World Cup 2026 simulation.
   - Run [03_Deep_Learning.ipynb](03_Deep_Learning.ipynb) to train the PyTorch MLP model.
