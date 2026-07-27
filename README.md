# MLE vs MAP Text Estimation Using Dirichlet Priors

## 📌 Project Overview

This project explores the difference between **Maximum Likelihood Estimation (MLE)** and **Maximum A Posteriori (MAP)** estimation for modeling word probabilities in Natural Language Processing (NLP).

The project uses the **20 Newsgroups text dataset** to analyze how word probability distributions change when moving from a purely data-driven approach (MLE) to a Bayesian approach (MAP) with **Dirichlet priors**.

The main objective is to understand how prior knowledge influences probability estimation and how different prior strengths affect the final word distribution.

---

# 🎯 Problem Statement

In text analysis, word probabilities are often estimated based on how frequently words appear in a dataset.

A common approach is MLE, where probabilities are calculated directly from observed frequencies. However, MLE has an important limitation:

- Words that are not observed receive a probability of zero.
- Rare words may be underestimated.
- The model may become too dependent on the available dataset.

To overcome these limitations, MAP estimation introduces prior knowledge using a Dirichlet distribution, providing smoother and more reliable probability estimates.

---

# 💡 Project Idea

The project compares two approaches:

### Maximum Likelihood Estimation (MLE)

MLE estimates word probabilities only from the available data.

It answers:

> "Based on the documents I have seen, how frequently does each word appear?"

While simple and effective, it does not consider uncertainty or prior assumptions.

---

### Maximum A Posteriori (MAP) Estimation

MAP combines observed data with prior knowledge.

It answers:

> "Considering both the observed documents and previous assumptions, what is the most likely probability distribution?"

A Dirichlet prior is used to smooth the probability distribution and reduce the effect of unseen or rare words.

---

# 📂 Dataset

The project uses the **20 Newsgroups dataset**, a collection of text documents from online discussion groups.

The analysis uses documents from three categories:

- `sci.space` — Science and space-related discussions
- `comp.graphics` — Computer graphics discussions
- `rec.sport.baseball` — Baseball-related discussions

Before analysis, the text is cleaned by removing:

- Headers
- Footers
- Quoted content

This ensures that only meaningful document content is used.

---

# ⚙️ Project Workflow

The project follows a complete NLP probability estimation pipeline:

### 1. Text Processing

- Collect text documents from selected categories.
- Convert documents into word-frequency representations.
- Extract the most relevant vocabulary.

---

### 2. Probability Estimation

Word probabilities are estimated using:

**MLE**
- Uses only observed word frequencies.

**MAP**
- Uses observed frequencies along with a Dirichlet prior.
- Produces smoothed probability estimates.

---

### 3. Prior Analysis

Different Dirichlet prior values are tested:

| α Value | Behavior |
|---------|----------|
| 0.5 | Less smoothing, closer to observed data |
| 1 | Equivalent to MLE |
| 2 | Moderate smoothing |
| 5 | Strong smoothing and more balanced probabilities |

This experiment helps understand how prior strength changes the probability distribution.

---

# 📊 Analysis Performed

## 1. Word Probability Comparison

The project identifies the most frequent words and compares their estimated probabilities using:

- MLE
- MAP with different Dirichlet prior values

This visualization shows how Bayesian smoothing modifies probability estimates.

---

## 2. Entropy Analysis

Entropy is used to measure the uncertainty of the probability distribution.

The analysis helps answer:

- Does the prior make the distribution more balanced?
- How does increasing α affect probability spread?
- Does smoothing increase uncertainty?

A higher entropy value indicates a more evenly distributed probability distribution.

---

# 🔍 Key Observations

- MLE relies completely on observed frequencies and may produce zero probabilities.
- MAP provides smoother probability estimates by incorporating prior information.
- Increasing the Dirichlet prior strength makes the distribution more uniform.
- The choice of α controls the balance between observed data and prior assumptions.

---

# 🧠 Concepts Demonstrated

This project covers important concepts in statistics and machine learning:

- Natural Language Processing (NLP)
- Text preprocessing
- Bag-of-Words representation
- Probability estimation
- Maximum Likelihood Estimation
- Bayesian inference
- MAP estimation
- Dirichlet distributions
- Probability smoothing
- Entropy measurement

---

# 🛠️ Technologies Used

- Python
- Scikit-learn
- NumPy
- Matplotlib
- Statistical Modeling
- Natural Language Processing

---

# 📁 Project Structure

```
MLE-MAP-Dirichlet/
│
├── main.py
├── README.md
└── requirements.txt
```

---

# 🚀 Future Improvements

Possible improvements and extensions:

- Compare Dirichlet smoothing with Laplace smoothing
- Apply the model to larger NLP datasets
- Use TF-IDF instead of word counts
- Perform document classification using estimated probabilities
- Experiment with different Bayesian priors
- Extend the analysis to deep learning-based language models

---

# 📚 References

- Scikit-learn 20 Newsgroups Dataset
- Bayesian Statistics and MAP Estimation
- Dirichlet Distribution for Probability Modeling

---
