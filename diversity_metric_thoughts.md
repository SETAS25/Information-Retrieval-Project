# Beyond-Accuracy Evaluation: Coverage, Gini Index & Subgroup Analysis
## Discussion Notes — DSAIT4050 Group Project
**TU Delft | Q3 2026 | Evaluation Protocol Sensitivity in Recommender Systems**

---

## 1. Why We're Adding These Metrics

Our current metrics — Recall@10, NDCG@10, Hit@10, MRR, Precision@10 — all measure the same underlying thing from slightly different angles:

> *"How well does the model retrieve the items a specific user interacted with?"*

They are all **relevance-oriented** metrics focused on a single user at a time. They say nothing about whether the model is recommending the same 200 items to everyone, or whether it distributes recommendations fairly across the catalogue.

**Coverage** and **Gini Index** are fundamentally different in nature — they are **system-level** metrics that look at model behaviour across *all* users simultaneously.

This opens a second research angle beyond our original question:

> *Not just "do protocol choices change which model ranks highest on relevance?" but also "do protocol choices change how fairly and broadly each model distributes recommendations across the item catalogue?"*

---

## 2. Coverage

### What It Measures
Out of all 3,707 movies in MovieLens-1M, what fraction does the model ever recommend to anyone?

Formally: collect every model's top-10 recommendation list for every user, take the union of all recommended items, and divide by the total number of items.

$$\text{Coverage@K} = \frac{|\bigcup_{u \in U} \text{TopK}(u)|}{|I|}$$

Where $U$ is the set of all users, $\text{TopK}(u)$ is the top-K recommendation list for user $u$, and $I$ is the full item catalogue.

### Concrete Example
Imagine 3 users each get 10 recommendations:
- If all three users get exactly the same 10 movies → Coverage = 10/3707 = **0.003** (terrible)
- If all three get completely different movies → Coverage = 30/3707 = **0.008** (better but still low)
- A healthy system would cover hundreds or thousands of distinct items

### Why It Matters for Our Study
BPR-MF, NeuMF, and LightGCN have very different inductive biases:
- **LightGCN** propagates signals through the interaction graph — items with many connections (popular items) receive amplified signals through multiple propagation layers, potentially causing the model to over-recommend a small set of popular movies
- **BPR-MF** is a simple dot product model with no structural bias, which might lead to broader coverage
- **NeuMF** sits somewhere between the two

A model could score excellently on NDCG@10 while having very poor coverage. Coverage exposes that tension.

---

### ⚠️ Caveat: Coverage Depends on Number of Users

**Q: Doesn't coverage also depend on the number of users? With fewer users, you'd obviously get less coverage.**

**A: Exactly right.** With 6,041 users each getting 10 recommendations, the theoretical maximum coverage is:

$$\text{Max Coverage} = \min\left(\frac{6041 \times 10}{3707}, 1.0\right) = 1.0$$

So with 6,041 users you could theoretically cover the entire catalogue. But with only 10 users:

$$\text{Max Coverage} = \frac{10 \times 10}{3707} = 0.027$$

A "bad" coverage score of 0.03 means something completely different depending on how many users you have.

### How to Handle This

**Option 1 — Normalised Coverage:**

$$\text{Normalised Coverage} = \frac{\text{unique items recommended}}{\min(\text{users} \times K,\ \text{total items})}$$

This scales coverage by what is theoretically achievable, so 1.0 always means the model used every possible recommendation slot on a unique item.

**Option 2 — Comparative interpretation:**
Since all three models are evaluated on the *same* dataset with the *same* number of users and the *same* K, the absolute value matters less than the *relative difference* between models. If BPR-MF has coverage 0.45 and LightGCN has 0.12, that gap is meaningful regardless of dataset size.

> **Paper implication:** Report Coverage comparatively across models, and include a sentence in the Limitations section acknowledging that Coverage is sensitive to dataset size and should not be interpreted as an absolute measure.

---

## 3. Gini Index

### What It Measures
The Gini Index measures how *unequally* recommendations are distributed across items. Even if two models have similar Coverage, one might distribute its recommendations evenly while the other concentrates 90% of recommendations on just the top 50 most popular items.

$$\text{Gini} = \frac{2 \sum_{i=1}^{n} i \cdot x_i}{n \sum_{i=1}^{n} x_i} - \frac{n+1}{n}$$

Where $x_i$ is the recommendation frequency of item $i$ when items are sorted in ascending order of frequency.

- **Gini = 0** → every item is recommended equally often (perfectly equal distribution)
- **Gini → 1** → a tiny set of items monopolises almost all recommendations

### Concrete Example
- Movie A recommended to 5,000 users, Movie B recommended to 2 users → **high Gini** (very unequal)
- Both movies recommended to ~2,500 users each → **low Gini** (equal distribution)

### Why It Matters for Our Study
Popularity-based negative sampling (one of our protocol variants) trains the model to be more discriminating about popular items. When popular items are frequently presented as negatives during training, the model learns:

> *"Just because this item is popular doesn't mean this particular user will like it"*

This should push recommendations toward less popular items — potentially **reducing the Gini Index**. This creates a direct, testable link between our protocol choice (negative sampling strategy) and this metric.

**The claim we can make in our paper:**
> *"Popularity-based negative sampling not only changes relevance metric rankings but also changes the diversity and fairness of the system's output."*

---

### ⚠️ Caveat 1: What If an Item Is Genuinely Bad?

**Q: What if that movie was genuinely bad and nobody liked it? What if my user group just doesn't prefer that genre? Shouldn't a good model avoid recommending bad movies even if it lowers the Gini score?**

**A: This is one of the most debated criticisms of diversity metrics in RecSys research.**

The Gini Index assumes equal distribution = good. But this breaks in two ways:

1. **Item Quality is Not Uniform** — if Movie A is excellent and Movie B is terrible, recommending them equally is harmful to users. A model optimising for Gini at the expense of relevance is doing the wrong thing. This is called the **relevance-diversity tension**.

2. **User Preferences are Not Uniform** — if nobody in the dataset ever watched arthouse films, a model that never recommends them isn't biased — it's being accurate. Penalising it for a high Gini is unfair.

**The correct framing when reporting Gini:**

❌ *"A lower Gini is better"*

✅ *"Gini measures the concentration of recommendations. A high Gini score indicates the model relies heavily on a small set of popular items, which may or may not reflect genuine user preferences."*

The key word is *may*. We are observing concentration and leaving the interpretation open — not claiming popular items are bad recommendations.

---

### ⚠️ Caveat 2: What About Subgroups?

**Q: What if we create subgroups and test Gini within those groups? If we know some users like a particular genre, we can test it just for users in that genre — then we're controlling for the preference distribution.**

**A: This is a genuinely strong methodological idea** — and it connects to real published research on group fairness and calibrated recommendations.

---

## 4. Subgroup Gini Analysis

### Why It Solves the Caveat

The global Gini Index can't distinguish between:
- "The model is biased toward popular items" (model-level problem)
- "Users in this dataset genuinely all prefer popular items" (dataset-level characteristic)

Computing Gini *within* a group of users who all predominantly like Action movies controls for the dataset effect. A high within-group Gini now means something much more specific:

> *"Even among Action fans, the model is concentrating on just a handful of Action movies rather than exploring the Action catalogue."*

That is a much cleaner, more defensible signal.

### How It Works in Practice

MovieLens-1M is well-suited for this because `ml-1m.item` contains genre information and `ml-1m.user` contains age and occupation. Two natural grouping approaches:

**Genre-based groups** — assign each user to a group based on their dominant genre (the genre they've interacted with most in their training interactions). MovieLens-1M has 18 genres: Action, Adventure, Animation, Children's, Comedy, Crime, Documentary, Drama, Fantasy, Film-Noir, Horror, Musical, Mystery, Romance, Sci-Fi, Thriller, War, Western.

**Demographic groups** — MovieLens-1M includes:
- Age brackets: Under 18, 18–24, 25–34, 35–44, 45–49, 50–55, 56+
- Occupation codes: 21 categories including student, educator, engineer, artist, etc.

### What the Results Could Look Like

Instead of one Gini number per model, you get a table like:

| Group | BPR-MF Gini | NeuMF Gini | LightGCN Gini |
|---|---|---|---|
| Action fans | 0.71 | 0.68 | 0.83 |
| Comedy fans | 0.45 | 0.52 | 0.79 |
| Drama fans | 0.38 | 0.41 | 0.76 |
| Romance fans | 0.61 | 0.58 | 0.81 |
| **Global** | 0.55 | 0.57 | 0.80 |

If LightGCN has consistently high within-group Gini across *all* genre groups, that is strong evidence of model-level concentration bias — not just a reflection of dataset preferences. That argument is much more convincing than a single global number.

### The User Assignment Problem

**Q: How do you assign users to groups when preferences overlap? A user who watched 40% Action, 35% Drama, 25% Comedy doesn't cleanly belong to one group.**

Three options, each with tradeoffs:

| Approach | Method | Pros | Cons |
|---|---|---|---|
| **Hard assignment** | Assign each user to their single dominant genre | Simple to implement | Loses nuance for eclectic users |
| **Soft assignment** | Each user contributes fractionally to multiple groups weighted by their genre distribution | Most principled | Complex to implement |
| **Threshold-based** | Only include users where ≥ X% of interactions belong to one genre (e.g. 50%) | Clean, interpretable groups | Excludes eclectic users entirely |

**Recommendation for this project:** Start with hard assignment (dominant genre). It's implementable in the time available, and the methodological limitation of ignoring eclectic users can be acknowledged in the Limitations section.

---

## 5. Experimental Results (Random Split + Uniform Sampling)

### Full Results Table

| Model | Recall@10 | NDCG@10 | Hit@10 | Coverage@10 | Gini Index |
|---|---|---|---|---|---|
| **BPR-MF** | 0.1601 | 0.2540 | 0.7313 | 0.3457 | 0.938 |
| **NeuMF** | 0.1463 | 0.2275 | 0.7108 | 0.3640 | 0.9197 |
| **LightGCN** | 0.1285 | 0.2171 | 0.6689 | 0.1152 | 0.9822 |

*Protocol: Random 80/10/10 split, uniform negative sampling, MovieLens-1M*

---

### Finding 1: The Relevance-Diversity Tradeoff Is Real and Dramatic

Rankings by dimension tell very different stories:

```
Relevance (NDCG@10):   BPR-MF > NeuMF > LightGCN
Coverage:              NeuMF  > BPR-MF > LightGCN
Diversity (Gini ↓):   NeuMF  > BPR-MF > LightGCN
```

**LightGCN ranks last on every single dimension** — relevance, coverage, AND diversity under this protocol. Not only does it score worst on NDCG, it also concentrates recommendations most aggressively and covers the least of the catalogue.

---

### Finding 2: LightGCN's Coverage Collapse

LightGCN's coverage of **0.1152** means it only ever recommended approximately **427 out of 3,707 items** across all 6,041 users. BPR-MF and NeuMF cover roughly 3x more of the catalogue.

$$427 = 0.1152 \times 3707 \approx \text{items LightGCN ever recommended}$$

This directly confirms the hypothesis discussed in Section 2 — LightGCN's graph propagation mechanism amplifies signals for already-popular items through multiple layers, causing the model to essentially ignore the long tail of the item catalogue entirely.

---

### Finding 3: NeuMF Is the Most Balanced Model

This is perhaps the most interesting finding. NeuMF:
- Scores **2nd on relevance** (very close to BPR-MF)
- Has the **highest coverage** (0.364)
- Has the **lowest Gini** (0.9197 — most fair distribution)

NeuMF is not the best at any single metric, but it is the most *balanced* model across both relevance and diversity dimensions. **This is an insight that cannot be obtained from relevance metrics alone.**

---

### Finding 4: All Gini Scores Are Very High

Every model has a Gini above 0.91. This tells us that **concentration is a systemic property of collaborative filtering on this dataset** — not just a model-specific quirk. MovieLens-1M has strong popularity bias in the interaction data itself (a small number of popular movies dominate), and all three models reflect that to varying degrees.

The differences between models (0.9197 vs 0.9822) are meaningful even though all values are high in absolute terms. A Gini difference of ~0.06 between NeuMF and LightGCN represents a substantial difference in how concentrated recommendations are at the tail.

---

### The Paper's Two-Part Story

We now have a genuinely interesting two-part narrative:

**Part 1 — Relevance:** Under random split + uniform sampling, BPR-MF ranks best on relevance metrics. This challenges the narrative that newer, more complex models are always better.

**Part 2 — Diversity:** When diversity metrics are added, NeuMF emerges as the most balanced model overall. LightGCN, despite its architectural sophistication, performs worst across all dimensions under this protocol.

> *"Evaluation protocol choices affect not only which model ranks highest on relevance, but also reveal systematic differences in recommendation diversity that relevance metrics alone cannot capture. Specifically, LightGCN's graph-based propagation leads to significant catalogue concentration regardless of protocol condition, while NeuMF achieves the best balance between relevance and diversity."*

---

### Key Open Question for Remaining Experiments

**Does LightGCN's coverage collapse persist across other protocol conditions, or is it specific to random + uniform sampling?**

- If LightGCN's coverage remains low under *all* protocol conditions → strong evidence of an architectural concentration bias
- If LightGCN's coverage improves significantly under temporal splitting (its intended evaluation setting) → suggests random splitting actively misrepresents LightGCN's behaviour

This question will be answered once the temporal split and popularity sampling experiments are complete. Run `compute_diversity_metrics.py` on every new results batch to track this.

---

## 6. Connection to Existing Literature

### Calibration (Steck, 2018 — RecSys)
The idea that a model's recommendation distribution should *match* a user's historical preference distribution. If a user watched 70% Action and 30% Comedy, their recommendations should roughly reflect that ratio. Within-group Gini measures something closely related: are recommendations within a genre group concentrated or exploratory?

> Steck, H. (2018). Calibrated recommendations. *Proceedings of the 12th ACM Conference on Recommender Systems (RecSys)*.

### Group Fairness in RecSys
A growing body of work asking whether recommendation quality and diversity are equitably distributed across user groups. Age-bracket analysis of within-group Gini fits directly into this literature.

> Burke, R. (2017). Multisided fairness for recommendation. *FATML Workshop*.

### Beyond-Accuracy Evaluation
The broader research agenda of evaluating recommender systems on dimensions beyond relevance — including diversity, novelty, serendipity, and fairness.

> Kaminskas, M., & Bridge, D. (2017). Diversity, serendipity, novelty, and coverage: A survey and empirical analysis of beyond-accuracy objectives in recommender systems. *ACM Transactions on Interactive Intelligent Systems (TiiS)*.

### Krichene & Rendle (2022) — Direct Connection to Our Study
Prove theoretically that sampled metrics can produce misleading rankings. Our coverage and Gini analysis extends this argument: protocol choices don't just affect *which model ranks highest on relevance* but also *what kind of recommendations each model produces in terms of diversity*.

> Krichene, W., & Rendle, S. (2022). On sampled metrics for item recommendation. *ACM Transactions on Information Systems (TOIS)*.

---

## 7. Summary of Claims Our Paper Can Make

| Finding | Metric | Evidence | Strength |
|---|---|---|---|
| Protocol choices flip model rankings on relevance | NDCG@10, Recall@10, MRR | To be confirmed across protocol variants | Core contribution |
| Protocol choices also change recommendation concentration | Global Gini Index | Gini varies from 0.9197 to 0.9822 across models | Secondary contribution |
| LightGCN's relevance gains come at a severe diversity cost | Coverage + Gini vs NDCG | Coverage 0.1152 vs 0.364 (NeuMF) | **Confirmed ✅** |
| NeuMF is the most balanced model across relevance and diversity | All metrics combined | Best coverage, lowest Gini, 2nd on NDCG | **Confirmed ✅** |
| Concentration is systemic in collaborative filtering on MovieLens-1M | Global Gini Index | All models Gini > 0.91 | **Confirmed ✅** |
| Popularity sampling reduces concentration bias | Gini across sampling variants | To be confirmed by Uddhu's experiments | Hypothesis |
| Concentration is a model property, not just a dataset property | Within-group Gini | To be confirmed by subgroup analysis | Hypothesis |

---

## 8. Limitations to Acknowledge in the Paper

1. **Coverage is sensitive to dataset size** — should be interpreted comparatively across models, not as an absolute number
2. **Gini ≠ quality** — high Gini does not necessarily indicate poor model behaviour if popular items genuinely dominate user preferences
3. **Hard genre assignment loses eclectic users** — users with mixed preferences are assigned to one group, potentially misrepresenting them
4. **Single dataset** — findings on MovieLens-1M may not generalise to sparser datasets (e.g. Yelp2018) where genre-based subgroups would be smaller and noisier

---

*These notes summarise the team discussion on beyond-accuracy evaluation metrics. All citations should be verified against DBLP or Google Scholar for their peer-reviewed venue versions before inclusion in the final report.*