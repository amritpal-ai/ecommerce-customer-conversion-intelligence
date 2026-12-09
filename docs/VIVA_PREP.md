# Viva Prep: E-Commerce Customer Conversion Intelligence

Run it: `pip install -r requirements.txt` then `streamlit run app.py`
(first load takes ~15 s while the models train; after that it is instant)

For the full "how it works" (pipeline, high-value definition, why no product in the predictor) read `EXPLAINER.md` first. This file is the quick-reference sheet.

> Numbers below come from my run. The dashboard always shows live figures, which may
> differ by a point or so depending on library versions. Quote what is on screen.

---

## 1. What the team asked for → where it is in the dashboard

| Feedback | What was done | Where |
|---|---|---|
| Show the model training: what was trained, which model, what output, accuracy | Model tab: setup summary, 5-model comparison vs baseline, accuracy / ROC-AUC / precision / recall, confusion matrix, feature importance, unseen hold-out predictions | **Model tab** |
| Remove Annual Income | Removed from the CSV, blocked at load time (even if an old CSV is uploaded), and never used in any model or test | `E-commerce.csv` + `engine/data.py` (sidebar note and footer in the app) |
| Add product selection: which product was taken and its retention | Focus product chosen by an explicit rule, with 30 / 60 / 90-day retention, confidence intervals and a repurchase curve. Any product can be inspected | **Products tab** |

## 2. Two-minute walkthrough (say this)

1. "The dataset has 50 customer records and 111 purchase transactions. I removed Annual Income and flattened the messy JSON purchase histories into clean transactions."
2. "I chose **Electronics** as the focus product: it gives 49% of revenue and has the highest average order value, $276. Of customers whose first purchase was Electronics, 50% bought again within 30 days and 87.5% within 90 days."
3. "A Chi-Square test shows the first product bought is strongly associated with customer value (p = 0.0002, Cramér's V = 0.59). Gender is not (p = 0.077)."
4. "I trained five models to predict a high-value customer, defined as spend above the median. Logistic Regression reaches **75% cross-validated accuracy against a 50% naive baseline**, and the strongest predictor is time on site."
5. "The Predict tab lets me change a customer's profile and see the predicted probability live. Product is deliberately not an input, because it is part of what defines high value (EXPLAINER section 3)."

## 3. Key numbers

- Records 50 · Customer IDs 13 · Transactions 111 · Revenue $20,732.59 · Median spend $373.15 (25 high / 25 standard)
- Retention by first product (30 / 60 / 90 days): Electronics 50 / 62.5 / 87.5% · Clothing 57 / 71 / 93% · Home & Garden 40 / 85 / 95% · All 48 / 74 / 92%
- Models, cross-validated accuracy (mean ± SD): KNN 78.0 ± 12.2 · **Logistic Regression 75.3 ± 12.0 (selected)** · Random Forest 74.0 ± 10.2 · Gradient Boosting 67.3 · Decision Tree 67.3 · Baseline 50.0
- Logistic Regression: hold-out 70% (10 records), training 85%, group-aware CV 76.5%, ROC-AUC 0.82, precision 77.7%, recall 73.3%
- Confusion matrix (out-of-fold, 50 records): 20 correct standard, 5 wrongly flagged high, 8 missed high, 17 correct high
- Time on Site: shuffling it drops accuracy by about 23 points; the other inputs contribute about 0

## 4. Likely examiner questions and strong answers

**Why did you change the target? / What is your target?**
Target = high-value customer (total spend above the median, $373). My first target was "repeat purchase", but 94% of customers are repeat buyers, so a model that always says "yes" scores 94% without learning anything. I tested that, plus "repurchase within 30 days" (weak signal, +9 points over guessing), and chose the high-value target, which is balanced (50/50) and clearly learnable (+20 points over guessing in the target test, +25 for the final model). Run `python experiments.py` to reproduce the evidence table (also in EXPLAINER section 1).

**Is 75% accuracy good?**
Against a 50% naive baseline it is +25 points, with ROC-AUC of 0.82. With only 50 records I would not claim more, and I report the uncertainty (SD ±12 points) rather than hiding it.

**Why Logistic Regression and not Random Forest or KNN?**
KNN had the highest mean (78%), but the gap to Logistic Regression is smaller than one standard error, so they are statistically tied. I applied the one-standard-error rule: pick the simplest model among the tied ones. It is easier to explain, less likely to overfit 50 rows, and gives smooth probabilities for the Predict tab.

**Is your model overfitting?**
Training accuracy is 85% versus 75% cross-validated, a 10-point gap, which is modest. I also ran a group-aware check (a Customer ID never appears in both train and test): 76.5%, so the result is not inflated by repeated IDs.

**Why cross-validation when you have a test set?**
The hold-out set has only 10 records, so one record changes accuracy by 10 points. I report it, but the repeated 5-fold cross-validation (15 fits per model) is the reliable number.

**Why did you remove Annual Income?**
Team feedback. It also costs nothing: when I tested the model with and without it, adding it did not meaningfully improve accuracy. Income also changes for the same Customer ID across rows, which makes it unreliable.

**Did you leak information into the model?**
No. Purchase-derived fields (count, total, product) are excluded because they define the target. Review rating is excluded because it is recorded after purchase and 20% is missing. Imputation and scaling happen inside the cross-validation pipeline.

**How is retention defined?**
Among customers whose first purchase was product X, the percentage who placed another order within N days (30 / 60 / 90). Customers with one purchase count as not retained. I did not use "bought the same product again" because almost no one buys the same category twice, which would give ~0% for everything.

**Is Electronics retention actually lower than the others?**
It is slightly lower at 90 days (87.5% vs 92% overall), but cohorts are small (n = 14 to 20) and the confidence intervals overlap, so I describe it as indicative, not proven. The business implication is that Electronics brings the most revenue but may need stronger follow-up campaigns.

**Chi-Square assumptions?**
Expected cell counts should be at least 5. Product passes. Gender has 2 of 6 cells below 5, so the dashboard flags its p-value as indicative. I also report Cramér's V so you can see the effect size, not just significance.

**Why is the first product so strongly associated with value?**
Partly by construction: the first purchase is part of total spend. The test measures how strong the link is; it is not used as a model input for that reason.

**Why no hyper-parameter tuning?**
Tuning on 50 records would overfit the validation folds and make the reported accuracy optimistic. Conservative fixed settings were used on purpose.

**Why is Gender "not significant" but Cramér's V is 0.32?**
With a sample of 50, a moderate effect can fail to reach p < 0.05. That is a power problem, not evidence of no effect, and I state it that way.

**Why can't I pick a product in the live prediction?**
The model predicts total spend, and the product bought is part of that spend (the first purchase is on average 49% of it). Adding it lifts accuracy from 75% to 85%, but that is leakage, not skill. Product is analysed separately in the Products tab, where it belongs.

**What exactly is a high-value customer?**
A customer whose total spend is above the median of all customers ($373.15). The top 25 of 50 are high value. It is a relative split chosen so the classes are balanced; it is not profit or lifetime value.

**Are the other datasets real?**
No, and say so first. Four of the five are synthetic samples generated by `tools/generate_datasets.py` with the same schema as the original. They show that the tool works on different data and that conclusions change with the data. Your findings come from the original dataset only.

**Why does the original dataset use 4 inputs but the others 7?**
Extra inputs (Active Browsing Days, Location, Browsing Interest) only switch on when a dataset has 150+ customers. With 50 customers and 16 cities, Location would be noise. It is a guard against overfitting, applied automatically.

**Why isn't the product a prediction input but Browsing Interest is?**
Browsing interest is what a visitor looked at before buying. The product is what they paid for, and its price is part of the total spend the model predicts. Using it would be circular.

**How do you know the tool isn't tuned to one dataset?**
The same code, same settings and same selection rule run on five datasets of different size and behaviour, and the selected model and strongest signal differ by dataset (`python experiments.py` shows all five side by side).

**Which statistical analyses did you use, and how do they relate to the model?**
Chi-Square tests (with Cramér's V) for categorical inputs and Mann-Whitney U tests (with rank-biserial effect size) for numeric inputs, each tested against customer value, with Holm-adjusted p-values because several tests run at once. On the original data, Time on Site (adjusted p < 0.0001, effect 0.72) and Age (p = 0.007, effect 0.50) are significant; Gender and Browsing Events are not. The model's permutation importance agrees that Time on Site is the strongest input. Statistics show which inputs are linked to value; the model shows how well they predict it.

**Why is Age significant in the test but ignored by the model?**
The test looks at Age alone. Older customers also spend longer on the site, so once the model knows Time on Site, Age adds almost nothing. Tests are one-input-at-a-time; model importance is what each input adds on top of the others.

**Why Mann-Whitney instead of a t-test?**
Time on Site and spend are skewed, and Mann-Whitney does not assume a normal distribution.

## 5. Honest weak spots (know them before the examiner finds them)

- **50 records / 13 Customer IDs**: results are indicative. Say so first; it earns credibility.
- **IDs repeat with different ages and incomes**: I treat each row as an independent record and validated with group-aware splits.
- **Median-split target** is relative to this dataset, not an absolute business threshold.
- **Time on Site does almost all the work**: the other three inputs add roughly nothing. Be ready to say that plainly.
- **Probabilities in the Predict tab** are model estimates from a small sample, not guarantees.
