# Explainer: how this project works

Everything the dashboard deliberately does *not* show on screen lives here.
Read it once, top to bottom, before the viva.

**Contents**
1. How the results are generated (step by step)
2. What a "high-value customer" is
3. Why there is no product selection in the live prediction
4. The datasets, and how to add your own
5. Where everything lives (folder map)
6. Glossary

> The numbers quoted in sections 1 to 3 come from the **E-Commerce Original** dataset (50 customers). Every other dataset produces its own numbers; section 4 lists them.

---

## 1. How the results are generated

The pipeline has nine steps. Each one maps to a file, so you can point at the code.

### Step 0: Pick a dataset  (`app.py`, `engine/datasets.py`)
Nothing is assumed. The app opens on a start screen that lists every CSV in the `datasets/` folder (or you upload one). Only after you choose does it run the steps below on that dataset. Every result on screen is computed fresh for the chosen dataset, then cached so switching back is instant.

### Step 1: Load and clean the dataset  (`engine/data.py → prepare`)
- The original CSV has 50 rows. Three columns (*Purchase History*, *Browsing History*, *Product Reviews*) contain messy text that looks like JSON, in three different layouts.
- **Annual Income is dropped immediately** (per team feedback). Even if someone uploads an old file that still has it, it is removed on load, so it can never reach a chart or a model.
- If a customer's purchase history exists but cannot be read, that row is **skipped** (and the header shows "N unreadable rows skipped"). It is never silently scored as "zero spend".
- The text columns are parsed into proper tables. Result: **111 individual purchases**, each with a date, a product category and a price.

### Step 2: Build the customer-level features  (`engine/data.py → engineer_dataset`)
For each customer row we calculate:
- `Purchase_Total`: sum of all their purchase prices
- `Purchase_Count`: number of purchases
- `Browsing_Event_Count`: number of browsing events
- `Browsing_Active_Days`: number of different days they browsed on
- `Browsing_Interest`: the product category they browsed most ("Not recorded" if the data has none)
- `Review_Rating`: average star rating, when the review text states one (analysis only, never a model input)
- `Entry_Product`: the product category of their **first** purchase (sorted by date)
- `Days_To_Repurchase`: days between their first and second purchase (blank if they never came back)

### Step 3: Define the target  (`engine/data.py → prepare`)
`High_Value_Customer = 1` if `Purchase_Total` is above the dataset median (**$373.15**), otherwise `0`. This gives exactly 25 high-value and 25 standard customers. See section 2 for the full explanation.

### Step 4: Product retention  (`engine/data.py → build_entry_cohort, retention_story`)
This is the "Products" tab.
1. Group customers by the product they bought **first**.
2. For each group, count how many bought **again** within 30, 60 and 90 days.
3. Retention % = customers who came back ÷ customers in the group.

Example (Electronics, 90 days): 16 customers started with Electronics, 14 bought again within 90 days → **87.5%**.

Because each group has only 14 to 20 customers, every rate also shows a **95% confidence interval** (Wilson method). For Electronics it is 64% to 97%, which is wide. That is why the dashboard calls differences between products "indicative", not proven.

**Why the "focus product" is Electronics:** the rule is simply "highest revenue". Electronics brings in 49.3% of all revenue and has the highest average order value ($276.31). You can still select any product in the dashboard.

### Step 5: Chi-Square tests  (`engine/data.py → chi_square_test`)
This is the "Insights" tab. It asks: *is customer value linked to a category, or could the pattern be chance?*
- Build a count table (for example: product × high/standard value).
- The Chi-Square test compares those counts with what we would see if there were no link.
- **p < 0.05** means the link is unlikely to be chance. **Cramér's V** says how strong it is (0 = none, 1 = perfect).

| Test | p-value | Cramér's V | Reading |
|---|---|---|---|
| First product vs value | 0.0002 | 0.59 | Significant, strong. Partly built in, because the first purchase counts toward total spend |
| Gender vs value | 0.077 | 0.32 | Not significant at 5%; the sample is small, so this is a lack of evidence, not proof of no link |

### How to read p and Cramér's V  (the badges on every Insights card)
Every test answers two *different* questions, and each badge answers one of them.

**p-value: "Could this pattern just be chance?"**
- It is the probability of seeing a pattern at least this strong **if there were truly no link**.
- Small p (below 0.05) = unlikely to be chance = **significant**. Large p = the data gives no reliable evidence of a link.
- `p < 0.0001` means under 1 in 10,000. The app shows that instead of a long string of zeros.
- `p = 0.6183` means a gap this size would show up by luck about 62% of the time, so there is nothing to see.
- Warning: p alone is misleading. With thousands of customers, a trivially small difference can still give a tiny p; with 50 customers, a real difference can fail to reach 0.05.

**Cramér's V: "If it is real, how big is it?"**
- It measures the **strength of the link** between two categories, from **0** (none: knowing the group tells you nothing about customer value) to **1** (perfect: the group completely determines it).
- Formula: V = √( χ² ÷ (n × (k − 1)) ), where χ² is the Chi-Square statistic, n the number of customers and k the smaller of the number of rows or columns. It divides out the sample size, so it is comparable across tests.
- Rough guide: **below 0.1** negligible · **0.1 to 0.3** weak/modest · **0.3 to 0.5** moderate · **above 0.5** strong.

**Why V is different on every card:** each card compares a different grouping against customer value. V is simply *how different the "high value" share is from group to group*. Look at the bars:

| Card (Electronics Marketplace) | High-value share by group | Verdict | p | V |
|---|---|---|---|---|
| First product | Electronics 66%, Gaming 53%, Home & Garden 38%, Office Supplies 28% | Big spread, so a real link | < 0.0001 | 0.29 |
| Gender | Female 52%, Male 48%, Other 48% | Nearly identical, so no link | 0.6183 | 0.04 |
| Location | Spread of a few points across cities | Mostly noise | 0.7171 | 0.09 |

So: **p says whether the link is real, V says how large it is.** First product is both real and moderate. Gender and Location are neither. Reporting both is what stops someone saying "your p-value is only small because you have many rows" (V answers that) or "your effect looks big but could be luck" (p answers that).

**Caveat on First product:** part of its link is built in, because the first purchase counts toward total spend and Electronics is expensive. That is why it is analysed as a segment and is not a prediction input.

### Step 5b: Statistical screening of the model's inputs  (`engine/data.py → screen_inputs`)
The Chi-Square tests above cover segments (product, gender, location). Because *first product* is not a model input, they do not by themselves justify the model. So every model input is also tested against customer value, which is the "Do the model's inputs matter?" card in the Insights tab.

| Input type | Test | Effect size |
|---|---|---|
| Categorical (Gender, Location, Browsing Interest) | Chi-Square test of independence | Cramér's V |
| Numeric (Time on Site, Age, Browsing Events, Active Days) | **Mann-Whitney U** (compares high-value vs standard customers) | Rank-biserial correlation (0 = no difference, 1 = complete separation) |

- **Why Mann-Whitney and not a t-test?** Time on Site and spend are skewed, and Mann-Whitney does not assume a normal distribution.
- **Why "adjusted" p-values?** Testing 4 to 7 inputs at once raises the chance of a false positive. The **Holm correction** compensates for that, so an input only counts as significant if it still passes after adjustment.

Result for the original dataset:

| Input | Test | Adjusted p | Effect size | Model importance |
|---|---|---|---|---|
| Time on Site | Mann-Whitney U | < 0.0001 | 0.72 | 0.227 |
| Age | Mann-Whitney U | 0.007 | 0.50 | 0.006 |
| Gender | Chi-Square | 0.154 | 0.32 | 0.006 |
| Browsing Events | Mann-Whitney U | 0.284 | 0.14 | -0.027 |

**How this connects to the model:** the statistics and the model agree on the strongest input (Time on Site), in all five datasets. They differ on Age: Age is significant *on its own*, but the model barely uses it. That is expected, since older customers also tend to spend longer on the site, so once Time on Site is known Age adds almost nothing. Statistical tests look at one input at a time; the model's importance shows what each input adds *on top of the others*.

Together: the tests show *which inputs are linked to value*, and the model shows *how well they predict it*.

### Step 6: Choose what the model is allowed to see  (`engine/config.py`)
The model only ever sees **behaviour and profile**, never anything about what the customer bought.

| Input | Type | Used when |
|---|---|---|
| Time on Site | Behaviour | Always |
| Age | Profile | Always |
| Browsing Events | Behaviour | Always |
| Gender | Profile | Always |
| Active Browsing Days | Behaviour | Dataset has **150+ customers** |
| Location | Profile | Dataset has **150+ customers** |
| Browsing Interest | Behaviour (category browsed) | Dataset has **150+ customers** |

**Why the 150-customer rule?** Every extra input is another thing the model can mistake for a pattern. With 50 customers and 16 cities, Location would just be noise (about 3 customers per city), so small datasets use the four core inputs only. Larger datasets can support the extra ones. In the extended set, rare cities or categories (fewer than 5 customers) are pooled into one "other" group inside the model.

**Why Browsing Interest is allowed but Product is not:** browsing interest is what the visitor *looked at* (known before they buy); the product is what they *paid for* (part of total spend). See section 3.

Always excluded, and why:
- **Annual Income**: removed per feedback; dropped on load even from uploaded files.
- **Anything about purchases (total, count, product):** these *define* the target, so using them would be cheating.
- **Review rating**: written after the purchase, and often missing.
- **Customer ID**: just a label.

### Step 7: Train and validate five models  (`engine/models.py → evaluate_models`)
Models: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, K-Nearest Neighbours. A "model" that always guesses one class is included as the **baseline to beat**.

How each one is tested:
- **Pre-processing sits inside the pipeline** (fill gaps, scale numbers, encode gender). So in every test, the model is only allowed to learn from its own training rows.
- **Repeated cross-validation:** the 50 customers are split into 5 groups; the model trains on 4 and is tested on the 5th, rotating through all 5; this is repeated 3 times with different shuffles. That gives 15 test scores per model, so we see both the average and the spread.
- **Hold-out test:** a separate 80/20 split (40 train / 10 test), shown as "unseen customers".
- **Group-aware check:** a Customer ID never appears in both training and test, to prove repeated IDs are not inflating the score.

| Model | Accuracy (mean ± SD) |
|---|---|
| K-Nearest Neighbours | 78.0% ± 12.2 |
| **Logistic Regression (selected)** | **75.3% ± 12.0** |
| Random Forest | 74.0% ± 10.2 |
| Gradient Boosting | 67.3% ± 11.2 |
| Decision Tree | 67.3% ± 10.6 |
| Baseline (guess one class) | 50.0% |

### Step 8: Pick the model  (`engine/models.py → select_model`)
KNN has the highest average, but it beats Logistic Regression by only 2.7 points, while one standard error is 3.2 points. They are statistically tied. Rule: **among tied models, take the simplest** (the "one-standard-error rule"). That is Logistic Regression: easier to explain, less likely to overfit 50 rows, and it produces smooth probabilities for the predictor.

**What you see on screen:** the Model tab colours the selected model **blue** and, when a different model scored higher, marks that one **teal ("Highest score")**. A one-line note appears only in that case, for example *"Logistic Regression is within the margin of error of Gradient Boosting (±1.0 pts) and simpler, so it is used."* That is the answer to "why isn't the tallest bar selected?".

**Model choice switch (sidebar):** *Simplest top performer* (default, the rule above) or *Highest accuracy* (use the top score even if the lead is within the margin of error). Switching it changes the Model card, the charts and the live predictor together. Useful in a viva: show the examiner both.

Why the rule is sound: in the Fashion dataset, Gradient Boosting leads Logistic Regression by only 0.6 points against a ±1.0 margin, and it overfits more (training 82% vs 76%).

### Step 9: Output and live prediction
- **Confusion matrix:** for every customer, a prediction made by a model that never saw them. Logistic Regression: 20 standard customers correct, 5 wrongly flagged high, 8 high-value customers missed, 17 correct.
- **Feature importance:** shuffle one input and measure how much accuracy drops. Time on Site: about 23 points. Age, Gender, Browsing Events: about 0. In plain words, **the model is essentially driven by Time on Site.**
- **Live prediction:** the final model is refit on all 50 customers. Your slider values go through the same pre-processing and the model outputs a probability. Above 50% means "likely high value".

### Why the target was chosen this way (the evidence)
Run `python experiments.py` to reproduce this table:

| Candidate target | Share "yes" | Guessing scores | Random Forest scores | Verdict |
|---|---|---|---|---|
| Repeat purchase (2+ orders) | 94% | 94% | 92% | Rejected: a model that always says "yes" already scores 94% |
| Repurchase within 30 days | 48% | 52% | 61% | Rejected: weak signal (+9 pts) |
| **High-value (spend > median)** | **50%** | **50%** | **70%** | **Selected (+20 pts)** |

---

## 2. What a "high-value customer" is

**Definition:** a customer whose **total spend across all their purchases is above the median** of all customers. In this dataset the median is **$373.15**.

Plain-language version: *line up all 50 customers from lowest to highest total spend, then split at the middle. The top 25 are "high value". The bottom 25 are "standard value".*

**Real examples from the data**

| Customer | Time on site | Purchases | Total spend | Label |
|---|---|---|---|---|
| ID 1006 | 456 | 3 | $816.90 | High value |
| ID 1008 | 299 | 3 | $796.40 | High value |
| ID 1001 (one row) | 121 | 1 | $34.50 | Standard value |

**What it is not**
- Not *profit*: the data has prices but no costs.
- Not *loyalty*: someone can spend a lot in one purchase and never return.
- Not *lifetime value*: we only see a limited purchase history.

**Why the median and not a fixed number like "$500"?**
- It makes the two groups the same size, so accuracy is meaningful (a pure guess scores 50%).
- It avoids inventing a business threshold we have no basis for.

**The honest downside:** it is *relative to this dataset*. A customer at $380 is "high value" and one at $366 is "standard", although they are almost identical. If asked, say so: the label is a practical split for analysis, not a business rule. Companies would replace it with their own threshold.

**Why "conversion" means this here:** the project treats conversion as turning a visitor into a customer who spends a lot. The earlier definition (repeat purchase) was dropped because 94% of customers already satisfy it, which made it impossible to measure anything.

---

## 3. Why there is no product selection in the live prediction

There are three separate reasons. The first one is the main one.

### Reason 1: it would be circular (data leakage)
The model predicts **total spend**. The product a customer buys **is part of that spend**:
- Average first purchase: Clothing $68, Home & Garden $217, **Electronics $300**.
- On average, the first purchase is already **49% of a customer's total spend**.

Telling the model "this customer bought Electronics" is almost telling it the answer. I tested it:

| Model inputs | Logistic Regression accuracy |
|---|---|
| Time on Site, Age, Browsing Events, Gender (**what we use**) | **75.3%** |
| The same + first product | 85.3% |

The extra 10 points are not real predictive skill. They come from the answer leaking into the question. An examiner who sees 85% with product as an input can fairly say "this is circular".

### Reason 2: it isn't known when you'd use the predictor
The point of the predictor is to flag promising customers **early**, from how they behave on the site and who they are. At that stage you do not yet know what they will buy. A tool that needs the purchase as an input can only tell you what you already know.

### Reason 3: product selection answers a different question
- **Products tab:** "Which product should we focus on, and how well does it retain customers?" This is a business-level question about *products*.
- **Predict tab:** "Is this *customer* likely to be high value?" This is a question about *people*.

Mixing them would blur two clean analyses. Products are analysed in their own tab, with their own retention numbers.

### If an examiner insists: "but shouldn't product matter?"
Good answer: *"It does, and the Chi-Square test confirms it (p = 0.0002). That's exactly why I analysed it separately. But using it as a model input would be leakage because the product's price is part of the target. The predictor uses only behaviour and profile, so it stays honest."*

**Browsing Interest vs Product:** the extended inputs include the category a customer browsed most. That is allowed: it is an *intention* signal available before purchase, and not part of the spend calculation. The product they *bought* is not.

### What could be added instead (if you want it)
- A **"what-if retention"** panel beside the predictor: pick a product and see its retention rate. This does not touch the model, so there is no leakage.
- Predicting a **different** target that does not include price (for example, "will return within 90 days") and then product *could* be an input. But I showed in testing that this target is only weakly predictable (+9 points).

---

## 4. The datasets, and how to add your own

| Dataset | Customers | Type | Inputs | Top product | Strongest signal | Accuracy (guessing = 50%) |
|---|---|---|---|---|---|---|
| E-Commerce Original | 50 | Your real project data | 4 | Electronics | Time on Site | 75.3% |
| Fashion & Lifestyle Store | 400 | Synthetic | 7 | Clothing | Time on Site | 74.2% |
| Electronics Marketplace | 600 | Synthetic | 7 | Electronics | Age | 69.0% |
| Grocery & Home Essentials | 800 | Synthetic | 7 | Grocery | Browsing Events | 72.7% |
| Local Boutique Pilot | 120 | Synthetic | 4 | Jewellery | Time on Site | 70.3% |

(Run `python experiments.py` to reproduce this table.)

**Important, be upfront about this: the four extra datasets are SYNTHETIC.** I generated them with a seeded script (`tools/generate_datasets.py`) that simulates customers and follows the same columns and the same messy formats as your original file. They are not real customer data. The dashboard labels them "Synthetic sample" on the start screen and in the header.

Why they exist: to show the pipeline works on datasets of different size, products and behaviour, and that the conclusions *change* with the data (different top product, different strongest signal, different retention). Each was built with a different "story" (for example, in Fashion, time on site drives value; in Grocery, browsing intensity and location do).

**For the viva:** present the **E-Commerce Original** results as your findings. Use the synthetic datasets only to demonstrate the tool's flexibility, and say they are simulated. Presenting them as real data would be misleading.

**Add your own dataset**
1. Put a CSV in the `datasets/` folder. It needs these columns: `Customer ID, Age, Gender, Time on Site, Purchase History, Browsing History` (and optionally `Location, Product Reviews`), in the same formats as the original.
2. It appears on the start screen automatically. For a nicer name and description, add an entry to `datasets/catalog.json`.
3. Or skip all that and use **Or upload a CSV** in the sidebar.

Rules the app applies automatically: at least 30 readable customers, unreadable purchase histories skipped, an Annual Income column is dropped if present, extended inputs switch on at 150+ customers.

---

## 5. Where everything lives

```
ecommerce-dashboard/
├── app.py                 The frontend only (what users see)
├── requirements.txt
├── experiments.py         python experiments.py   (summary across all datasets)
│                          python experiments.py <file.csv>   (full detail for one)
├── .streamlit/config.toml Dark theme
├── datasets/              The CSVs offered on the start screen
│   ├── catalog.json       Names and descriptions shown on the cards
│   ├── ecommerce_original.csv
│   └── (four synthetic sample datasets)
├── engine/                The brain (no UI code)
│   ├── config.py          Settings: inputs, target, windows, model list
│   ├── data.py            Parsing, retention, Chi-Square, input selection, preparation
│   ├── datasets.py        Finds the CSVs in /datasets
│   └── models.py          Training, validation, model selection
├── ui/
│   └── theme.py           Colours, cards, chart styling
├── tools/
│   └── generate_datasets.py   Creates the synthetic datasets (seeded, reproducible)
└── docs/
    ├── EXPLAINER.md       This file
    └── VIVA_PREP.md       Walkthrough script and examiner Q&A
```

Keep the folder structure intact (including the hidden `.streamlit` folder) when moving the project. Run it with `pip install -r requirements.txt` then `streamlit run app.py`.

---

## 6. Glossary

- **Baseline:** the score of a model that learns nothing (always guesses one class). Every real model must beat it.
- **Cross-validation:** testing a model several times on different slices of the data it was not trained on.
- **Hold-out set:** customers set aside and never used for training.
- **Overfitting:** memorising the training data so the score looks great on it but poor on new data.
- **Data leakage:** giving the model information that already contains the answer.
- **Precision:** of customers the model flags as high value, the share that truly are.
- **Recall:** of customers who truly are high value, the share the model finds.
- **ROC-AUC:** how well the model ranks high-value above standard customers (0.5 = random, 1.0 = perfect).
- **p-value:** the probability of seeing a pattern this strong if there were really no link. Below 0.05 = unlikely to be chance.
- **Cramér's V:** strength of a link between two categories (0 = none, 1 = perfect). Unlike p, it does not depend on how many customers there are.
- **Confidence interval (CI):** the range the true value probably lies in. Wide = uncertain.
- **Permutation importance:** shuffle one input; the bigger the accuracy drop, the more the model relies on it.
- **Retention (N-day):** share of a group of customers who bought again within N days of their first purchase.
