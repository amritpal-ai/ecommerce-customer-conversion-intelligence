# Viva Question Bank: Customer Conversion Intelligence

Answers are written to be **said out loud**: short, honest, with the number ready.
All numbers are from the **original 50-customer dataset** unless stated. The dashboard shows live figures; quote what is on screen.

**How to use this:** read the cheat-sheet, then Section 1 (the questions you will almost certainly get), then skim the rest by topic.

---

## Cheat-sheet: numbers to know cold

| Item | Value |
|---|---|
| Customers / unique IDs / transactions | 50 / 13 / 111 |
| Purchase period | Jan 2022 to Feb 2023 |
| Total revenue | $20,732.59 |
| High-value threshold (median spend) | $373.15 (25 high / 25 standard) |
| Focus product | Electronics: 49.3% of revenue, avg order $276.31 |
| Retention (30 / 60 / 90 days) | All products 48% / 74% / 92% |
| Electronics retention | 50% / 62.5% / 87.5% (n = 16, 90-day 95% CI 64% to 97%) |
| Clothing / Home & Garden 90-day | 92.9% (n = 14) / 95.0% (n = 20) |
| Chi-Square: first product vs value | χ² = 17.49, p = 0.0002, V = 0.59 |
| Chi-Square: gender vs value | χ² = 5.13, p = 0.077, V = 0.32 (2 of 6 cells expected < 5) |
| Model accuracy (cross-validated) | KNN 78.0% · **Logistic Regression 75.3% ± 12.0 (selected)** · Random Forest 74.0% · Gradient Boosting 67.3% · Decision Tree 67.3% · baseline 50% |
| Logistic Regression detail | train 85% · hold-out 70% (10 customers) · group-aware CV 76.5% · ROC-AUC 0.82 · precision 77.7% · recall 73.3% |
| Confusion matrix (out-of-fold) | 20 correct standard · 5 false high · 8 missed high · 17 correct high |
| Most important input | Time on Site: shuffling it drops accuracy by 0.227 (23 points); others about 0 |
| Leakage test | Adding first product lifts accuracy 75.3% to 85.3% (so it is excluded) |

---

## 1. The questions you will almost certainly get

**1. Why is Logistic Regression selected when another model shows higher accuracy?**
> "Because the difference is inside the margin of error, so the models are statistically tied. I used the one-standard-error rule: among tied models, pick the simplest. On the original data, KNN scores 78.0% and Logistic Regression 75.3%, but the standard error is 3.2 points, so the 2.7-point gap is noise. Logistic Regression is easier to explain, less likely to overfit 50 rows, and gives smooth probabilities for the predictor. The dashboard also has a **Model choice** switch, so I can show 'Highest accuracy' if you want to see that model instead."

Extra backing: on the Fashion dataset, Gradient Boosting leads by 0.6 points against a ±1.0 margin, and it overfits more (training 82% vs 76%).

**2. What is your accuracy, and is it good?**
> "75% cross-validated, against 50% for guessing. That is 25 points better than chance. With only 50 customers the uncertainty is large (±12 points between folds), so I would say the model is clearly better than guessing but I would not claim a precise figure."

**3. What is a high-value customer?**
> "A customer whose total spend is above the median of all customers, which is $373.15. The top 25 of 50 customers. It is a relative definition chosen so the two groups are balanced."

**4. Why did you change the target from repeat purchase?**
> "94% of customers are repeat buyers, so a model that always answers 'yes' scores 94% without learning anything. I tested three targets: repeat purchase (94% baseline, useless), repurchase within 30 days (weak, +9 points over guessing), and high-value (balanced, +20 points). I chose the one where a model can clearly beat guessing."

**5. What is p, and what is Cramér's V?**
> "p answers 'could this be luck?'. Below 0.05 means unlikely to be luck. Cramér's V answers 'how strong is the link?', from 0 (none) to 1 (perfect). I report both: p tells you whether to believe it, V tells you whether it matters."

**6. Why isn't product an input to the live predictor?**
> "Because the product is part of what defines the target. The first purchase is on average 49% of a customer's total spend. When I tested adding it, accuracy jumped from 75% to 85%, but that is leakage, not skill. Product is analysed separately in the Products tab."

**7. What are the limitations?**
> "Small sample: 50 customers from 13 IDs. The target is a median split, relative to this dataset. No hyper-parameter tuning, on purpose. Results are associations, not causation. And retention cohorts are small, so differences between products are indicative."

**8. Which product should the business focus on, and why?**
> "Electronics: it brings 49.3% of revenue and has the highest average order, $276. Its 90-day retention is 87.5%, slightly below the 92% average, but with cohorts of 14 to 20 the confidence intervals overlap, so I call that indicative. The implication is that Electronics earns the most but may need stronger follow-up."

---

## 2. Project overview and motivation

**9. What problem does the project solve?**
Helping an online retailer decide which product to focus on, how well that product keeps customers coming back, and which behaviours signal a high-value customer, with a live predictor to score a new customer.

**10. Who is the user?**
A marketing or product analyst who wants evidence for where to put retention effort, without reading code.

**11. What does "conversion" mean in your project?**
Turning a visitor into a high-value customer (spend above the median). It is a redefinition of the classic "visitor buys" conversion, because the dataset only contains customers who bought.

**12. What is the end-to-end flow?**
Pick a dataset → parse the messy history columns → build customer features → define the target → product retention → statistical tests → train and validate five models → select one → show results and a live predictor.

**13. Why a dashboard instead of a report?**
Decision-makers can switch product, retention window and dataset and see the answer immediately, and the predictor lets them test "what if" customers.

---

## 3. Dataset and data preparation

**14. Describe your dataset.**
50 customer records with Age, Gender, Location, Time on Site, and three text columns: Purchase History, Browsing History, Product Reviews. After parsing there are 111 individual purchases across three categories (Electronics, Clothing, Home & Garden).

**15. What was messy about it?**
The history columns hold JSON-like text in three different layouts (a JSON list, a Python-style dictionary, and several dictionaries pasted side by side without brackets), with two different key names for category and date. I wrote a parser that handles all of them.

**16. What did you do about missing data?**
Ten of 50 reviews state no star rating. Review rating is therefore not used in the model. Numeric inputs are median-imputed inside the model pipeline, so imputation only learns from training rows.

**17. Why was Annual Income removed?**
It was a requirement from the team. It also did not meaningfully improve accuracy when I tested it, and it changed for the same Customer ID across rows, so it was unreliable. It is dropped on load, even from uploaded files.

**18. Customer IDs repeat (13 IDs for 50 rows). Is that a problem?**
Possibly, because rows from the same ID could land in both training and test. So I also validated with a group-aware split where an ID never appears in both: accuracy was 76.5%, similar to the normal 75.3%, so repeated IDs are not inflating the result.

**19. Why not use Location?**
There are 16 cities for 50 customers, about 3 each, which is too sparse to learn from. For larger datasets (150+ customers) Location is included, with rare cities pooled together.

**20. What happens to rows that can't be parsed?**
They are skipped and the header says how many. They are never silently counted as "zero spend". (In the original dataset, none are skipped.)

**21. Is 50 rows enough?**
It is enough to explore and to show the method, not to make strong claims. A rough rule is about 10 observations per input; with 4 inputs the model is on the edge of that, which is why I use a simple model and report the uncertainty.

---

## 4. Target and problem definition

**22. Why a median split? Isn't it arbitrary?**
It is a practical choice: it balances the classes, so accuracy is meaningful (guessing scores 50%), and it avoids inventing a business threshold. The downside is real: a customer at $380 is "high" and one at $366 is "standard". A company would replace it with its own threshold.

**23. Why classification and not regression on spend?**
Classification gives interpretable outputs (a probability of being high-value), matches the "conversion" framing, and is easier to evaluate against a baseline. Regression would use more information; it is listed as future work.

**24. Isn't splitting a continuous variable throwing information away?**
Yes. That is a known cost of dichotomising. I accept it for interpretability, and state it as a limitation.

**25. Did you choose the target after looking at results? Is that cheating?**
I compared three candidate targets and chose by evidence. That is a researcher decision I disclose openly; the comparison table is in `experiments.py`. The fair criticism is that choosing among targets adds some optimism, which is another reason to treat the accuracy as indicative.

---

## 5. Product selection and retention

**26. How did you select the focus product?**
By an explicit rule: highest revenue. Electronics wins with 49.3% of revenue and the highest average order value. Any product can be selected in the dashboard.

**27. How is retention defined?**
Among customers whose first purchase was product X, the percentage who bought again within N days (30, 60, 90). Customers with a single purchase count as not retained.

**28. Why measure by first product rather than any purchase of the product?**
It gives each customer exactly one cohort and a fair starting point. Measuring "any purchase" would mix people at different stages and bias retention downwards for last purchases.

**29. Why not "bought the same product again"?**
Almost no one buys the same category twice in this data, so it would be about 0% for every product and tell us nothing.

**30. What does the confidence interval on retention mean?**
Electronics 90-day retention is 87.5%, 95% CI 64% to 97%. Because only 16 customers started with Electronics, the true value could plausibly be anywhere in that range. I use the Wilson interval, which behaves well for small samples.

**31. Is Electronics retention really lower than the others?**
Slightly (87.5% vs 92% overall), but the intervals overlap, so it is not statistically conclusive.

**32. Are there time-window problems (censoring)?**
Yes: retention assumes each customer's history is fully observed. A customer who bought just before the data ended has less time to return. I state this as a limitation.

---

## 6. Statistical analysis

**33. What is a Chi-Square test of independence?**
It compares the observed counts in a table (for example product × high/standard value) with the counts expected if the two had no link. A large difference gives a large χ² and a small p-value.

**34. What are its assumptions?**
Independent observations, and expected counts of at least 5 in most cells. First product passes (0 of 6 cells below 5). Gender has 2 of 6 below 5, so its p-value is flagged as indicative.

**35. Your first-product test is significant. Is that surprising?**
Not entirely. The first purchase is part of total spend and Electronics is expensive, so some link is built in. The test shows how strong it is (V = 0.59 on the original data); it is not used as a model input for that reason.

**36. Gender gives p = 0.077 but V = 0.32. How is that possible?**
V measures strength, p measures evidence, and evidence depends on sample size. With 50 customers a moderate effect can miss p < 0.05. It is a lack of evidence, not proof of no link.

**37. What is Cramér's V and how is it calculated?**
V = √(χ² ÷ (n × (k − 1))), where k is the smaller of the table's rows or columns. It divides out sample size, so it can be compared across tests. 0 = no link, 1 = perfect.

**38. Why Mann-Whitney U for numeric inputs?**
Time on Site and spend are skewed, and Mann-Whitney does not assume a normal distribution. It compares whether high-value customers tend to have larger values.

**39. What is the rank-biserial effect size?**
A 0 to 1 score (with a direction) for how completely two groups separate. 0.72 for Time on Site means high-value customers have clearly larger values.

**40. Why Holm-adjusted p-values?**
Testing several inputs at once raises the chance of a false positive. Holm's correction controls that, so an input is only significant if it still passes after adjustment.

**41. How do the statistics relate to the model?**
The tests show which inputs are linked to value (Time on Site and Age are significant; Gender and Browsing Events are not). The model's permutation importance agrees that Time on Site is strongest. The tests show the link; the model shows predictive power.

**42. Age is significant in the test but unimportant to the model. Why?**
The test looks at Age alone. Older customers also tend to spend longer on the site, so once the model knows Time on Site, Age adds almost nothing. Tests are one input at a time; importance is what each input adds on top of the others.

**43. Correlation vs causation?**
Everything here is association. Time on Site predicts value; I cannot say that making people stay longer would make them spend more.

---

## 7. Machine learning: models and choices

**44. Which models did you use, and why those five?**
Logistic Regression (linear, interpretable), Decision Tree (rules), Random Forest and Gradient Boosting (ensembles for non-linear patterns), and K-Nearest Neighbours (distance-based). They cover different families, plus a majority-class baseline that every model must beat.

**45. What are the hyper-parameters?**
Logistic Regression: balanced class weights, default L2 regularisation. Decision Tree: depth 3, min 3 per leaf. Random Forest: 150 trees, depth 4, min 3 per leaf. Gradient Boosting: 100 trees, learning rate 0.05, depth 2. KNN: k = 7. All deliberately conservative.

**46. Why didn't you tune hyper-parameters?**
Tuning on 50 customers would overfit the validation folds and make the reported accuracy optimistic. Fixed, conservative settings are more honest at this size. With more data I would use nested cross-validation.

**47. Explain the one-standard-error rule.**
Find the best model by cross-validated accuracy, compute its standard error (SD ÷ √number of folds; here 12.2 ÷ √15 = 3.2 points). Any model within that distance of the best is statistically tied. Among the tied models, choose the simplest.

**48. Can I override it?**
Yes. The Model choice switch in the sidebar offers "Highest accuracy". The Model tab marks the highest scorer in teal and the selected model in blue so the difference is visible.

**49. How does Logistic Regression work?**
It combines the inputs as a weighted sum, passes that through a sigmoid to get a probability between 0 and 1, and flags high-value when the probability exceeds 0.5. Weights are learned by maximising likelihood, with an L2 penalty to keep them small.

**50. Why scale the features?**
Logistic Regression and KNN are sensitive to scale (Time on Site is in hundreds, Age in tens). Standardising puts them on equal footing. Trees do not need it, but it does no harm.

**51. Why median imputation and one-hot encoding?**
Median is robust to outliers. One-hot turns Gender into separate 0/1 columns so the model does not read false order into categories. Both happen inside the pipeline.

**52. What does class_weight="balanced" do?**
Weights classes inversely to their frequency. Here the classes are already 25/25, so it is a safeguard rather than a necessity.

**53. Why not deep learning or XGBoost?**
50 rows is far too few for deep learning, and complex models would overfit. Simple models are the right tool at this size.

**54. Why a pipeline?**
So preprocessing is learned only from each training fold. Fitting the scaler or imputer on all data first would leak test-set information.

---

## 8. Validation, accuracy and overfitting

**55. How did you validate the models?**
Three ways: repeated stratified 5-fold cross-validation (3 repeats = 15 fits per model), an 80/20 hold-out (40 train / 10 test), and a group-aware split so a Customer ID is never in both train and test.

**56. Why cross-validation rather than a single train/test split?**
With 50 customers, one split has only 10 test customers, so one customer changes accuracy by 10 points. Cross-validation averages many splits and shows the spread.

**57. Why stratified and repeated?**
Stratified keeps the 50/50 class mix in every fold. Repeating with different shuffles reduces dependence on one lucky or unlucky split.

**58. What does "75.3% ± 12.0" mean?**
Mean accuracy across 15 test folds, with a standard deviation of 12 points between folds. Each fold has only 10 customers, so fold scores swing a lot.

**59. Is the model significantly better than guessing?**
Yes. A rough 95% interval for 75% accuracy on 50 customers is about 63% to 87% (standard error ≈ 6 points), and the lowest end is still well above 50%.

**60. Is the model overfitting?**
Training accuracy is 85% versus 75% cross-validated. A 10-point gap is modest. For comparison, Gradient Boosting trains to 95% but cross-validates at 67%, which is heavy overfitting. That is one reason it is not selected on the original data.

**61. Why is hold-out accuracy (70%) lower than CV (75%)?**
The hold-out is only 10 customers, so it is very noisy: each customer is worth 10 points. It is shown for transparency; cross-validation is the reliable figure.

**62. Why accuracy and not F1 or AUC as the main metric?**
The classes are balanced by construction (25/25), so accuracy is meaningful and easy to read. I also report precision, recall, F1 and ROC-AUC.

**63. What is ROC-AUC?**
The probability that the model ranks a random high-value customer above a random standard one. 0.5 = chance, 1.0 = perfect. Ours is 0.82.

**64. Precision vs recall: which matters more here?**
It depends on the campaign. If outreach to a flagged customer is expensive, precision matters (77.7%). If missing a valuable customer is costly, recall matters (73.3%).

**65. Read your confusion matrix.**
Of 25 standard customers, 20 are correctly identified and 5 are wrongly flagged high. Of 25 high-value customers, 17 are found and 8 are missed. Total correct: 37 of 50.

**66. Did you use the test set to choose the model?**
No. Selection is by cross-validation only. The hold-out set is never used to pick a model.

---

## 9. Interpretation of results

**67. What drives the prediction?**
Time on Site. Shuffling it drops accuracy by about 23 points. Age, Gender and Browsing Events contribute about nothing once Time on Site is known.

**68. How does permutation importance work?**
Shuffle one input on unseen data and measure how much accuracy falls. A large fall means the model depends on it. It shows reliance, not causation.

**69. So are the other inputs useless?**
For this dataset, yes: the model is essentially driven by one input. I say that plainly rather than pretending all four matter.

**70. What would you recommend to the business?**
Use engagement (time on site) as an early signal for high-value prospects, and design follow-up campaigns for products whose customers return more slowly, such as Electronics.

---

## 10. Dashboard and engineering

**71. What technologies did you use?**
Python, pandas and NumPy for data, SciPy for statistics, scikit-learn for modelling, Plotly for charts, and Streamlit for the interface.

**72. Why Streamlit?**
It turns a Python analysis into an interactive web app without a separate front end, which suits a data project.

**73. How is the code organised?**
`app.py` is the interface only. `engine/` holds data preparation, statistics and models, with no UI code. `ui/` holds styling. `datasets/` holds the CSVs, and `docs/` the explanations. This separation lets me test the engine without the UI.

**74. How do you keep it fast?**
Heavy work (training and validation) is cached per dataset, so switching tabs or datasets is instant after the first load.

**75. How does the live predictor work?**
The final model is refit on all customers. The slider values go through the same preprocessing and the model returns a probability; above 50% is "likely high-value".

**76. Why is the predictor's probability not 100% sure?**
It is an estimate from a small dataset. It supports a decision; it does not replace judgement.

**77. How would you deploy it?**
Push to GitHub and deploy on Streamlit Community Cloud with `requirements.txt`. For production I would add authentication, monitoring and retraining on fresh data.

**78. What happens if a user uploads a different CSV?**
The app checks for required columns and at least 30 readable customers, and shows a clear message if not. Annual Income is dropped if present.

---

## 11. Multiple datasets

**79. Why five datasets?**
To show the same code, settings and selection rule work on data of different size, products and behaviour, and that conclusions change with the data.

**80. Are the extra datasets real?**
No. Four are synthetic, generated by `tools/generate_datasets.py` with the same structure as the original. The dashboard labels them "Synthetic sample". My findings come from the original dataset.

**81. Why do larger datasets use 7 inputs and the original 4?**
Extra inputs (Active Browsing Days, Location, Browsing Interest) switch on only at 150+ customers, to avoid overfitting. It is automatic.

**82. How do you know the method is not tuned to one dataset?**
Identical code and settings run on all five, and the selected model and strongest signal differ by dataset (`python experiments.py` shows them side by side).

---

## 12. Limitations, ethics and fairness

**83. Is using Gender (or Age) in a model acceptable?**
For a university project exploring the data, yes, and the model barely uses them (importance about 0). In a real business decision, using protected attributes can be discriminatory or illegal, so I would remove them. Annual Income was also removed as sensitive.

**84. Privacy?**
The dataset contains customer-level data. In a real deployment I would anonymise IDs and restrict access. The extra datasets are synthetic, so they contain no real people.

**85. Could the model be biased?**
With 50 customers, small subgroups (for example Gender "Other", 6 customers) are too small to check for fairness reliably. That is a limitation.

**86. What are the biggest threats to validity?**
Small sample, repeated Customer IDs, a median-split target, and associations that are not causal. I mitigate them with cross-validation, group-aware validation, confidence intervals, and honest reporting.

**87. What would you do with more data?**
Collect more customers and a longer history, add session-level features (cart events, device, traffic source), predict spend as a number, and tune hyper-parameters with nested cross-validation.

---

## 13. Curveball and trap questions

**88. "Your accuracy has a standard deviation of 12. How can you claim 75%?"**
> "I report 75% as the average and 12 points as the honest spread. The point is that even the low end is well above the 50% baseline. I would not claim a precise figure at this sample size."

**89. "You tried several things and kept what worked."**
> "I compared targets and models, and I disclose both. To limit optimism I used cross-validation, a hold-out set, group-aware validation, and a simple selection rule. The comparison is reproducible with `python experiments.py`."

**90. "Why not just choose the best-scoring model?"**
> "Because a 1 to 3 point lead is within noise, and a simpler model is more reliable. If you prefer, the Model choice switch uses the highest score, and I can show both."

**91. "Isn't it circular to test product against value and also call it the focus product?"**
> "Focus product is chosen by revenue, a business rule. The Chi-Square test only checks whether the first product is associated with customer value. The link is partly built in, which I state, and that is why product is not a model input."

**92. "Where is the proof the model generalises?"**
> "Cross-validation and a group-aware split give similar accuracy (75.3% and 76.5%), and the same pipeline works on four other datasets. It is not proof of real-world performance, which needs new data."

**93. "What if I told you time on site is recorded after purchase?"**
> "Then it would be a leakage risk. I would confirm when it is recorded. If it is only known after the purchase, it cannot be used to predict early, and I would replace it with a pre-purchase signal."

**94. "What is the single most important thing you learned?"**
> "That a high accuracy can be meaningless. My first target scored 94% by always answering 'yes'. Always compare against a baseline, and watch for inputs that already contain the answer."

---

## If you don't know an answer

- Say what you *do* know and where you would look it up: "I haven't tested that. My expectation is X because Y, and I would check it by Z."
- Never invent a number. Point at the dashboard: "Let me show you on the screen."
- It is fine to say "that is a limitation of my sample size". Examiners reward honesty about limits more than confident guesses.
