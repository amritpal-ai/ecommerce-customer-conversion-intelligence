# My First Model Scored 94%. It Had Learned Nothing.

*Building a customer conversion dashboard from 50 rows of messy e-commerce data, and what it taught me about trusting accuracy numbers.*

---

A few weeks ago I started a data analysis and visualisation project with a simple question for an online store: **which product should we focus on, and which customers are actually worth keeping?**

The dataset was small: 50 customer records. It looked straightforward until I opened it.

## The data was not tidy

Purchase history, browsing history and reviews were all stored as text that *looked* like JSON, but wasn't consistent. Some rows were proper lists. Some were Python-style dictionaries. Some were several dictionaries pasted next to each other with no brackets. Even the keys changed: `Category` in one row, `Product Category` in the next.

So the first job wasn't modelling. It was writing a parser that could turn that mess into **111 clean transactions**, each with a date, a product and a price. Roughly half the project was making the data trustworthy before asking it anything.

## Which product? And does it keep customers?

I picked **Electronics** as the focus product with a plain rule: it brings in the most revenue (49% of the total) and has the highest average order, about $276.

But revenue isn't the whole story. A product you sell once and never again is a weak foundation. So I measured **retention**: of the customers whose *first* purchase was Electronics, how many came back within 30, 60 or 90 days?

Half returned within 30 days, and 87.5% within 90. That is slightly below the store average of 92%, but only 16 customers started with Electronics, so the margin of error is wide. The honest summary is "worth watching", not "Electronics is bad at retention".

## The model that fooled me

Next, I wanted to predict valuable customers. My first idea was to define "converted" as a customer who buys more than once, then train a model to predict it.

It scored **94% accuracy**. I was thrilled for about ten minutes.

Then I checked how many customers were repeat buyers: **94% of them.** A "model" that simply answers *yes* every time would score exactly the same. My model had learned nothing; the target was just too easy.

That's the lesson I'd put on a poster: **an accuracy number means nothing until you compare it with a baseline that does no thinking.**

## Fixing the question

I tested three versions of the target against that baseline:

| Target | Guessing scores | Model scores | Verdict |
|---|---|---|---|
| Bought more than once | 94% | 92% | Useless |
| Came back within 30 days | 52% | 61% | Weak |
| **Spends above the median** | **50%** | **70%** | **Learnable** |

I settled on **"high-value customer" = total spend above the median ($373)**. It splits customers 25/25, so guessing scores 50%, and anything above that is real skill.

## Another trap: the answer hiding in the inputs

I was tempted to add "first product bought" as an input. Accuracy jumped from 75% to 85%. Brilliant, right?

No. The first purchase is, on average, **49% of a customer's total spend**, and total spend is exactly what I was predicting. The model wasn't getting smarter; I was handing it the answer. This is called *data leakage*, and I left the product out of the predictor on purpose. Browsing behaviour and basic profile only.

## What the numbers say

Five models, validated with repeated cross-validation, a hold-out set, and a check that no customer ID appears in both training and test data:

- **Logistic Regression: 75% accuracy** against 50% for guessing (ROC-AUC 0.82).
- One input does nearly all the work: **time on site**. Shuffle it and accuracy drops 23 points. Age, gender and browsing count add almost nothing.
- Statistical tests agree: time on site and age are linked to customer value; gender and browsing count are not.

The most accurate model on paper was K-Nearest Neighbours (78%), yet I selected Logistic Regression. The 2.7-point lead was smaller than the margin of error, so the models were statistically tied, and when models tie I pick the simplest. (The dashboard has a switch if you'd rather see the top scorer.)

## From notebook to product

Analysis in a notebook isn't something a store manager can use. I turned it into a **Streamlit dashboard**: a start screen where you choose a dataset, then tabs for Overview, Products, Insights, Model and a live Predict tool where you adjust a customer's profile and see their probability of being high-value.

To prove the method wasn't tuned to one dataset, I generated four extra *synthetic* datasets of different sizes and product mixes. The same code, same settings, different conclusions: a different top product, a different strongest signal. (They're simulated, and the app labels them that way.)

Fun footnote: one of those synthetic datasets had a bug in my own generator that made 15% of customers unreadable, and the dashboard faithfully reported them as "unknown, zero spend". A strange bar in a chart is how I found it. Charts are good at exposing your mistakes.

## What I'd be upfront about

- **50 customers is small.** Accuracy swings by ±12 points between validation folds. I'd call the model "clearly better than guessing", not "precisely 75%".
- **The median split is relative.** A customer at $380 is "high value" and one at $366 isn't.
- **Associations, not causes.** Time on site predicts value; it doesn't prove that keeping people on the site makes them spend more.
- **No tuning**, deliberately: on 50 rows it would only overfit the validation.

## The takeaways

1. **Always compare against a naive baseline.** It's the fastest way to catch a fake 94%.
2. **Watch for inputs that contain the answer.** A big accuracy jump should make you suspicious, not happy.
3. **Report uncertainty.** Confidence intervals and honest limits made the project stronger, not weaker.
4. **Simple models are often enough.** A plain logistic regression matched far fancier methods.

**Stack:** Python · pandas · NumPy · SciPy · scikit-learn · Plotly · Streamlit

---

*Next steps: more customers and a longer history, session-level signals like cart events and device, and predicting spend as a number rather than a yes/no.*
