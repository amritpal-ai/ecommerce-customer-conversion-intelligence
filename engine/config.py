"""Central configuration. Change project-wide settings here."""

RANDOM_STATE = 42
CURRENCY = "$"  # dataset prices carry no currency code; change here if needed

# Columns deliberately removed from the dataset (team feedback).
REMOVED_COLUMNS = ["Annual Income"]

REQUIRED_COLUMNS = [
    "Customer ID", "Age", "Gender", "Time on Site",
    "Purchase History", "Browsing History",
]

# Target: a customer is "high value" when total spend is above the dataset median.
TARGET_COL = "High_Value_Customer"
TARGET_LABELS = {0: "Standard value", 1: "High value"}

# Model inputs. Only behaviour and profile: nothing derived from purchases
# (that would leak the answer) and no Annual Income.
CORE_NUMERIC = ["Time on Site", "Age", "Browsing_Event_Count"]
CORE_CATEGORICAL = ["Gender"]

# Extra inputs, enabled automatically when a dataset is large enough to support them.
EXTENDED_NUMERIC = ["Browsing_Active_Days"]
EXTENDED_CATEGORICAL = ["Location", "Browsing_Interest"]
EXTENDED_MIN_ROWS = 150
RARE_CATEGORY_MIN_COUNT = 5  # rarer categories are pooled into "other" inside the model

FEATURE_DISPLAY = {
    "Time on Site": "Time on Site",
    "Age": "Age",
    "Browsing_Event_Count": "Browsing Events",
    "Browsing_Active_Days": "Active Browsing Days",
    "Gender": "Gender",
    "Location": "Location",
    "Browsing_Interest": "Browsing Interest",
}

# Inputs shown as whole-number sliders in the live predictor.
INTEGER_FEATURES = {"Age", "Browsing_Event_Count", "Browsing_Active_Days"}

DATASETS_DIR = "datasets"

RETENTION_WINDOWS = (30, 60, 90)

CV_SPLITS = 5
CV_REPEATS = 3
BASELINE_NAME = "Majority-class baseline"

# Simplest -> most complex; used by the one-standard-error selection rule.
SIMPLICITY_ORDER = [
    "Logistic Regression", "Decision Tree", "K-Nearest Neighbours",
    "Random Forest", "Gradient Boosting",
]

MODEL_NOTES = {
    "Logistic Regression": "Linear, interpretable benchmark",
    "Decision Tree": "Rule-based, easy to explain (depth ≤ 3)",
    "Random Forest": "Ensemble of 150 shallow trees",
    "Gradient Boosting": "Sequential boosting of small trees",
    "K-Nearest Neighbours": "Distance-based, k = 7",
    BASELINE_NAME: "Always predicts one class; the bar to beat",
}
