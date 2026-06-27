

import numpy as np
import pandas as pd
import random
from datetime import datetime, timedelta

# ── Reproducibility ──────────────────────────────────────────────────────────
random.seed(42)
np.random.seed(42)

N = 5000  # number of records

# ── Reference lists ──────────────────────────────────────────────────────────
CATEGORIES    = ["Electronics", "Clothing", "Footwear", "Home & Kitchen",
                 "Books", "Beauty", "Toys", "Sports"]
BRANDS        = ["Samsung", "Nike", "Puma", "Apple", "Lenovo",
                 "L'Oreal", "IKEA", "Prestige", "Penguin", "Hamleys"]
GENDERS       = ["Male", "Female", "Other"]
PAYMENT_METHODS = ["Credit Card", "Debit Card", "UPI", "Net Banking", "COD"]
SIZES         = ["XS", "S", "M", "L", "XL", "XXL", "N/A"]
SEASONS       = ["Summer", "Winter", "Monsoon", "Autumn"]

# ── Negative, neutral and positive review templates ──────────────────────────
NEGATIVE_REVIEWS = [
    "The product stopped working after just two days, very disappointed.",
    "Terrible quality, not at all as described. Waste of money.",
    "Delivery was extremely late and the item arrived damaged.",
    "Totally useless product. I will be returning this immediately.",
    "Very poor build quality. Broke within a week of use.",
    "Color and size were completely wrong. Not happy at all.",
    "The product looks nothing like the pictures online. Very misleading.",
    "Customer service was unhelpful when I tried to complain.",
    "Cheaply made and overpriced. Absolute rubbish.",
    "Returned this product. It smelled bad and had visible defects.",
]

NEUTRAL_REVIEWS = [
    "Product is okay. Nothing extraordinary but gets the job done.",
    "Average quality for the price. Expected a bit more.",
    "Delivery was on time. Product is decent.",
    "Not bad, not great. It meets basic expectations.",
    "Packaging was fine. Product is just about acceptable.",
    "It works as described but doesn't wow me.",
    "Decent product but I've seen better in this price range.",
    "Reasonable quality. Would consider alternatives next time.",
    "Product is functional but the design could be better.",
    "Average experience overall. Neither good nor bad.",
]

POSITIVE_REVIEWS = [
    "Amazing product! Exceeded all my expectations.",
    "Excellent quality and very fast delivery. Highly recommend!",
    "Absolutely love it. Will definitely buy again.",
    "Best purchase I've made this year. Great value for money.",
    "Superb build quality and perfect packaging. Five stars!",
    "Very happy with this product. Works exactly as promised.",
    "Outstanding quality. The product is durable and well-designed.",
    "Great product at a fair price. Totally worth it.",
    "Delivery was prompt and the item is fantastic. No complaints!",
    "Brilliant! This product has made my life so much easier.",
]


def assign_sentiment(review: str) -> str:
    """Tag sentiment based on the review pool each line was drawn from."""
    if review in NEGATIVE_REVIEWS:
        return "Negative"
    elif review in POSITIVE_REVIEWS:
        return "Positive"
    return "Neutral"


def generate_return_label(row: dict) -> int:
    """
    Derive a realistic return label using business-logic probabilities.
    Higher probability of return when:
      - Negative sentiment
      - Long delivery time
      - Many previous returns
      - High discount (impulse buy)
      - Category is Clothing / Footwear (sizing issues)
    """
    prob = 0.15  # base return probability

    if row["Review_Sentiment"] == "Negative":
        prob += 0.40
    elif row["Review_Sentiment"] == "Neutral":
        prob += 0.10

    if row["Delivery_Time_Days"] > 7:
        prob += 0.15
    if row["Previous_Returns"] >= 3:
        prob += 0.20
    if row["Discount_Percent"] > 40:
        prob += 0.08
    if row["Category"] in ["Clothing", "Footwear"]:
        prob += 0.10
    if row["Customer_Rating"] <= 2:
        prob += 0.15
    if row["Festival_Sale"] == 1:
        prob += 0.05
    if row["Payment_Method"] == "COD":
        prob += 0.08

    prob = min(prob, 0.95)
    return int(np.random.random() < prob)


# ── Build records ─────────────────────────────────────────────────────────────
records = []
for i in range(N):
    category     = random.choice(CATEGORIES)
    sentiment_bucket = np.random.choice(["Negative", "Neutral", "Positive"],
                                        p=[0.30, 0.35, 0.35])
    if sentiment_bucket == "Negative":
        review = random.choice(NEGATIVE_REVIEWS)
    elif sentiment_bucket == "Positive":
        review = random.choice(POSITIVE_REVIEWS)
    else:
        review = random.choice(NEUTRAL_REVIEWS)

    row = {
        "Customer_ID":        f"CUST{1000 + i}",
        "Order_ID":           f"ORD{100000 + i}",
        "Age":                int(np.random.normal(32, 10)),
        "Gender":             random.choice(GENDERS),
        "Category":           category,
        "Brand":              random.choice(BRANDS),
        "Price":              round(np.random.uniform(199, 9999), 2),
        "Discount_Percent":   int(np.random.choice(
                                  [0, 5, 10, 20, 30, 40, 50, 60, 70],
                                  p=[0.10, 0.10, 0.15, 0.20, 0.15, 0.10, 0.10, 0.05, 0.05])),
        "Delivery_Time_Days": int(np.random.choice(range(1, 16),
                                  p=[0.05,0.10,0.15,0.15,0.15,0.10,0.08,0.05,
                                     0.04,0.03,0.03,0.02,0.02,0.02,0.01])),
        "Previous_Returns":   int(np.random.choice([0,1,2,3,4,5],
                                  p=[0.45, 0.25, 0.15, 0.08, 0.04, 0.03])),
        "Customer_Rating":    int(np.random.choice([1, 2, 3, 4, 5],
                                  p=[0.10, 0.15, 0.20, 0.30, 0.25])),
        "Review_Text":        review,
        "Review_Sentiment":   assign_sentiment(review),
        "Seller_Rating":      round(np.random.uniform(2.5, 5.0), 1),
        "Payment_Method":     random.choice(PAYMENT_METHODS),
        "Product_Size":       random.choice(SIZES) if category in ["Clothing","Footwear"] else "N/A",
        "Season":             random.choice(SEASONS),
        "Festival_Sale":      int(np.random.choice([0, 1], p=[0.65, 0.35])),
    }

    # Introduce ~5% missing values in non-critical columns
    for col in ["Seller_Rating", "Customer_Rating", "Discount_Percent"]:
        if np.random.random() < 0.05:
            row[col] = np.nan

    row["Return_Label"] = generate_return_label(row)
    records.append(row)

df = pd.DataFrame(records)

# Clip age to realistic bounds
df["Age"] = df["Age"].clip(18, 70)

df.to_csv("data/return_risk_data.csv", index=False)
print(f"Dataset saved → data/return_risk_data.csv  |  Shape: {df.shape}")
print(f"Return rate: {df['Return_Label'].mean():.2%}")
