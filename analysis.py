#!/usr/bin/env python3
"""
analysis.py
Run: python analysis.py
Produces cleaned CSV and output charts in outputs/
"""
import pandas as pd
import numpy as np
import os
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import re

sns.set(style="whitegrid")
ROOT = Path(__file__).resolve().parent
INPUT_CSV = ROOT / "student_feedback.csv"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

def clean_text(s):
    if pd.isna(s): return ""
    s = str(s).strip()
    s = re.sub(r'\s+', ' ', s)
    return s

def main():
    print("Loading", INPUT_CSV)
    df = pd.read_csv(INPUT_CSV)
    print("Initial shape:", df.shape)
    # standardize column names
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    # parse timestamp if present
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    # identify rating column candidates
    rating_col = None
    for c in ['rating', 'rate', 'score', 'satisfaction']:
        if c in df.columns:
            rating_col = c
            break
    if rating_col is None:
        # try to guess numeric 1-5 column
        for c in df.columns:
            if df[c].dropna().apply(lambda x: str(x).strip().isdigit()).all():
                vals = pd.to_numeric(df[c], errors='coerce')
                if vals.between(1,5).any():
                    rating_col = c
                    break
    if rating_col is None:
        raise ValueError("No rating column found. Please ensure a 1-5 rating column exists.")
    df['rating'] = pd.to_numeric(df[rating_col], errors='coerce')
    # comments column
    comments_col = None
    for c in ['comments','feedback','what_would_you_like_to_share','suggestions','what_to_improve']:
        if c in df.columns:
            comments_col = c
            break
    if comments_col is None:
        # fallback to any text-like column
        for c in df.columns:
            if df[c].dropna().apply(lambda x: isinstance(x,str)).any():
                comments_col = c
                break
    if comments_col is None:
        df['comments'] = ""
    else:
        df['comments'] = df[comments_col].astype(str).fillna('').apply(clean_text)

    # drop rows with no rating
    before = df.shape[0]
    df = df[df['rating'].notna()]
    after = df.shape[0]
    print(f"Dropped {before-after} rows with missing rating; remaining {after}")

    # keep ratings 1-5
    df = df[df['rating'].between(1,5)]
    print("After filtering rating range 1-5:", df.shape)

    # remove duplicates
    df = df.drop_duplicates()
    print("After dropping exact duplicates:", df.shape)

    # sentiment with VADER
    analyzer = SentimentIntensityAnalyzer()
    df['vader_compound'] = df['comments'].apply(lambda x: analyzer.polarity_scores(x)['compound'] if x else 0.0)
    df['vader_label'] = df['vader_compound'].apply(lambda s: 'positive' if s>=0.05 else ('negative' if s<=-0.05 else 'neutral'))

    # basic stats
    stats = df['rating'].describe().to_dict()
    print("Rating stats:", stats)
    # save cleaned csv
    out_csv = OUT_DIR / "student_feedback_clean.csv"
    df.to_csv(out_csv, index=False)
    print("Cleaned CSV saved to", out_csv)

    # Plot rating distribution
    plt.figure(figsize=(7,4))
    order = [1,2,3,4,5]
    sns.countplot(x='rating', data=df, order=order)
    plt.title('Rating counts (1-5)')
    plt.savefig(OUT_DIR / "rating_counts.png", bbox_inches='tight', dpi=150)
    plt.close()

    # Mean rating by group (if department exists)
    if 'department' in df.columns:
        grp = df.groupby('department')['rating'].agg(['count','mean']).sort_values('mean', ascending=False).reset_index()
        plt.figure(figsize=(8,4))
        sns.barplot(x='mean', y='department', data=grp, order=grp['department'])
        plt.xlabel('Mean rating')
        plt.title('Mean rating by department')
        plt.savefig(OUT_DIR / "mean_rating_by_department.png", bbox_inches='tight', dpi=150)
        plt.close()

    # Sentiment distribution
    plt.figure(figsize=(6,4))
    sns.countplot(x='vader_label', data=df, order=['positive','neutral','negative'])
    plt.title('Sentiment distribution (VADER)')
    plt.savefig(OUT_DIR / "sentiment_distribution.png", bbox_inches='tight', dpi=150)
    plt.close()

    # Sentiment vs Rating stacked bar
    ct = pd.crosstab(df['rating'], df['vader_label'], normalize='index')
    ax = ct.plot(kind='bar', stacked=True, figsize=(8,5))
    ax.set_ylabel('Proportion within rating')
    plt.title('Sentiment by Rating (proportion)')
    plt.tight_layout()
    plt.savefig(OUT_DIR / "sentiment_by_rating.png", dpi=150)
    plt.close()

    print("All plots saved in outputs/")

if __name__ == "__main__":
    main()
