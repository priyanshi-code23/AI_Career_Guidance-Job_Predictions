import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import fitz  
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.ensemble import RandomForestRegressor

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="AI Career Guidance Platform",
    layout="wide"
)

# =====================================
# DATABASE SETUP
# =====================================

conn = sqlite3.connect("users.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    skills TEXT,
    recommended_job TEXT,
    salary_prediction REAL
)
""")

conn.commit()

# =====================================
# LOAD DATASET
# =====================================

jobs_df = pd.read_csv("jobs/postings.csv")

if jobs_df.empty:
    st.error("Dataset is empty")
    st.stop()
    
st.write(jobs_df.head())
st.write(jobs_df.shape)
st.write(jobs_df.columns) 

# =====================================
# CHECK COLUMNS
# =====================================

st.sidebar.title("Dataset Columns")
st.sidebar.write(jobs_df.columns)

# =====================================
# REQUIRED COLUMNS
# =====================================

JOB_TITLE_COL = "title"
JOB_DESC_COL = "description"

# =====================================
# CLEAN DATA
# =====================================

jobs_df = jobs_df.dropna()

jobs_df[JOB_TITLE_COL] = jobs_df[JOB_TITLE_COL].astype(str)
jobs_df[JOB_DESC_COL] = jobs_df[JOB_DESC_COL].astype(str)

# =====================================
# SKILLS LIST
# =====================================

skill_keywords = [
    "python",
    "sql",
    "machine learning",
    "deep learning",
    "tensorflow",
    "nlp",
    "pandas",
    "numpy",
    "powerbi",
    "excel",
    "java",
    "spring",
    "api",
    "docker",
    "aws",
    "flask",
    "django",
    "react",
    "nodejs",
    "mongodb",
    "tableau",
    "statistics",
    "data analysis",
    "computer vision",
    "html",
    "css",
    "javascript"
]

# =====================================
# PDF TEXT EXTRACTION
# USING PYMUPDF INSTEAD OF PYPDF2
# =====================================

def extract_text_from_pdf(pdf_file):

    text = ""

    pdf_document = fitz.open(
        stream=pdf_file.read(),
        filetype="pdf"
    )

    for page in pdf_document:
        text += page.get_text()

    return text

# =====================================
# SKILL EXTRACTION
# WITHOUT SPACY
# =====================================

def extract_skills(text):

    text = text.lower()

    found_skills = []

    for skill in skill_keywords:

        pattern = r"\b" + re.escape(skill.lower()) + r"\b"

        if re.search(pattern, text):
            found_skills.append(skill)

    return list(set(found_skills))

# =====================================
# JOB MATCHING
# USING TFIDF INSTEAD OF
# SENTENCE TRANSFORMERS
# =====================================

def match_jobs(resume_text):

    documents = jobs_df[JOB_DESC_COL].tolist()

    documents.append(resume_text)

    vectorizer = TfidfVectorizer(stop_words='english')

    tfidf_matrix = vectorizer.fit_transform(documents)

    resume_vector = tfidf_matrix[-1]

    job_vectors = tfidf_matrix[:-1]

    similarity_scores = cosine_similarity(
        resume_vector,
        job_vectors
    )[0]

    jobs_df["match_score"] = similarity_scores

    sorted_jobs = jobs_df.sort_values(
        by="match_score",
        ascending=False
    )

    return sorted_jobs

# =====================================
# SKILL GAP ANALYSIS
# =====================================

def skill_gap(user_skills, job_description):

    job_description = job_description.lower()

    missing = []

    for skill in skill_keywords:

        if (
            skill in job_description
            and skill not in user_skills
        ):
            missing.append(skill)

    return list(set(missing))

# =====================================
# SALARY PREDICTION MODEL
# =====================================

def train_salary_model():

    sample_data = {
        "skills_count": [1, 2, 3, 4, 5, 6, 7],
        "salary": [
            300000,
            500000,
            700000,
            900000,
            1200000,
            1500000,
            1800000
        ]
    }

    df = pd.DataFrame(sample_data)

    X = df[["skills_count"]]

    y = df["salary"]

    rf_model = RandomForestRegressor()

    rf_model.fit(X, y)

    return rf_model

salary_model = train_salary_model()

# =====================================
# CAREER RECOMMENDATION
# =====================================

def recommend_career(skills):

    skills = [skill.lower() for skill in skills]

    if (
        "deep learning" in skills
        or "nlp" in skills
        or "machine learning" in skills
    ):
        return "AI / ML Engineer"

    elif (
        "sql" in skills
        and "powerbi" in skills
    ):
        return "Data Analyst"

    elif (
        "react" in skills
        or "javascript" in skills
    ):
        return "Frontend Developer"

    elif (
        "java" in skills
        or "spring" in skills
    ):
        return "Backend Developer"

    elif (
        "aws" in skills
        or "docker" in skills
    ):
        return "Cloud / DevOps Engineer"

    else:
        return "Software Engineer"

# =====================================
# STREAMLIT UI
# =====================================

st.title("AI Career Guidance & Job Matching Platform")

st.write(
    "Upload your resume and let AI analyze your career opportunities."
)

# =====================================
# FILE UPLOAD
# =====================================

uploaded_file = st.file_uploader(
    "Upload Resume PDF",
    type=["pdf"]
)

# =====================================
# MAIN EXECUTION
# =====================================

if uploaded_file is not None:

    # ==============================
    # EXTRACT RESUME TEXT
    # ==============================

    resume_text = extract_text_from_pdf(uploaded_file)

    st.subheader("Resume Text")

    st.write(resume_text[:2000])

    # ==============================
    # EXTRACT SKILLS
    # ==============================

    user_skills = extract_skills(resume_text)

    st.subheader("Extracted Skills")

    st.write(user_skills)

    # ==============================
    # CAREER RECOMMENDATION
    # ==============================

    career = recommend_career(user_skills)

    st.subheader("Recommended Career")

    st.success(career)

    # ==============================
    # JOB MATCHING
    # ==============================

    st.subheader("Top Job Matches")

    matched_jobs = match_jobs(resume_text)

    top_jobs = matched_jobs.head(5)

    for index, row in top_jobs.iterrows():

        st.write("-----------------------------------")

        st.write(
            f"Job Title: {row[JOB_TITLE_COL]}"
        )

        st.write(
            f"Match Score: {round(row['match_score'] * 100, 2)}%"
        )

        missing_skills = skill_gap(
            user_skills,
            row[JOB_DESC_COL]
        )

        st.write(
            f"Missing Skills: {missing_skills}"
        )

    # ==============================
    # SALARY PREDICTION
    # ==============================

    skills_count = len(user_skills)

    predicted_salary = salary_model.predict(
        [[skills_count]]
    )[0]

    st.subheader("Predicted Salary")

    st.success(
        f"₹ {int(predicted_salary):,}"
    )

    # ==============================
    # SAVE TO DATABASE
    # ==============================

    cursor.execute("""
    INSERT INTO users (
        skills,
        recommended_job,
        salary_prediction
    )
    VALUES (?, ?, ?)
    """, (
        ", ".join(user_skills),
        career,
        float(predicted_salary)
    ))

    conn.commit()

    # ==============================
    # INTERVIEW QUESTIONS
    # ==============================

    st.subheader("AI Interview Questions")

    if "python" in user_skills:
        st.write("• Explain Python decorators.")

    if "sql" in user_skills:
        st.write("• Difference between INNER JOIN and LEFT JOIN?")

    if "machine learning" in user_skills:
        st.write("• Explain overfitting and underfitting.")

    if "deep learning" in user_skills:
        st.write("• Difference between CNN and RNN?")

    if "nlp" in user_skills:
        st.write("• What are transformers in NLP?")

    if "react" in user_skills:
        st.write("• Explain React hooks.")

    if "aws" in user_skills:
        st.write("• What is EC2 in AWS?")

    # ==============================
    # FINAL MESSAGE
    # ==============================

    st.success("AI Analysis Completed Successfully ✅")