import streamlit as st
import PyPDF2
import google.generativeai as genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

st.set_page_config(
    page_title="AI Resume Analyzer Pro",
    page_icon="🚀",
    layout="wide"
)

st.title("🚀 AI Resume Analyzer Pro")
st.markdown("Upload your resume and compare it against any Job Description.")

def extract_text(pdf_file):
    text = ""
    pdf_reader = PyPDF2.PdfReader(pdf_file)

    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text

    return text

uploaded_file = st.file_uploader(
    "Upload Resume (PDF)",
    type=["pdf"]
)

job_description = st.text_area(
    "Paste Job Description",
    height=250
)

if uploaded_file and job_description and api_key:

    resume_text = extract_text(uploaded_file)

    docs = [resume_text, job_description]

    vectorizer = TfidfVectorizer(stop_words="english")

    matrix = vectorizer.fit_transform(docs)

    score = cosine_similarity(
        matrix[0:1],
        matrix[1:2]
    )[0][0]

    st.subheader("ATS Match Score")

    st.progress(float(score))

    st.success(
        f"Match Score: {round(score*100,2)}%"
    )

    genai.configure(api_key=api_key)

    model = genai.GenerativeModel(
        "gemini-2.5-flash"
    )

    prompt = f"""
    Analyze this resume.

    Resume:
    {resume_text}

    Job Description:
    {job_description}

    Give:
    1. Resume Summary
    2. Strengths
    3. Weaknesses
    4. Missing Skills
    5. ATS Suggestions
    6. Interview Questions
    """

    with st.spinner("Analyzing Resume..."):

        response = model.generate_content(prompt)

    st.subheader("AI Analysis")

    st.write(response.text)