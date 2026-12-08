import os
import fitz
import groq
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY", "")
client = Groq(api_key=api_key)

MODELS = [
    os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
]


def extract_text_from_pdf(uploaded_file):
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text


def score_resume(resume_text, job_description):
    prompt = f"""
You are an expert ATS (Applicant Tracking System) and HR recruiter.

Analyze the resume against the job description and give:

1. **ATS Score** (0-100): How well the resume matches the JD
2. **Matched Skills**: List skills found in both resume and JD
3. **Missing Skills**: Important skills in JD but missing from resume
4. **Strengths**: What is good about this resume
5. **Improvements**: Specific changes to improve the score
6. **Recruiter Impression**: One paragraph on first impression

Resume:
{resume_text}

Job Description:
{job_description}

Be specific, honest, and helpful for a fresher candidate.
"""
    last_err = None
    for model_name in MODELS:
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1500,
            )
            return response.choices[0].message.content or ""
        except groq.NotFoundError as exc:
            last_err = exc
            continue
    raise last_err


# --- UI ---
st.set_page_config(page_title="Resume Score Checker", page_icon="📄", layout="centered")
st.title("📄 Resume Score Checker Agent")
st.markdown("Upload your resume + paste a job description → Get your ATS score & feedback instantly!")
st.divider()

col1, col2 = st.columns(2)
with col1:
    uploaded_file = st.file_uploader("📎 Upload Your Resume (PDF)", type=["pdf"])
with col2:
    job_description = st.text_area(
        "📋 Paste Job Description Here",
        height=200,
        placeholder="Copy and paste the full job description...",
    )

st.divider()

if st.button("🚀 Analyze My Resume", use_container_width=True):
    if not uploaded_file:
        st.error("Please upload your resume PDF!")
    elif not job_description.strip():
        st.error("Please paste the job description!")
    else:
        with st.spinner("🤖 AI is analyzing your resume..."):
            resume_text = extract_text_from_pdf(uploaded_file)
            result = score_resume(resume_text, job_description)

        st.success("✅ Analysis Complete!")
        st.markdown("## 📊 Your Resume Report")
        st.markdown(result)
        st.divider()
        st.download_button(
            label="📥 Download Report",
            data=result,
            file_name="resume_score_report.txt",
            mime="text/plain",      
        )