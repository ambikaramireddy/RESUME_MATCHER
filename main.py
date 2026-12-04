
from fastapi import FastAPI, HTTPException
import pickle
import re
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(
    title="Resume Matcher API",
    description="Resume matching and career chatbot API",
    version="1.0"
)

# =========================
# LOAD MODELS
# =========================

BASE_DIR = Path(__file__).resolve().parent

try:
    with open(BASE_DIR / "model.pkl", "rb") as f:
        model = pickle.load(f)

    with open(BASE_DIR / "vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    with open(BASE_DIR / "label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)

except FileNotFoundError as e:
    raise RuntimeError(f"Required model file missing: {e}")

# =========================
# CLEAN TEXT
# =========================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

# =========================
# SKILL SUGGESTIONS
# =========================

skill_suggestions = {
    "python": "Learn Python and add at least 2 projects",
    "machine": "Study Machine Learning algorithms",
    "learning": "Practice ML models using sklearn",
    "nlp": "Build NLP projects like chatbots or sentiment analysis",
    "sql": "Learn SQL and database queries",
    "deep": "Understand Deep Learning (CNN, RNN)",
    "data": "Work on data analysis projects using Pandas",
    "analysis": "Improve data analysis and visualization skills",
    "excel": "Learn Excel basics and data handling",
    "communication": "Improve communication and soft skills"
}

# =========================
# HEALTH CHECK
# =========================

@app.get("/")
def home():
    return {"message": "Resume Matcher API is running"}

# =========================
# RESUME MATCHING
# =========================

@app.post("/match")
def match(resume: str, job: str):

    if not resume.strip() or not job.strip():
        raise HTTPException(
            status_code=400,
            detail="Resume and job description cannot be empty"
        )

    resume_clean = clean_text(resume)
    job_clean = clean_text(job)

    vec = vectorizer.transform([resume_clean, job_clean])

    score = cosine_similarity(vec[0], vec[1])[0][0]

    resume_words = set(resume_clean.split())
    job_words = set(job_clean.split())

    missing_words = job_words - resume_words

    suggestions = []

    for word in sorted(missing_words):
        if word in skill_suggestions:
            suggestions.append(skill_suggestions[word])

    suggestions = list(dict.fromkeys(suggestions))[:5]

    if not suggestions:
        suggestions = [
            "Your resume looks good! Try adding more relevant projects."
        ]

    return {
        "similarity": float(score),
        "suggestions": suggestions
    }

# =========================
# RESUME CATEGORY PREDICTION
# =========================

@app.post("/predict")
def predict(resume: str):

    if not resume.strip():
        raise HTTPException(
            status_code=400,
            detail="Resume cannot be empty"
        )

    resume_clean = clean_text(resume)

    vec = vectorizer.transform([resume_clean])

    pred = model.predict(vec)

    category = label_encoder.inverse_transform(pred)

    return {
        "category": str(category[0])
    }

# =========================
# SMART CHATBOT
# =========================

questions = [
    "hello",
    "what skills needed for data science",
    "how to improve resume",
    "how to get job",
    "what projects should i do",
    "bye"
]

answers = [
    "Hi! I can help you improve your resume and match jobs.",
    "You need Python, Machine Learning, NLP, SQL, and Data Analysis.",
    "Add relevant projects, technical skills, and achievements to your resume.",
    "Practice coding, build projects, and apply regularly.",
    "Build projects like Resume Matcher, Chatbot, and ML models.",
    "Good luck! Keep learning."
]

q_vec = vectorizer.transform(questions)

@app.post("/chat")
def chat(query: str):

    if not query.strip():
        raise HTTPException(
            status_code=400,
            detail="Please enter a question"
        )

    query_clean = clean_text(query)

    user_vec = vectorizer.transform([query_clean])

    sim = cosine_similarity(user_vec, q_vec)

    idx = sim.argmax()

    return {
        "response": answers[idx]
    }
