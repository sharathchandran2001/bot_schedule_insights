import pandas as pd
from fastapi import FastAPI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
import re

app = FastAPI()

# 1. Load your Static CSV
df = pd.read_csv("scheduling_data.csv")

# 2. Simple ML Intent Trainer (Internal Training Feed)
# This teaches the model the "type" of question being asked.
training_queries = [
    ("When is bot 2 running?", "get_time"),
    ("what is the schedule for bot 5?", "get_time"),
    ("when does bot 10 run on sunday?", "get_time_day"),
    ("show me sunday schedules", "get_day_all")
]
X, y = zip(*training_queries)
vectorizer = TfidfVectorizer()
clf = SVC(probability=True)
clf.fit(vectorizer.fit_transform(X), y)

def extract_slots(query):
    """Extracts bot ID and Day from text using Regex (Slot Filling)"""
    bot_id = re.search(r'bot (\d+)', query.lower())
    day = re.search(r'(monday|tuesday|wednesday|thursday|friday|saturday|sunday)', query.lower())
    return {
        "bot_id": int(bot_id.group(1)) if bot_id else None,
        "day": day.group(1).capitalize() if day else None
    }

@app.get("/ask")
def query_schedule(q: str):
    # ML Step: Predict Intent
    intent = clf.predict(vectorizer.transform([q]))[0]
    slots = extract_slots(q)
    
    # Logic Step: Filter the CSV based on ML findings
    result = df.copy()
    if slots["bot_id"]:
        result = result[result['Bot_ID'] == slots["bot_id"]]
    if slots["day"]:
        result = result[result['Day_of_Week'] == slots["day"]]
    
    if result.empty:
        return {"answer": "No schedules found for that criteria."}
    
    # Format the answer in plain English
    row = result.iloc[0]
    answer = f"bot {row['Bot_ID']} is scheduled on {row['Day_of_Week']} at {row['Start_Time']} on {row['Server_ID']}."
    return {"intent": intent, "answer": answer}