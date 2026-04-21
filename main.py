from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import re, math

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    vader = SentimentIntensityAnalyzer()
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False

app = FastAPI(
    title="Sentiment Analysis API",
    description="Backend for SentimentAI Dashboard",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class AnalyzeRequest(BaseModel):
    text: str

POS_WORDS = {
    "love","great","awesome","excellent","amazing","wonderful","fantastic",
    "perfect","good","best","happy","joy","pleased","beautiful","brilliant",
    "outstanding","superb","terrific","delightful","enjoy","nice","fun",
    "helpful","positive","success","laugh","smile","excited","incredible",
    "fabulous","impressive","exceptional","glorious","thankful","grateful",
    "proud","confident","energetic","optimistic","cheerful","friendly",
    "kind","warm","caring","creative","innovative","efficient","reliable",
    "elegant","clean","clear","easy","fast","powerful","smart","clever","fresh"
}
NEG_WORDS = {
    "hate","terrible","awful","horrible","bad","worst","poor","dreadful",
    "disgusting","pathetic","ugly","evil","painful","angry","sad",
    "disappointed","miserable","frustrating","annoying","boring","fail",
    "broken","wrong","stupid","useless","waste","nasty","dull","corrupt",
    "disappointing","inferior","inadequate","depressed","anxious","scared",
    "worried","stressed","exhausted","tired","sick","furious","rage",
    "hopeless","helpless","lonely","isolated","confused","overwhelmed",
    "bitter","resentful","jealous","guilty","ashamed","embarrassed",
    "horrified","terrified","devastated","heartbroken","betrayed","rejected"
}
TOXIC_WORDS = {"damn","hell","idiot","moron","loser","trash","garbage","worthless","dumb","crap","jerk"}
SARCASM_PATTERNS = [
    r"yeah right",r"oh great",r"just what i needed",r"sure sure",
    r"totally not",r"as if",r"what a surprise",r"how wonderful.{0,5}!",
    r"oh wow",r"thanks a lot.{0,5}!",r"oh really",r"wow thanks"
]
STOP_WORDS = {
    "the","a","an","is","it","this","that","and","or","but","in","on",
    "at","to","for","of","with","as","by","i","you","he","she","we",
    "they","my","your","his","her","was","are","be","been","have","has",
    "had","do","does","did","will","would","could","should","just","very",
    "really","so","quite","more","most","some","all","any","each","every"
}
TOPIC_RULES = {
    "Technology": r"tech|phone|app|software|code|computer|ai|robot|digital|internet|data|cyber",
    "Food":        r"food|eat|restaurant|delicious|taste|cook|recipe|meal|drink|coffee|lunch|dinner",
    "Sports":      r"sport|game|team|win|lose|player|match|score|goal|football|cricket|basketball",
    "Politics":    r"politic|government|vote|election|president|policy|minister|party|parliament",
    "Entertainment": r"movie|film|show|watch|netflix|cinema|music|song|concert|album|actor",
    "Health":      r"health|doctor|medicine|hospital|sick|covid|virus|vaccine|fitness|gym|workout",
    "Education":   r"school|college|university|study|exam|student|teacher|course|degree|learn",
    "Finance":     r"money|bank|invest|stock|market|price|economy|budget|salary|profit|loss",
}

def clamp(v):
    return max(0, min(100, int(v)))

def analyze_text(text):
    lower = text.lower()
    words = [w for w in re.split(r"\W+", lower) if w]

    if VADER_AVAILABLE:
        scores = vader.polarity_scores(text)
        compound = round(scores["compound"], 3)
        pos_raw = scores["pos"]
        neg_raw = scores["neg"]
    else:
        pos_count = sum(1 for w in words if w in POS_WORDS)
        neg_count = sum(1 for w in words if w in NEG_WORDS)
        if re.search(r"\b(not|no|never|isn't|aren't|wasn't|don't|doesn't|didn't)\b", text, re.I):
            pos_count, neg_count = int(neg_count * 0.7), int(pos_count * 0.7)
        total = pos_count + neg_count or 1
        compound = round((pos_count - neg_count) / (total + math.sqrt(total)), 3)
        pos_raw = pos_count / max(len(words), 1)
        neg_raw = neg_count / max(len(words), 1)

    if compound >= 0.05:
        sentiment = "positive"
        confidence = min(95, int(50 + abs(compound) * 50))
    elif compound <= -0.05:
        sentiment = "negative"
        confidence = min(95, int(50 + abs(compound) * 50))
    else:
        sentiment = "neutral"
        confidence = int(45 + abs(compound) * 20)

    exc = text.count("!") + text.count("?")
    if sentiment == "positive":
        emotions = dict(joy=clamp(40+abs(compound)*55+exc*3), anger=clamp(3+neg_raw*10),
                        fear=clamp(5+neg_raw*8), sadness=clamp(3+neg_raw*8),
                        surprise=clamp(10+exc*8), disgust=clamp(2+neg_raw*6))
    elif sentiment == "negative":
        emotions = dict(joy=clamp(5+pos_raw*10), anger=clamp(25+abs(compound)*60),
                        fear=clamp(15+abs(compound)*35), sadness=clamp(20+abs(compound)*50),
                        surprise=clamp(8+exc*6), disgust=clamp(15+abs(compound)*40))
    else:
        emotions = dict(joy=clamp(15+exc*4), anger=8, fear=10, sadness=10,
                        surprise=clamp(12+exc*5), disgust=5)

    sentiment_words = [w for w in words if w in POS_WORDS or w in NEG_WORDS]
    other_words = [w for w in words if len(w) > 3 and w not in STOP_WORDS and w not in sentiment_words]
    keywords = list(dict.fromkeys(sentiment_words[:4] + other_words[:3]))[:6]

    topics = [t for t, pat in TOPIC_RULES.items() if re.search(pat, lower)]
    if not topics:
        topics = ["General"]

    toxic_hits = sum(1 for w in words if w in TOXIC_WORDS)
    toxicity = "high" if toxic_hits >= 2 else "medium" if toxic_hits == 1 else "low"
    sarcasm = any(re.search(p, lower) for p in SARCASM_PATTERNS)

    summary = (
        f"This text expresses {sentiment} sentiment with {confidence}% confidence "
        f"(compound: {compound:+.3f}). Main topics: {', '.join(topics)}."
        + (" Possible sarcasm detected." if sarcasm else "")
        + (f" Toxicity level: {toxicity}." if toxicity != "low" else "")
    )

    return {
        "sentiment": sentiment,
        "confidence": confidence,
        "compound": compound,
        "emotions": emotions,
        "keywords": keywords,
        "topics": topics,
        "toxicity": toxicity,
        "sarcasm": sarcasm,
        "language": "English",
        "summary": summary,
    }

@app.get("/")
def root():
    return {"name": "Sentiment Analysis API", "version": "1.0.0", "docs": "/docs", "endpoint": "POST /analyze"}

@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="'text' field cannot be empty.")
    if len(text) > 5000:
        raise HTTPException(status_code=400, detail="Text too long. Maximum 5000 characters.")
    return analyze_text(text)

@app.get("/health")
def health():
    return {"status": "ok", "vader_available": VADER_AVAILABLE}
