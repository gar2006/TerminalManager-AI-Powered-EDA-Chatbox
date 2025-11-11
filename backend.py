from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime
from sqlalchemy.orm import sessionmaker, declarative_base
import pandas as pd
import os
from datetime import datetime

# -----------------------
# Setup
# -----------------------
app = FastAPI(title="AI-Powered EDA Backend")
DATA_DIR = "backend/data"
os.makedirs(DATA_DIR, exist_ok=True)

# -----------------------
# Database setup
# -----------------------
Base = declarative_base()
engine = create_engine("sqlite:///backend/chat_history.db", echo=False)
SessionLocal = sessionmaker(bind=engine)

class Chat(Base):
    __tablename__ = "chats"
    id = Column(Integer, primary_key=True, index=True)
    dataset_name = Column(String)
    user_message = Column(Text)
    bot_response = Column(Text)
    timestamp = Column(DateTime, default=datetime.utcnow)

Base.metadata.create_all(bind=engine)

# -----------------------
# Endpoints
# -----------------------

@app.post("/upload/")
async def upload_dataset(file: UploadFile = File(...)):
    """
    Upload CSV / Excel / JSON dataset
    """
    try:
        file_path = os.path.join(DATA_DIR, file.filename)
        with open(file_path, "wb") as f:
            f.write(await file.read())

        ext = file.filename.split(".")[-1].lower()
        if ext == "csv":
            try:
                df = pd.read_csv(file_path, nrows=5)
            except UnicodeDecodeError:
                df = pd.read_csv(file_path, encoding='latin1', nrows=5)
        elif ext in ["xlsx", "xls", "xlsm"]:
            df = pd.read_excel(file_path, nrows=5)
        elif ext == "json":
            df = pd.read_json(file_path, lines=True)
        else:
            return JSONResponse(status_code=400, content={"error": "Unsupported file type!"})

        return {"filename": file.filename, "columns": df.columns.tolist()}

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/chat/")
def save_chat(dataset_name: str, user_message: str, bot_response: str):
    """
    Save a chat message to DB
    """
    if bot_response.strip() == user_message.strip():
        return JSONResponse(status_code=400, content={"error": "Bot response cannot be identical to user input."})

    session = SessionLocal()
    chat = Chat(
        dataset_name=dataset_name,
        user_message=user_message,
        bot_response=bot_response
    )
    session.add(chat)
    session.commit()
    session.close()
    return {"status": "success"}

@app.get("/chat/")
def get_chat(dataset_name: str):
    """
    Retrieve chat history for a dataset
    """
    session = SessionLocal()
    chats = session.query(Chat).filter(Chat.dataset_name == dataset_name).order_by(Chat.timestamp).all()
    session.close()
    return [
        {
            "dataset_name": c.dataset_name,
            "user_message": c.user_message,
            "bot_response": c.bot_response,
            "timestamp": c.timestamp.isoformat()
        }
        for c in chats
    ]

@app.get("/chat/latest/")
def get_latest_response(dataset_name: str):
    """
    Retrieve the latest bot response for a dataset
    """
    session = SessionLocal()
    chat = session.query(Chat).filter(Chat.dataset_name == dataset_name).order_by(Chat.timestamp.desc()).first()
    session.close()
    if chat:
        return {"bot_response": chat.bot_response}
    return {"bot_response": None}
