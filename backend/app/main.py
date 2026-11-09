from fastapi import FastAPI
from sqlalchemy import text
from app.database import engine

app = FastAPI(
    title = 'MIMIC-IV Agentic AI API',
    version='1.0.0'
)

@app.get('/')
def home():
    return{
        'message': 'MIMIC-IV Agentic AI Backend'
    }
@app.get('/health')
def health():
    with engine.connect() as connection:
        connection.execute(text('SELECT 1'))

    return{
        'status': 'ok',
        'database' : 'connected'
    }