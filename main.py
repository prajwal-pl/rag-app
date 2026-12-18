from dotenv import load_dotenv
from fastapi import FastAPI
from routers.route import router

load_dotenv()

app = FastAPI()

app.include_router(router)
