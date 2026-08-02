import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key or api_key == "your_groq_api_key_here":
    print("ERROR: Add your Groq API key to .env file first")
    exit(1)

llm = ChatGroq(model="llama-3.1-8b-instant", groq_api_key=api_key)
response = llm.invoke("Say hello in one sentence.")
print("Response:", response.content)
print("\nGroq API is working!")
