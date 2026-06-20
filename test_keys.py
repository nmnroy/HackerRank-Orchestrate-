from dotenv import load_dotenv
import os

print("Starting...")

load_dotenv()

print("Loaded dotenv")

gemini_key = os.getenv("GEMINI_API_KEY")
groq_key = os.getenv("GROQ_API_KEY")

print("Gemini Key Found:", gemini_key is not None)
print("Groq Key Found:", groq_key is not None)

if gemini_key:
    print("Gemini:", gemini_key[:10] + "...")

if groq_key:
    print("Groq:", groq_key[:10] + "...")