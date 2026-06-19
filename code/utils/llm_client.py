import os
import time
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

_use_secondary = False

def get_groq_client():
    return OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.environ["GROQ_API_KEY"]
    )

def chat_complete(messages, max_tokens=1000, model="llama-3.3-70b-versatile"):
    client = get_groq_client()
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"  [LLM error: {e}]")
        raise e

def get_client():
    c = get_groq_client()
    return c, c