
import os
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY was not found.")

client = Groq(api_key=api_key)

response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {
            "role": "system",
            "content": (
                "You are ARIAA, an intelligent personal "
                "assistant focused on reasoning and planning."
            )
        },
        {
            "role": "user",
            "content": "Introduce yourself and explain what you can do."
        }
    ],
    temperature=0.6,
    max_completion_tokens=500
)

print("ARIAA:")
print(response.choices[0].message.content)
