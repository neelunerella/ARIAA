import os
from dotenv import load_dotenv
from groq import Groq

class GroqProvider:
    def __init__(self, model=None):
        load_dotenv()
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY was not found.")
        self.client = Groq(api_key=api_key)
        self.model = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

    def generate(self, messages, model="openai/gpt-oss-20b", temperature=0.6, max_completion_tokens=500):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens
        )
        content = response.choices[0].message.content
        if content:
            return content
        else:
            raise RuntimeError("No content returned from Groq API.")