
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
model = os.getenv("JUDGE_MODEL")

if not api_key:
    raise RuntimeError("GROQ_API_KEY missing from .env")

if not model:
    raise RuntimeError("JUDGE_MODEL missing from .env")

client = Groq(api_key=api_key)

print(f"Using Groq model: {model}")

response = client.chat.completions.with_raw_response.create(
    model=model,
    messages=[{"role": "user", "content": "Hi"}],
    max_tokens=5,
)

headers = response.headers

print("\n========== GROQ RATE LIMITS ==========")

keys = [
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-reset-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-tokens",
]

for key in keys:
    print(f"{key}: {headers.get(key, 'Not available')}")

result = response.parse()

print("\n========== TOKEN USAGE ==========")
print("Prompt tokens:", result.usage.prompt_tokens)
print("Completion tokens:", result.usage.completion_tokens)
print("Total tokens:", result.usage.total_tokens)
