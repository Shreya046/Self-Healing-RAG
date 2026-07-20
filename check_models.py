import os
from google import genai

# This will automatically pick up your GEMINI_API_KEY environment variable
client = genai.Client()

print("--- Models Available for My Key ---")
for model in client.models.list():
    print(model.name)