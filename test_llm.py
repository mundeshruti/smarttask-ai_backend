import ollama

response = ollama.chat(
    model="mistral:latest",
    messages=[
        {
            "role": "user",
            "content": "Explain RAG in simple language."
        }
    ]
)

print("\nAI Response:")
print(response.message.content)
