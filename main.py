from llama_cpp import Llama

MODEL_PATH = "F:/Llama-3.2-3B-Instruct-UD-Q4_K_XL.gguf"

llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=4096,
    n_threads=8,
    verbose=False,
)

# This is our shared conversation state
messages = [
    {
        "role": "system",
        "content": (
            "You are a helpful local chatbot. "
            "Keep answers short by default, but add detail if I ask."
        ),
    }
]

print("Local CPU chatbot")
print("Type 'exit' to quit")
print()

while True:
    user_input = input("You: ").strip()

    if user_input.lower() in {"exit", "quit"}:
        print("Bot: Bye, talk soon")
        break

    # Add the user message to the chat history
    messages.append({"role": "user", "content": user_input})

    # Ask the model for the next assistant message
    response = llm.create_chat_completion(
        messages=messages,
        max_tokens=256,
        temperature=0.7,
    )

    assistant_message = response["choices"][0]["message"]["content"].strip()

    print(f"\nBot:\n{assistant_message}\n")

    # Add the assistant reply back into the history
    messages.append({"role": "assistant", "content": assistant_message})