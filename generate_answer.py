
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")

# Load the AI model
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

# Get a question from the user
question = input("Ask a question: ")

# Convert the question into tokens
inputs = tokenizer(
    question,
    return_tensors="pt"
)

# Generate an answer
outputs = model.generate(
    **inputs,
    max_new_tokens=100
)

# Convert generated tokens into readable text
answer = tokenizer.decode(
    outputs[0],
    skip_special_tokens=True
)

# Display the answer
print("\nAI ANSWER:")
print(answer)
