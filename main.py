import os

os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")
import ollama

EM = "mxbai-embed-large:latest"
LM = "llama3.2"

# Each element in the VECTOR_DB will be a tuple (chunk, embedding)
# The embedding is a list of floats, for example: [0.1, 0.04, -0.34, 0.21, ...]
VECTOR_DB = []


def load_dataset() -> list[str]:
    with open("cat-facts.txt", "r") as file:
        dataset = file.readlines()

    print(f"Loaded {len(dataset)} entries")
    return dataset


def fillvdb(dataset: list[str]):  # fills vector database
    for chunk in dataset:
        embedding = ollama.embed(model=EM, input=chunk)["embeddings"][0]
        VECTOR_DB.append((chunk, embedding))


def cosine_similarity(
    a, b
):  # calculates the cosine similarity between two vectors 'a' and 'b'
    dot_product = sum([x * y for x, y in zip(a, b)])
    norm_a = sum([x**2 for x in a]) ** 0.5
    norm_b = sum([x**2 for x in b]) ** 0.5
    return dot_product / (norm_a * norm_b)


def retrieve(query, top_n=3):
    query_embedding = ollama.embed(model=EM, input=query)["embeddings"][0]
    # temporary list to store (chunk, similarity) pairs
    similarities = []
    for chunk, embedding in VECTOR_DB:
        similarity = cosine_similarity(query_embedding, embedding)
        similarities.append((chunk, similarity))

    # sort by similarity in descending order, because higher similarity means more relevant chunks
    similarities.sort(key=lambda x: x[1], reverse=True)

    # finally, return the top N most relevant chunks
    return similarities[:top_n]


def main():
    dataset = load_dataset()
    fillvdb(dataset)

    usr_prompt = input("Ask me a question: ")
    knowledges = retrieve(usr_prompt)

    print("Retrieved knowledge:")
    for chunk, similarity in knowledges:
        print(f" - (similarity: {similarity:.2f}) {chunk}")

    sys_prompt = f'''You are a helpful chatbot.
    Use only the following pieces of context to answer the question. Don't make up any new information:
    {'\n'.join([f' - {chunk}' for chunk, _ in knowledges])}
    '''

    stream = ollama.chat(
        model=LM,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": usr_prompt},
        ],
        stream=True,
    )

    # print the response from the chatbot in real-time
    print("Chatbot response:")
    for chunk in stream:
        print(chunk["message"]["content"], end="", flush=True)


if __name__ == "__main__":
    main()
