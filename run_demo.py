"""Run a few questions with and without retrieval and save the results to results.md."""
from rag import Generator, Retriever, load_chunks

QUESTIONS = [
    "What is data leakage and how do you fix it?",
    "What does it mean when training loss falls but validation loss rises?",
    "Why is mean squared error a poor loss for classification?",
    "What is retrieval-augmented generation?",
    "When should the test set be used?",
]

retriever = Retriever(load_chunks())
generator = Generator()

lines = [
    "# Demo results\n",
    "Model: `google/flan-t5-small` (CPU). Retrieval: TF-IDF, top 2 chunks.\n",
    "| # | Question | Without retrieval | With retrieval |",
    "|---|----------|-------------------|----------------|",
]
for i, q in enumerate(QUESTIONS, 1):
    plain = generator.answer(q)
    hits = retriever.top_k(q, 2)
    rag = generator.answer(q, " ".join(c for c, _ in hits))
    print(i, q, "\n  plain:", plain, "\n  rag:  ", rag, flush=True)
    lines.append(f"| {i} | {q} | {plain} | {rag} |")

open("results.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
