"""A tiny retrieval-augmented question answering demo.

Step 1: split a text file into chunks (one paragraph each).
Step 2: find the chunks most similar to the question (TF-IDF + cosine similarity).
Step 3: put those chunks in a prompt and let a small LLM (flan-t5-small) answer.
"""
import argparse
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_NAME = "google/flan-t5-small"
DATA_FILE = Path(__file__).parent / "data" / "ml_notes.txt"


def load_chunks(path=DATA_FILE):
    """Each blank-line separated paragraph is one chunk."""
    text = Path(path).read_text(encoding="utf-8")
    return [p.strip() for p in text.split("\n\n") if p.strip()]


class Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(chunks)

    def top_k(self, question, k=2):
        scores = cosine_similarity(self.vectorizer.transform([question]), self.matrix)[0]
        best = scores.argsort()[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in best]


class Generator:
    def __init__(self, model_name=MODEL_NAME):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    def answer(self, question, context=None, max_new_tokens=80):
        if context:
            prompt = (
                "Answer the question using only the context.\n\n"
                f"Context: {context}\n\nQuestion: {question}"
            )
        else:
            prompt = f"Question: {question}"
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=4)
        return self.tokenizer.decode(output[0], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description="Ask a question about the ML notes.")
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=2, help="how many chunks to retrieve")
    parser.add_argument("--no-context", action="store_true", help="skip retrieval (baseline)")
    args = parser.parse_args()

    retriever = Retriever(load_chunks())
    generator = Generator()

    if args.no_context:
        print("Answer (no retrieval):", generator.answer(args.question))
        return

    hits = retriever.top_k(args.question, args.k)
    context = " ".join(chunk for chunk, _ in hits)
    print("Retrieved chunks:")
    for chunk, score in hits:
        print(f"  [{score:.2f}] {chunk[:80]}...")
    print("Answer:", generator.answer(args.question, context))


if __name__ == "__main__":
    main()
