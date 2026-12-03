# Simple RAG Q&A with a Small LLM

A beginner-level project that shows how **retrieval-augmented generation (RAG)** works, end to end, in about 60 lines of Python. It answers machine learning questions from a short set of notes using a small open LLM (`google/flan-t5-small`) that runs on a laptop CPU. No API key needed.

![Demo output](assets/demo.svg)

## How it works

```
question ──► TF-IDF retriever ──► top-2 note chunks ──► prompt ──► flan-t5-small ──► answer
```

1. **Chunk**: `data/ml_notes.txt` is split into paragraphs.
2. **Retrieve**: TF-IDF vectors and cosine similarity pick the chunks closest to the question.
3. **Generate**: the chunks go into the prompt, and the LLM answers using only that context.

## Quick start

```bash
git clone https://github.com/SathishKumar2425/simple-rag-qa-flan-t5.git
cd simple-rag-qa-flan-t5
pip install -r requirements.txt

python rag.py "What is data leakage and how do you fix it?"
python rag.py "How do I avoid overfitting?" --no-context   # baseline without retrieval
python run_demo.py                                         # regenerates results.md
```

The first run downloads the model (about 300 MB).

## Results

Five questions, answered with and without retrieval (full table in [results.md](results.md)):

| Question | Without retrieval | With retrieval |
|---|---|---|
| What is data leakage and how do you fix it? | Data leakage is a type of data leakage. | data leakage happens when information from outside the training set is used to build the model |
| What does it mean when training loss falls but validation loss rises? | training loss falls but validation loss rises | Overfitting |
| Why is mean squared error a poor loss for classification? | a poor loss for classification | its gradients are small when the model is confidently wrong |

Without retrieval the model repeats the question or invents text (for "How do I avoid overfitting?" it said "Wearing a t-shirt..."). With retrieval it gives answers grounded in the notes.

## Limitations

- `flan-t5-small` is tiny. Answers are short, and it sometimes copies a phrase instead of explaining.
- TF-IDF matches words, not meaning. A question that uses different words than the notes can retrieve the wrong chunk.
- The knowledge base is 8 short paragraphs. This is a learning demo, not a production system.
- Results come from 5 hand-picked questions, not a benchmark.

## Ideas for next steps

- Swap TF-IDF for sentence embeddings (`sentence-transformers`).
- Try a larger model such as `flan-t5-base`, or an API model.
- Add a small evaluation set and measure retrieval hit rate.

## Project structure

```
├── rag.py            # retriever, generator, command-line interface
├── run_demo.py       # runs the demo questions and writes results.md
├── data/ml_notes.txt # the knowledge base
├── results.md        # saved demo output
├── STUDY_NOTES.md    # interview questions about this code
└── requirements.txt
```

## License

MIT
