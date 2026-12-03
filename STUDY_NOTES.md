# Study notes: questions you should be able to answer

Answer these aloud in your own words. Short answers are fine.

**1. What is RAG and why use it?**
It retrieves relevant text first and gives it to the LLM with the question. The answer stays grounded in known documents, and you can update knowledge by editing the documents instead of retraining.

**2. Walk me through `rag.py`.**
`load_chunks` splits the notes into paragraphs. `Retriever` builds TF-IDF vectors and returns the top-k chunks by cosine similarity. `Generator` builds a prompt with the chunks and calls flan-t5-small. `main` wires them together.

**3. What is TF-IDF?**
Term frequency times inverse document frequency. Words that are common in one chunk but rare across all chunks get high weight. Stop words like "the" get little weight.

**4. Why cosine similarity?**
It compares the direction of two vectors, not their length, so a long chunk is not favoured over a short one just for having more words.

**5. What are the weaknesses of TF-IDF retrieval?**
It matches exact words only. "Car" and "automobile" look unrelated. Embeddings fix this by capturing meaning.

**6. Why does the model without retrieval give bad answers?**
flan-t5-small is tiny and has little knowledge. Without context it guesses, repeats the question, or makes things up (hallucination).

**7. What is flan-t5-small, and what is a seq2seq model?**
An encoder-decoder transformer from Google, instruction-tuned on many tasks. The encoder reads the prompt, the decoder writes the answer one token at a time. It has about 77M parameters.

**8. What does `num_beams=4` do?**
Beam search keeps the 4 most likely partial answers at each step instead of only 1 (greedy). It usually gives steadier output but is slower.

**9. Why `truncation=True, max_length=512`?**
The model has a limited input size. Longer prompts are cut, so retrieving too many chunks can drop information.

**10. How would you evaluate this system properly?**
Build a set of questions with known answers and source chunks. Measure retrieval hit rate (is the right chunk in the top-k?) and answer quality (exact match, or a human or LLM judge). Evaluate retrieval and generation separately.

**11. What would you change for production?**
Embeddings plus a vector store, chunking with overlap, a stronger model, source citations in answers, and tests on a real evaluation set.

**12. How is this different from fine-tuning?**
Fine-tuning changes the model weights. RAG leaves the model unchanged and changes the input. RAG is cheaper to update and shows its sources.
