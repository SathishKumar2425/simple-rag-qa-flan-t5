# Demo results

Model: `google/flan-t5-small` (CPU). Retrieval: TF-IDF, top 2 chunks.

| # | Question | Without retrieval | With retrieval |
|---|----------|-------------------|----------------|
| 1 | What is data leakage and how do you fix it? | Data leakage is a type of data leakage. | data leakage happens when information from outside the training set is used to build the model |
| 2 | What does it mean when training loss falls but validation loss rises? | training loss falls but validation loss rises | Overfitting |
| 3 | Why is mean squared error a poor loss for classification? | a poor loss for classification | its gradients are small when the model is confidently wrong |
| 4 | What is retrieval-augmented generation? | retrieval-augmented generation | gives a language model extra text at question time |
| 5 | When should the test set be used? | when the test set is used | once at the end |
