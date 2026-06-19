Retrieval-Augmented Generation: Fundamentals

Retrieval-Augmented Generation (RAG) combines a retrieval system with a generative language model. Instead of relying purely on the parameters of a model to "know" an answer, the system first retrieves relevant passages from an external knowledge source, then conditions the model's generation on that retrieved context. This separates two concerns that fine-tuning conflates: factual recall and language ability.

A standard RAG pipeline has four stages:


Ingestion: documents are split into chunks (typically 200-800 tokens) with some overlap to avoid splitting ideas across boundaries.
Indexing: each chunk is converted into a vector representation (an embedding) and stored in a vector index or vector database.
Retrieval: at query time, the user's question is embedded with the same model, and the top-k most similar chunks are retrieved using a similarity metric (cosine similarity, dot product, or approximate nearest neighbor search).
Generation: the retrieved chunks are inserted into the prompt as context, and the language model generates an answer grounded in that context.


RAG is preferred over fine-tuning when knowledge changes frequently, when answers must be traceable to a source (for compliance or trust), or when the knowledge base is too large to memorize efficiently inside model weights. Fine-tuning is preferred when the desired change is about behavior or style rather than facts - tone, output format, task-specific reasoning patterns, or domain-specific terminology usage.

In production systems, the two are frequently combined: a fine-tuned model that has internalized domain vocabulary and response style, paired with RAG for facts that change over time. This hybrid pattern avoids the main failure modes of each approach used alone - RAG-only systems can be brittle to retrieval quality and lack a consistent voice; fine-tune-only systems risk hallucination on facts that fall outside, or have drifted since, the training data.