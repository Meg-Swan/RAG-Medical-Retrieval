# RAG-Medical-Retrieval

A notebook-based retrieval-augmented generation (RAG) demo built with the MedQuAD medical question-and-answer dataset. It retrieves dataset answers relevant to a user's question and gives the retrieved context to a language model to generate a response.

## Project files

- `RAG System.ipynb` — data exploration, embedding and retrieval setup, answer generation, and Gradio interface.
- `MedQuAD_Dataset_RAG_Scenario.csv` — source dataset. The notebook expects this file in the same directory.
- `question_embeddings.npy` — saved question embeddings produced by the notebook. The current notebook generates and saves embeddings when run; it does not load this file to skip embedding generation.

## How it works

1. Loads the CSV into a pandas DataFrame, inspects the data, and removes rows without answers.
2. Encodes each dataset question with `Qwen/Qwen3-Embedding-0.6B`, normalizing the vectors, then saves them to `question_embeddings.npy`.
3. Adds the vectors to an in-memory FAISS `IndexFlatIP` index. Because the vectors are normalized, inner-product search ranks by cosine similarity. This is exact nearest-neighbor search.
4. For a new question, encodes it with the same model and retrieves the top `k` similar questions. The retrieved index positions are used to look up the matching question-and-answer rows in the DataFrame.
5. Builds a context from those rows and asks `google/flan-t5-base` to answer using only that context. The prompt is truncated to 512 tokens, and generation is limited to 200 new tokens.
6. Launches a Gradio interface where a user enters a question and receives the generated answer. The interface uses the retrieval function's default of `k=3`.

The FAISS index and models are created in memory by running the notebook cells; the notebook does not persist the FAISS index.

## Run the application

1. Open `RAG System.ipynb` in Jupyter or VS Code with a Python notebook environment.
2. Install the notebook dependencies in that environment: `pandas`, `matplotlib`, `numpy`, `sentence-transformers`, `faiss-cpu` (imported as `faiss`), `transformers`, `torch`, and `gradio`.
3. Run the notebook cells from top to bottom. The first run downloads the embedding and language models, so it requires internet access and may take time.
4. Run the final cell containing `demo.launch()`. Open the local URL printed by Gradio to use the interface. Keep the notebook kernel running while the app is in use.

## Important note

This is an educational prototype, not a medical diagnostic tool. Generated answers can be incomplete or unsupported even when the prompt asks the model to use only retrieved context. Verify information with a qualified healthcare professional.
