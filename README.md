# LLM Document Chatbot (RAG with citations)

A retrieval-augmented chatbot that answers questions **only from a set of
documents you give it**, cites the source of every answer, and says
"I don't know" when the documents don't cover the question. Built for the
classic SME use case: delivery policy, returns, FAQ, procedures, catalogues
— in French, English and Arabic.

**Demo honesty note:** the sample documents describe a fictional company
(Atlas Négoce). The demo runs fully locally with no API key, using a TF-IDF
retriever and extractive answering. The production version swaps in neural
embeddings + an LLM composer; the retrieval, citation and fallback layers
stay the same.

## Run it (30 seconds, no installs)

```bash
git clone https://github.com/ananas0123/llm-document-chatbot.git
cd llm-document-chatbot
python demo.py          # scripted FR/EN questions, incl. one it must refuse
python demo.py --chat   # interactive CLI
python -m unittest discover -s tests -v
```

Python 3.10+, standard library only.

Example output:

```
Q: Quel est le délai de livraison pour Marrakech ?
A: Le délai de livraison standard est de 2 à 4 jours ouvrables pour
   Casablanca, Rabat et Marrakech, ...

   Sources: [politique-livraison.md#0]

Q: Quelle est la météo demain à Agadir ?
A: Je ne sais pas — cette information ne figure pas dans les documents
   auxquels j'ai accès.
```

## Architecture

```
sample_docs/            your documents (.md / .txt)
     |
     v
src/documents.py        load + chunk (paragraph-aware, overlap,
                        every chunk keeps its source file name)
     |
     v
src/embeddings.py       TF-IDF vectors, accent-folded FR/EN tokenisation
                        (local fallback; swap in sentence-transformers
                         or an embedding API behind the same interface)
     |
     v
src/chatbot.py          cosine retrieval (top-k)
                        -> confidence check -> honest "I don't know"
                        -> answer composed only from retrieved chunks
                        -> citations appended per source
     |
     v
demo.py                 CLI: scripted demo or interactive chat
```

## Design decisions

- **Grounded answers only.** The composer never sees anything except the
  retrieved chunks, so it cannot invent policy details.
- **Citations by default.** Every answer names its source document and
  chunk, which is what makes the bot auditable for a support team.
- **Refusal over hallucination.** Below a retrieval-confidence threshold
  the bot declines, in the language of the question.
- **Accent-folded matching.** "delai" finds "délai"; French and English
  documents can live in the same index.
- **No-key demo.** A recruiter or client can clone and run it without
  accounts, keys or installs. `requirements.txt` lists the optional
  production upgrades.

## Production path

| Layer | Demo | Production |
|---|---|---|
| Embeddings | TF-IDF (pure Python) | sentence-transformers multilingual, or embedding API |
| Index | in-memory cosine | FAISS / pgvector |
| Answering | extractive sentences | LLM with "answer only from sources, cite them" prompt |
| Interface | CLI | FastAPI + website widget / WhatsApp Business API |
| Languages | FR / EN | FR / EN / AR (multilingual embeddings) |

## Use your own documents

Drop `.md` or `.txt` files into `sample_docs/` (or point
`DocumentChatbot(folder)` at your folder) and rerun. Chunking, indexing and
citations adapt automatically.

## Author

Anas Amil — Data Engineer & Analyst (Python / SQL / Power BI / LLM).
GitHub: [ananas0123](https://github.com/ananas0123)
