A RAG pipeline built from scratch, with no framework, that answers questions about a college-rules document.

How it works:

reads a file locally and chunks the text and converts them to a list. The list is then passed through a loop where the every chunk us given a score based on a local embedding model. Based upon the score, the top three chunks are selected which are joined together to form the context for the llm model. The context is turned into a prompt for the llm model. Based upon the propmt, the ouput is generated. I have also built a evaluation model that takes roughly 30 fixed questions for the local embedding model to give them score, so that the AI can decide if the questions are worth the tokens that will be spent on.

Setup and Usage:

**Requirements:** Python 3.14 and [uv](https://docs.astral.sh/uv/).

**1. Install dependencies** from the `rag/` folder:

```bash
uv sync
```

**2. Set your Anthropic API key** in the shell. The app reads `ANTHROPIC_API_KEY` from the environment and does not load `.env`:

```bash
export ANTHROPIC_API_KEY=your-key-here
```

Never commit the key.

**Ask a question** (run from `src/rag`, because `doc.txt` is opened by a relative path):

```bash
cd src/rag
uv run rag.py "How much attendance do I need?" doc.txt
```

If no chunk scores 0.3 or higher, the script exits without calling Claude.

**Run the evaluation** (also from `src/rag`):

```bash
uv run eval.py
```

This prints hit@1 and hit@3 for the 20 answerable questions, then checks the 10 unanswerable ones.

The first run downloads the embedding model from Hugging Face. Later runs use the local cache.

Results:

I tested retrieval on a made-up college rules document with 58 sections. The numbers below are from the first run, which used the `all-MiniLM-L6-v2` model. For the 20 questions that have an answer in the document, the right text was the top-ranked chunk for 11 of them (hit@1), and it was in the top 3 for 15 of them (hit@3). All 3 off-topic questions (capital of Japan, Linux kernel, glucose formula) scored below 0.3 and were rejected. Of the 10 unanswerable questions about college life, 7 scored 0.3 or higher, so the threshold let them through. I also ran `rag.py` on one of those 7 (the hostel room fee), and Claude said it didn't know instead of making up a fee.

Limitations:

Similarity tells me a chunk is about the same topic as the question, not that it contains the answer. That's why college questions with no answer in the document still get through the threshold. Raising the threshold would also reject correct answers, so I can't fix it with the number alone. The prompt is the only real protection, and I've only tested it on one of those 7 questions.

The eval is small. It has 20 answerable and 10 unanswerable questions, and it only checks whether an expected phrase shows up in the chunks. It doesn't check whether Claude's final answer is correct. The document is also made up, so the results may not carry over to real documents.

The threshold of 0.3 was picked for MiniLM. `eval.py` and `rag.py` don't currently use the same embedding model, so the eval numbers don't fully describe what the app does.

Embeddings are recomputed on every run, which makes the eval slow.

What I learned:

Splitting on blank lines works well here, because each heading stays with its paragraph. Fixed-size chunks would cut words and mix topics.

Taking the top 3 chunks instead of the top 1 helped. Hit@3 was 4 questions better than hit@1, because one chunk often doesn't have the whole answer.

Similarity is about topic, not answers. A score can look good and still be the wrong text, so I can't use the score alone to decide if the document answers a question.

Thresholds depend on the model and the data. A value that works for one model may be wrong for another, so I need to re-check it when I change either.

A prompt that says "only use this text, and say you don't know otherwise" is the second line of defence, and it worked on the hostel fee question.

Test retrieval before judging the final answer. Changing one thing at a time makes it clear what helped.

