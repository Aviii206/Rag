# RAG from Scratch

A retrieval-augmented generation (RAG) pipeline built without a framework. It answers questions about a college-rules document.

## How it works

1. The script reads a text file and splits it into chunks, one per paragraph.
2. Each chunk gets a similarity score against the question, using a local embedding model (`all-MiniLM-L6-v2`).
3. The top three chunks are joined together to form the context.
4. The context and question are turned into a prompt for Claude, which generates the answer.

I also built an evaluation script. It runs about 30 fixed questions through the local embedding model, so I can check retrieval quality before spending tokens on Claude.

## Setup and usage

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

**3. Ask a question.** Run this from `src/rag`, because `doc.txt` is opened by a relative path:

```bash
cd src/rag
uv run rag.py "How much attendance do I need?" doc.txt
```

If no chunk scores 0.3 or higher, the script exits without calling Claude.

**4. Run the evaluation** (also from `src/rag`):

```bash
uv run eval.py
```

This prints hit@1 and hit@3 for the 20 answerable questions, then checks the 10 unanswerable ones.

The first run downloads the embedding model from Hugging Face. Later runs use the local cache.

## Results

I tested retrieval on a made-up college rules document with 58 sections. The numbers below are from the first run, which used `all-MiniLM-L6-v2`.

- **Answerable questions (20):** the correct text was the top-ranked chunk for 11 (hit@1), and in the top 3 for 15 (hit@3).
- **Off-topic questions (3):** capital of Japan, Linux kernel, and glucose formula. All scored below 0.3 and were rejected.
- **Unanswerable college-life questions (10):** 7 scored 0.3 or higher, so the threshold let them through. I ran `rag.py` on one of those 7 (the hostel room fee). Claude said it didn't know instead of making up a fee.

## Limitations

- **Similarity measures topic, not answers.** A chunk can be about the same subject as the question without containing the answer. That's why unanswerable college questions still pass the threshold. Raising the threshold would also reject correct answers, so the number alone can't fix this. The prompt is the only real protection, and I've only tested it on one of those 7 questions.
- **The eval is small.** It has 20 answerable and 10 unanswerable questions, and it only checks whether an expected phrase appears in the retrieved chunks. It doesn't check whether Claude's final answer is correct.
- **The document is made up.** Results may not carry over to real documents.
- **The threshold is model-specific.** The 0.3 value was picked for `all-MiniLM-L6-v2`. Re-check it if you change the model or the data.
- **Embeddings are recomputed on every run,** which makes the eval slow.

## What I learned

- **Splitting on blank lines works well here.** Each heading stays with its paragraph. Fixed-size chunks would cut words and mix topics.
- **Top 3 beats top 1.** Hit@3 was 4 questions better than hit@1, because one chunk often doesn't contain the whole answer.
- **Similarity is about topic, not answers.** A high score can still point to the wrong text, so the score alone can't tell me whether the document answers a question.
- **Thresholds depend on the model and the data.** A value that works for one model may be wrong for another.
- **A "say you don't know" prompt helps.** Telling the model to use only the given text, and to say it doesn't know otherwise, worked on the hostel fee question.
- **Test retrieval before judging the final answer.** Changing one thing at a time makes it clear what helped.
