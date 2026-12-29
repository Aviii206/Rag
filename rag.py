from anthropic import Anthropic
from sentence_transformers import SentenceTransformer, util
import sys


def chunk_by_para(text):
    pieces = text.split("\n\n")
    result = []
    for p in pieces:
        if p.strip():
            result.append(p.strip())
    return result


if len(sys.argv) < 3:
    sys.exit("Usage: uv run rag.py 'Question' 'documet'")

question = sys.argv[1]
file = sys.argv[2]
with open(f"{file}", "r") as f:
    paras = f.read()
text = chunk_by_para(paras)

model = SentenceTransformer("all-MiniLM-L6-v2")
question_vector = model.encode(question)

result = []
for t in text:
    score = util.cos_sim(question_vector, model.encode(t)).item()
    result.append([score, t])
result.sort(reverse=True)

threshold = 0.3
kept = []
for sc, te in result[:3]:
    if sc >= threshold:
        kept.append(te)

if not kept:
    sys.exit(
        "No specific content is there in the document that provides answer to the question you have."
    )

context = ("\n\n").join(kept)
prompt = (
    "Answer using only the text below. "
    "If the answer isn't in it, say you don't know.\n\n"
    f"Text:\n{context}\n\nQuestion: {question}"
)
client = Anthropic()
response = client.messages.create(
    model="claude-haiku-5-5",
    max_tokens=1000,
    messages=[{"role": "user", "content": prompt}],
)

for block in response.content:
    if block.type == "text":
        print(block.text)
