from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")


def normalize(s):
    return " ".join(s.split()).lower()


def chunk_by_para(text):
    pieces = text.split("\n\n")
    result = []
    for p in pieces:
        if p.strip():
            result.append(p.strip())
    return result


with open("doc.txt", "r") as f:
    paras = f.read()
chunks = chunk_by_para(paras)

text = [
    ("How much attendance do I need?", "at least 75 percent of classes"),
    ("I think my grade is wrong. What can I do?", "apply for rechecking"),
    ("How long can I keep a library book?", "for fourteen days"),
    ("What time do hostel students have to be back?", "return by 10 pm"),
    ("What CGPA lets me sit for campus recruitment?", "minimum CGPA of 6.5"),
    ("How long should a summer internship be?", "at least six weeks"),
    (
        "Can I swap an optional subject after classes start?",
        "during the first ten days of teaching",
    ),
    (
        "Why does a big subject affect my average more?",
        "weighs each grade point by the credits",
    ),
    (
        "I failed a paper. Do my class marks still count?",
        "Internal assessment marks are carried forward",
    ),
    ("What happens if I reach the exam very late?", "more than thirty minutes late"),
    ("What is the right way to dilute an acid?", "adding them slowly to water"),
    (
        "I lost my college ID. Whom do I tell?",
        "reported immediately to the security office",
    ),
    ("Money was deducted but I got no receipt. What now?", "keep the bank reference"),
    (
        "How soon can I get proof that I study here?",
        "normally ready in three working days",
    ),
    (
        "Will seeing a therapist show up on my transcript?",
        "does not appear on any academic record",
    ),
    ("How early must our club ask to hold a function?", "at least two weeks ahead"),
    ("Can I report bullying by seniors anonymously?", "without giving a name"),
    (
        "Am I allowed to paste a classmate's details into a chatbot?",
        "must not be pasted into public services",
    ),
    ("How long should my CV be?", "A single clear page"),
    ("Should I take the elevator during a fire?", "Lifts must not be used"),
]

unanswerable = [
    "What is the fee for a hostel room?",
    "Which companies visit for placements?",
    "What is the stipend for summer internships?",
    "How much is the fine for wrong parking?",
    "What are the library's opening hours?",
    "How much does a duplicate identity card cost?",
    "What is the name of the college principal?",
    "What is the capital city of Japan?",
    "Who developed the Linux kernel?",
    "What is the chemical formula for glucose?",
]

hits = 0
hits3 = 0
for question, expected in text:
    question_vector = model.encode(question)
    results = []
    for chunk in chunks:
        score = util.cos_sim(question_vector, model.encode(chunk)).item()
        results.append((score, chunk))
    results.sort(key=lambda r: r[0], reverse=True)
    best_score, best_chunk = results[0]

    if normalize(expected) in normalize(best_chunk):
        hits += 1
        print(f"HIT  {best_score:.3f}  {question}")
    else:
        print(f"MISS  {best_score:.3f}  {question}")

    if any(normalize(expected) in normalize(c) for _, c in results[:3]):
        hits3 += 1

print(f"Hit rate (hit@1): {hits}/{len(text)}")
print(f"Hit@3: {hits3}/{len(text)}")

for question in unanswerable:
    question_vector = model.encode(question)
    best_score = max(
        util.cos_sim(question_vector, model.encode(c)).item() for c in chunks
    )
    result = "REJECTED" if best_score < 0.3 else "WRONGLY ACCEPTED"
    print(f"{result}  {best_score:.3f}  {question}")
