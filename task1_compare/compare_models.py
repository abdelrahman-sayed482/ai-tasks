"""Task 1: مقارنة بين كذا موديل على نفس الأسئلة (الجودة + السرعة + عدد الـ tokens)."""
import os, re, json, time
import pandas as pd
from groq import Groq

client = Groq(api_key=os.environ["GROQ_API_KEY"])

# غيّر الأسماء دي لو Groq غيّرت الموديلات (راجع console.groq.com/docs/models)
MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-20b",
    "qwen/qwen3-32b",
]
# موديل قاضي مختلف عن المتنافسين عشان نتجنب الانحياز لنفسه
JUDGE = "openai/gpt-oss-120b"

QUESTIONS = [
    "What is the difference between supervised and unsupervised learning? Give one example of each.",
    "اشرحلي يعني إيه Overfitting وإزاي أتجنبه؟",
    "Summarize in 3 sentences: Transformers use self-attention to weigh the importance of every token relative to others, allowing parallel training and capturing long-range dependencies, which replaced RNNs in most NLP tasks.",
    "Write a Python function that returns the n-th Fibonacci number using memoization.",
    "A train travels 120 km in 1.5 hours, then 80 km in 1 hour. What is its average speed for the whole trip? Show the steps.",
    "ترجم للإنجليزية: الذكاء الاصطناعي بيغير شكل الطب والتعليم بسرعة كبيرة.",
    "Explain what a RAG system is to a high-school student in under 100 words.",
    "What is wrong with this code and how do you fix it?\n\nfor i in range(5)\n    print(i)",
    "Give 3 pros and 3 cons of using a vector database vs. a traditional SQL database for semantic search.",
    "اكتب إيميل رسمي قصير للدكتور بطلب مد موعد تسليم مشروع يومين.",
]

def strip_think(t: str) -> str:
    return re.sub(r"<think>.*?</think>", "", t or "", flags=re.S).strip()

def chat(model, prompt, max_tokens=1500, retries=3):
    for attempt in range(retries):
        try:
            return client.chat.completions.create(
                model=model, max_tokens=max_tokens, temperature=0.3,
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as e:
            print(f"  retry {attempt+1} ({model}): {e}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed: {model}")

def judge(question, answer):
    prompt = (
        "You are a strict grader. Rate the answer to the question from 1 (bad) to 5 (excellent) "
        "based on correctness, completeness, clarity and language match.\n"
        f"Question: {question}\n\nAnswer: {answer}\n\n"
        'Reply with JSON only: {"score": <1-5>, "reason": "<one short sentence>"}'
    )
    r = chat(JUDGE, prompt, max_tokens=1500)
    m = re.search(r"\{.*\}", r.choices[0].message.content or "", re.S)
    try:
        d = json.loads(m.group(0))
        return int(d["score"]), d.get("reason", "")
    except Exception:
        return None, "judge parse error"

def main():
    rows = []
    for qi, q in enumerate(QUESTIONS, 1):
        for model in MODELS:
            print(f"Q{qi} -> {model}")
            t0 = time.perf_counter()
            r = chat(model, q)
            latency = time.perf_counter() - t0
            answer = strip_think(r.choices[0].message.content)
            score, reason = judge(q, answer)
            rows.append({
                "question_id": qi, "model": model,
                "latency_s": round(latency, 2),
                "input_tokens": r.usage.prompt_tokens,
                "output_tokens": r.usage.completion_tokens,
                "total_tokens": r.usage.total_tokens,
                "quality": score, "judge_reason": reason, "answer": answer,
            })
            time.sleep(1)  # نتفادى rate limit

    df = pd.DataFrame(rows)
    df.to_csv("results_raw.csv", index=False, encoding="utf-8-sig")

    summary = df.groupby("model").agg(
        avg_quality=("quality", "mean"),
        avg_latency_s=("latency_s", "mean"),
        avg_output_tokens=("output_tokens", "mean"),
        avg_total_tokens=("total_tokens", "mean"),
    ).round(2)
    summary["tokens_per_sec"] = (df.groupby("model")["output_tokens"].sum() /
                                 df.groupby("model")["latency_s"].sum()).round(1)
    summary = summary.sort_values("avg_quality", ascending=False)
    summary.to_csv("results_summary.csv", encoding="utf-8-sig")
    with open("results_summary.md", "w", encoding="utf-8") as f:
        f.write(summary.to_markdown())
    print("\n", summary.to_markdown())

if __name__ == "__main__":
    main()
