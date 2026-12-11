import gradio as gr
from rag import ask

def respond(message, history, request: gr.Request):
    res = ask(message, session_id=request.session_hash or "default")
    out = res.answer
    if res.found and res.sources:
        out += "\n\n**📚 المصادر / Sources:**\n" + "\n".join(f"- `{s}`" for s in res.sources)
    elif not res.found:
        out += "\n\n_(لا توجد مصادر: الإجابة غير موجودة في قاعدة المعرفة)_"
    return out

demo = gr.ChatInterface(
    fn=respond,
    type="messages",
    title="📖 ML Study RAG Assistant",
    description="بيجاوب من قاعدة معرفة عن أساسيات Machine Learning فقط، ولو الإجابة مش موجودة هيقولك.",
    examples=["ما الفرق بين precision و recall؟", "How do I reduce overfitting?",
              "إزاي أتعامل مع missing values؟", "Who won the 2022 World Cup?"],
)

if __name__ == "__main__":
    demo.launch()
