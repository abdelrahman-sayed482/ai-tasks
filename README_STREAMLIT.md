# رفع على Streamlit Community Cloud
1) GitHub: اعمل Repository Public جديد (مثلاً: ai-tasks) وارفع جواه فولدرات task2_chatbot و task3_rag (بكل الملفات، وفولدر data).
2) share.streamlit.io -> Sign in with GitHub -> Create app -> Deploy a public app from GitHub.
3) Repository: ai-tasks | Branch: main
   Task 2 -> Main file path: task2_chatbot/streamlit_app.py
   Task 3 -> Main file path: task3_rag/streamlit_app.py
4) Advanced settings -> Secrets، الصق:
   GROQ_API_KEY = "المفتاح"
5) Deploy.
