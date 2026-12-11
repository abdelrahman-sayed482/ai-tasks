# التشغيل
pip install -r requirements.txt   (جوه كل فولدر)
export GROQ_API_KEY="..."         (ويندوز: set GROQ_API_KEY=...)

Task 1:  cd task1_compare && python compare_models.py   -> results_summary.md (الجدول) + results_raw.csv
Task 2:  cd task2_chatbot && python app.py
Task 3:  cd task3_rag     && python app.py

# الرفع على Hugging Face Space
1. New Space -> SDK: Gradio.
2. Settings -> Variables and secrets -> New secret: GROQ_API_KEY.
3. ارفع محتوى فولدر الـ task (app.py, requirements.txt, README.md, + rag.py و data/ في Task 3).
