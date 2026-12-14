"""Gradio demo. Local: python app.py   |   HF Spaces: upload this file + requirements.txt + model/"""
import os
import gradio as gr
from transformers import pipeline

MODEL_PATH = os.environ.get("MODEL_PATH", "model")  # local folder or "username/repo" on the Hub
clf = pipeline("text-classification", model=MODEL_PATH, top_k=None)


def predict(text):
    if not text or not text.strip():
        return {}
    scores = clf(text)[0]
    return {s["label"]: float(s["score"]) for s in scores}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=4, label="اكتب مراجعة بالعربي", rtl=True),
    outputs=gr.Label(num_top_classes=2, label="المشاعر"),
    title="تحليل المشاعر بالعربي",
    description="نموذج CAMeLBERT مدرّب على مراجعات مطاعم عربية.",
    examples=[["الأكل كان لذيذ جداً والخدمة ممتازة"],
              ["تجربة سيئة والطلب وصل بارد وبعد ساعتين"]],
)

if __name__ == "__main__":
    demo.launch()
