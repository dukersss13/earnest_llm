from llm.ncltg import WebQA
import gradio as gr


rag_agent = WebQA()

def predict(message, history):
    response = rag_agent.ask(message)

    return response

interface = gr.ChatInterface(predict)
