    # PURPOSE: Pass retrieved context + user question to Llama 2
# and generate a grounded, accurate answer.
#
# Why Llama 2?
#   - Free, open-source, runs locally (no API cost)
#   - Chat-tuned version follows instructions well
#   - GGUF format runs on CPU via llama-cpp-python
#
# How to get the model:
#   Download from: https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGUF
#   File: llama-2-7b-chat.Q4_K_M.gguf  (~4GB)
#   Save to: D:\Movie Cast\LLM_RAG\models\

import os
from utils import MODEL_PATH, MAX_TOKENS, TEMPERATURE, TOP_P


def load_llm():
    """
    PURPOSE: Load Llama 2 model using llama-cpp-python.
    GGUF format runs efficiently on CPU with 4-bit quantization.
    n_ctx=2048 means the model can read up to 2048 tokens at once
    (context window = question + retrieved chunks + answer).
    """
    from llama_cpp import Llama

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Llama 2 model not found at: {MODEL_PATH}\n"
            f"Download from: https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGUF\n"
            f"File: llama-2-7b-chat.Q4_K_M.gguf\n"
            f"Save to: {os.path.dirname(MODEL_PATH)}"
        )

    print("Loading Llama 2 model (this takes ~30 seconds first time)...")
    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=2048,           # context window size
        n_threads=4,          # CPU threads — increase if you have more cores
        n_gpu_layers=0,       # set to 35 if you have GPU with CUDA
        verbose=False
    )
    print("Llama 2 loaded!")
    return llm


def build_prompt(question, context):
    """
    PURPOSE: Format the question + context into Llama 2 chat format.
    Llama 2 chat uses special [INST] tokens to separate instruction from response.
    The system prompt tells it to answer ONLY from the provided context.
    """
    system_prompt = (
        "You are a helpful assistant that answers questions based strictly "
        "on the provided document context. If the answer is not in the context, "
        "say 'I could not find this information in the provided documents.' "
        "Do not make up information."
    )

    prompt = f"""<s>[INST] <<SYS>>
{system_prompt}
<</SYS>>

Context from documents:
{context}

Question: {question} [/INST]"""

    return prompt


def generate_answer(llm, question, context):
    """
    PURPOSE: Generate an answer using Llama 2 given question + context.

    Parameters:
      llm      : loaded Llama model
      question : user's question string
      context  : retrieved document chunks joined as string

    Returns answer text string.
    """
    prompt = build_prompt(question, context)

    response = llm(
        prompt,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        stop=["</s>", "[INST]"]    # stop tokens to prevent runaway generation
    )

    answer = response["choices"][0]["text"].strip()
    return answer


if __name__ == "__main__":
    # Quick test
    llm    = load_llm()
    answer = generate_answer(
        llm,
        question="What is this document about?",
        context="This document describes a machine learning project."
    )
    print(f"Answer: {answer}")