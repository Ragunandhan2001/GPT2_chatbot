# from fastapi import FastAPI
# from pydantic import BaseModel
# from transformers import GPT2LMHeadModel, GPT2Tokenizer
# import torch

# app = FastAPI()

# # Load model once (important)
# model_name = "gpt2"
# tokenizer = GPT2Tokenizer.from_pretrained(model_name)
# model = GPT2LMHeadModel.from_pretrained(model_name)
# model.eval()

# # Request schema
# class ChatRequest(BaseModel):
#     message: str

# @app.post("/chat")
# def chat(request: ChatRequest):
    
#     prompt = f"User: {request.message}\nBot:"
#     inputs = tokenizer.encode(prompt, return_tensors="pt")

#     output = model.generate(
#         inputs,
#         max_length=inputs.shape[1] + 50,
#         temperature=1.0,
#         top_k=50,
#         top_p=0.95,
#         do_sample=True,
#         repetition_penalty=1.2,
#         pad_token_id=tokenizer.eos_token_id
#     )

#     response = tokenizer.decode(output[0], skip_special_tokens=True)
#     bot_reply = response.split("Bot:")[-1].strip()

#     return {"response": bot_reply}

from fastapi import FastAPI
from pydantic import BaseModel
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from fastapi.middleware.cors import CORSMiddleware
import torch

app = FastAPI()

# Allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model_name = "gpt2"
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name)
model.eval()

class ChatRequest(BaseModel):
    message: str

@app.post("/chat")
def chat(request: ChatRequest):

    prompt = f"User: {request.message}\nBot:"
    inputs = tokenizer.encode(prompt, return_tensors="pt")

    output = model.generate(
        inputs,
        max_new_tokens=50,
        temperature=0.2,
        top_k=50,
        top_p=0.6,
        do_sample=True,
        repetition_penalty=1.2,
        pad_token_id=tokenizer.eos_token_id
    )

    response = tokenizer.decode(output[0], skip_special_tokens=True)
    bot_reply = response.split("Bot:")[-1].strip()

    return {"response": bot_reply}