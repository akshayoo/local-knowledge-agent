import torch
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_text_splitters import CharacterTextSplitter
import gc
import re
import faiss
import numpy as np
import pickle

emb_model_path = "/home/akshay/Projects/models/Emb/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
main_model_path = "/home/akshay/Projects/models/text/models--unsloth--mistral-7b-instruct-v0.1-bnb-4bit/snapshots/ce41ab8056bfc8c399ae1429276920914c3c295e"


def pdf_text_ext(pdf):

    reader = PdfReader(pdf)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    
    clean_text = re.sub(r'\[\s*[^]]+\s*\]\s*', '', text)
    
    return clean_text


def if_text(text):

    clean_text = re.sub(r'\[\s*[^]]+\s*\]\s*', '', text)
    return clean_text


def main_txt_emb(text):

    text_splitter = CharacterTextSplitter(
        separator= '\n',
        chunk_size = 1000,
        chunk_overlap = 100,
        length_function = len
    )

    split_text = text_splitter.split_text(text)
    return split_text


def emb_vec_store(split_text):

    emb_model = SentenceTransformer(emb_model_path)
    main_embeddings = emb_model.encode(split_text)
    main_embeddings = np.asarray(main_embeddings).astype('float32')
    index = faiss.IndexFlatL2(main_embeddings.shape[1])
    index.add(main_embeddings)

    faiss.write_index(index, 'text_index.faiss')

    with open('text_cont.pkl', 'wb') as f:
        pickle.dump(split_text, f)

def main_model_load():

    tokenizer = AutoTokenizer.from_pretrained(main_model_path)
    model= AutoModelForCausalLM.from_pretrained(
        main_model_path, 
        torch_dtype= torch.float32,
        device_map = 'auto',
        local_files_only = True)
    pipe = pipeline('text-generation', model = model, tokenizer= tokenizer, device_map = 'auto')
    return pipe


def query_processing(query):

    emb_model_q = SentenceTransformer(emb_model_path)
    query_emb = emb_model_q.encode(query)
    return query_emb


def context_gen(query_emb):
    index = faiss.read_index('text_index.faiss')
    
    with open('text_cont.pkl', 'rb') as f:
        split_text = pickle.load(f)

    query_emb = np.array(query_emb, dtype='float32')
    if query_emb.ndim == 1:
        query_emb = query_emb.reshape(1, -1)

    k = 3
    D, I = index.search(query_emb, k)
    retrieved = [split_text[i] for i in I[0]]
    context = "\n\n".join(retrieved)
    return context


def text_handle(context, query, pipe):

    prompt = f"""
        You are a helpful assistant.
        Use the following context to answer the question.
            
        Context:
        {context}

        Question: {query}

        Answer:
        """

    response = pipe(
        prompt,
        max_new_tokens=300,
        temperature=0.3,
        top_p=0.5
    )[0]['generated_text']

    if "Answer:" in response:
        response = response.split("Answer:")[-1].strip()

    return response


def clear_cache():
    try:
        torch.cuda.empty_cache()   
        gc.collect()               
        if torch.cuda.is_available():
            torch.cuda.ipc_collect()  
    except:
        pass












