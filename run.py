import os
from step_br import clear_cache, pdf_text_ext, if_text, main_txt_emb, emb_vec_store
from step_br import main_model_load, query_processing, context_gen, text_handle
from url_ext import TextExtractor


def pr_text(format):
    if format.lower() == 'url':
        url = input("Paste the url: ")
        cle_txt = TextExtractor(url).extract_text()
    elif format.lower() == 'pdf':
        pdf_path = input("Enter the PDF Path: ")
        cle_txt = pdf_text_ext(pdf_path)
    elif format.lower() == 'raw-text':
        raw_text = input('''Paste the text Here\n''')
        cle_txt = if_text(raw_text)
    return cle_txt
    

try:

    def main():
        text_format = input("\nEnter if URL, PDF, or Raw-text: ")
        cleaned_txt = pr_text(text_format)
        split_emb = main_txt_emb(cleaned_txt)
        emb_vec_store(split_emb)

        if os.path.exists('text_index.faiss'):
            print('Successfully loaded')
        if os.path.exists('text_cont.pkl'):
            print('Successfully loaded- 2')

        model_pipe = main_model_load()

        while True:
        
            query_catch = input("\nAsk a question: \n")
            if query_catch.lower() == "end":
                clear_cache()
                if os.path.exists("text_index.faiss"):
                    os.remove("text_index.faiss")
                    os.remove("text_cont.pkl")
                    print("Files removed")
                else:
                    print(f"Unable to remove files")
                print("Ending the chat")
                break
            query_embed = query_processing(query_catch)
            context = context_gen(query_embed)
            response = text_handle(context, query_catch, model_pipe)
            print(f"\nBot: {response}\n")
except:
    clear_cache()
    if os.path.exists("text_index.faiss"):
        os.remove("text_index.faiss")
        os.remove("text_cont.pkl")
        print("Files removed")
    else:
        print(f"Unable to remove files")
    print("Ending the chat")



if __name__ == "__main__":
    main()
