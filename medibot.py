import os
import streamlit as st

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain import hub
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain


## Uncomment the following files if you're not using pipenv as your virtual environment manager
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())


DB_FAISS_PATH="vectorstore/db_faiss"
@st.cache_resource
def get_vectorstore():
    embedding_model=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    db=FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
    return db


def set_custom_prompt(custom_prompt_template):
    prompt=PromptTemplate(template=custom_prompt_template, input_variables=["context", "question"])
    return prompt



def main():

    st.set_page_config(page_title="MediBot Chatbot", page_icon="⚕️", layout="centered")

    st.markdown(
        """
        <!-- Import Google Fonts -->
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Playfair+Display:ital,wght@0,400..900;1,400..900&display=swap" rel="stylesheet">
        
        <style>
        /* Apply Bebas Neue to all titles and major headers */
        h1, h2, h3, .st-emotion-cache-zt5g8 {
            font-family: 'Bebas Neue', sans-serif !important;
            letter-spacing: 2px;
            font-weight: 400 !important;
        }
        
        /* Adjust Main App Title Scale for Bebas Neue */
        h1 {
            font-size: 3.5rem !important;
        }

        /* Apply Playfair Display to general app text, chatbot text, and input placeholders */
        html, body, p, div, span, .st-emotion-cache-10trblm, textarea {
            font-family: 'Playfair Display', serif !important;
        }
        
        /* Specific font overrides for chat messages to ensure readability */
        .stChatMessage p {
            font-family: 'Playfair Display', serif !important;
            font-size: 1.1rem !important;
            line-height: 1.6 !important;
        }

        /* Watermark Styles */
        .watermark {
            position: fixed;
            bottom: 20px;
            left: 20px;
            font-family: 'Playfair Display', serif !important;
            font-size: 13px;
            font-weight: 500;
            color: rgba(250, 250, 250, 0.5);
            background-color: rgba(27, 28, 34, 0.8);
            padding: 6px 14px;
            border-radius: 20px;
            z-index: 999999;
            pointer-events: none;
            border: 1px solid rgba(255, 255, 255, 0.05);
            box-shadow: 0px 2px 6px rgba(0, 0, 0, 0.05);
        }
        </style>
        
        <div class="watermark">
            🩺 MediBot | By Nikhil Nikose
        </div>
        """,
        unsafe_allow_html=True
    )

    st.title("Ask MediBot!")

    if 'messages' not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        st.chat_message(message['role']).markdown(message['content'])

    # React to user input
    prompt = st.chat_input("Pass your prompt here")

    if prompt:
        # Display user message in chat message container
        st.chat_message('user').markdown(prompt)
        # Add user message to chat history
        st.session_state.messages.append({'role':'user', 'content': prompt})

        # Note: Changed {question} to {input} to map correctly with create_retrieval_chain
        CUSTOM_PROMPT_TEMPLATE = """
        You are a highly detailed and knowledgeable expert. Use the pieces of information provided in the context to answer the user's question.
        Your goal is to provide a comprehensive, detailed, and exhaustive explanation. Elaborate on the key points, provide examples from the context if available, and structure your answer logically using paragraphs or bullet points where appropriate.
        If you don't know the answer based on the context, just say that you don't know. Do not make up information outside of the provided context.
        Context: {context}
        Question: {input}
        Detailed Answer:
        """
        
        try: 
            vectorstore = get_vectorstore()
            if vectorstore is None:
                st.error("Failed to load the vector store")
                return # Stop execution if DB fails to load

            GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
            GROQ_MODEL_NAME = "llama-3.1-8b-instant"

            llm = ChatGroq(
                model=GROQ_MODEL_NAME,
                temperature=0.5,
                max_tokens=2048,
                api_key=GROQ_API_KEY
            )    

            # Use the custom prompt
            prompt_template = PromptTemplate(
                template=CUSTOM_PROMPT_TEMPLATE, 
                input_variables=["context", "input"]
            )
            
            # Create chains
            combine_docs_chain = create_stuff_documents_chain(llm, prompt_template)
            rag_chain = create_retrieval_chain(vectorstore.as_retriever(search_kwargs={'k': 8}), combine_docs_chain)

            # Generate response
            response = rag_chain.invoke({'input': prompt})
            result = response["answer"]

            # Display assistant response
            st.chat_message('assistant').markdown(result)
            st.session_state.messages.append({'role':'assistant', 'content': result})

        except Exception as e:
            st.error(f"Error: {str(e)}")

if __name__ == "__main__":
    main()