import streamlit as st
import io

# Import functions from other files
from config import QDRANT_COLLECTION
from ollama_client import get_ollama_embedding, query_llama3
from qdrant_manager import get_qdrant_client, search_qdrant
from faq_loader import load_faqs # Import the FAQ loader

# --- Main Streamlit App ---
st.set_page_config(page_title="PDF RAG Chatbot")
# st.title("SATHI - Your Seed Assistant")
st.title("AWS Chatbot")

# --- Initialize Qdrant and FAQs in session state ---
if "qdrant_client" not in st.session_state:
    try:
        # Get the Qdrant client from our manager
        st.session_state.qdrant_client = get_qdrant_client()
        
        # --- MODIFIED STARTUP LOGIC ---
        # Instead of creating, we just check if the collection exists.
        try:
            st.session_state.qdrant_client.get_collection(collection_name=QDRANT_COLLECTION)
            st.session_state.qdrant_ready = True
            st.info("Hi, how can I help you? The document store is ready.")
        except Exception as e:
            # Collection does not exist
            st.session_state.qdrant_ready = False
            st.error(f"Vector store '{QDRANT_COLLECTION}' not found.")
            st.error("Please run the `ingest.py` script first to build the database.")
            st.stop() # Stop the app if the DB is not ready
        # --- END MODIFIED LOGIC ---

    except Exception as e:
        st.error(f"Failed to initialize Qdrant client: {e}")
        st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Load FAQs from file
if "faqs" not in st.session_state:
    st.session_state.faqs = load_faqs("faqs.txt")

# --- Chat Interface ---

# Display existing messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Get new user input
if prompt := st.chat_input("Ask a question about your document..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # --- RAG Logic ---
    with st.chat_message("assistant"):
        response = ""
        # 1. Check FAQs first
        faq_answer = st.session_state.faqs.get(prompt.lower().strip())
        
        if faq_answer:
            response = faq_answer
            st.markdown(response)
        
        # 2. If not in FAQ, run RAG
        elif not st.session_state.qdrant_ready:
            # This should ideally not be hit if we st.stop() above,
            # but it's good practice to keep it.
            response = "The vector store is not ready. Please contact the administrator."
            st.warning(response)
        
        else:
            with st.spinner("Thinking..."):
                # a. Embed the user's query
                query_embedding = get_ollama_embedding(prompt)
                
                if query_embedding:
                    # b. Search Qdrant for relevant context
                    context = search_qdrant(st.session_state.qdrant_client, query_embedding)
                    
                    if not context:
                        # Build a prompt even if no context is found
                        rag_prompt = f"User Question: {prompt}\n\nNote: I could not find any relevant information in the uploaded documents to answer this question."
                    else:
                        # c. Build the RAG prompt
                        rag_prompt = f"""
                        You are a helpful assistant. Use the following context from a document to answer the user's question.
                        If the answer is not found in the context, say "I could not find the answer in the document."
                        Do not make up information.

                        Context:
                        {context}

                        User Question:
                        {prompt}
                        
                        Answer:
                        """
                    
                    # d. Query Llama 3 with context and stream the response
                    response_placeholder = st.empty()
                    full_response = ""
                    for chunk in query_llama3(rag_prompt):
                        full_response += chunk
                        response_placeholder.markdown(full_response + "▌") # Add cursor effect
                    
                    response_placeholder.markdown(full_response) # Final response
                    response = full_response
                
                else:
                    # Use print since get_ollama_embedding was changed
                    response = "Error: Could not get embedding for your query. Please check the Ollama connection."
                    st.error(response)

    # Add assistant response to chat history
    if response:
        st.session_state.messages.append({"role": "assistant", "content": response})