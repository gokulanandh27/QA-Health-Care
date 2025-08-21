import streamlit as st
import PyPDF2
import openai
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
import tempfile
import os

# 🏥 Healthcare Document Q&A Chatbot - Beginner Version
# Perfect for RTX 3050 users learning AI development

st.set_page_config(
    page_title="Healthcare Q&A Bot",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Healthcare Document Q&A Assistant")
st.write("Upload your SKYRIZI PDF and ask questions about it!")

# Initialize session state (memory for our chatbot)
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'vectorstore' not in st.session_state:
    st.session_state.vectorstore = None
if 'document_processed' not in st.session_state:
    st.session_state.document_processed = False

# Sidebar for settings
with st.sidebar:
    st.header("⚙️ Settings")
    
    # API Key input
    api_key = st.text_input(
        "OpenAI API Key", 
        type="password",
        help="Get your key from https://platform.openai.com/api-keys"
    )
    
    st.markdown("---")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload SKYRIZI PDF", 
        type="pdf",
        help="Upload the prescribing information PDF"
    )
    
    st.markdown("---")
    
    # Simple settings
    st.subheader("🔧 Simple Settings")
    chunk_size = st.slider("Text Chunk Size", 500, 1500, 1000, 
                          help="Smaller = more precise, Larger = more context")
    
    st.markdown("---")
    st.info("💡 **Tip**: Start by asking: 'What is SKYRIZI used for?'")

def extract_pdf_text(uploaded_file):
    """Extract text from PDF - Simple and reliable"""
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_file_path = tmp_file.name
        
        # Extract text
        text = ""
        with open(tmp_file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            total_pages = len(pdf_reader.pages)
            
            # Show progress
            progress_bar = st.progress(0)
            for i, page in enumerate(pdf_reader.pages):
                text += page.extract_text() + "\n"
                progress_bar.progress((i + 1) / total_pages)
        
        # Clean up
        os.unlink(tmp_file_path)
        return text, total_pages
        
    except Exception as e:
        st.error(f"Error reading PDF: {str(e)}")
        return None, 0

def create_vector_database(text, api_key, chunk_size):
    """Create searchable database from text"""
    try:
        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=200,  # Overlap to maintain context
            length_function=len,
        )
        
        chunks = text_splitter.split_text(text)
        st.write(f"📚 Created {len(chunks)} text chunks for searching")
        
        # Create embeddings (convert text to numbers)
        embeddings = OpenAIEmbeddings(openai_api_key=api_key)
        
        # Create vector database
        with st.spinner("🧠 Creating searchable database..."):
            vectorstore = FAISS.from_texts(chunks, embeddings)
        
        return vectorstore
        
    except Exception as e:
        st.error(f"Error creating database: {str(e)}")
        return None

def ask_question(question, vectorstore, api_key):
    """Ask a question and get an answer"""
    try:
        # Create the AI chain
        llm = OpenAI(temperature=0.1, openai_api_key=api_key)
        
        # Create question-answering system
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
            return_source_documents=True
        )
        
        # Enhanced prompt for medical context
        medical_prompt = f"""
        You are a helpful medical information assistant analyzing the SKYRIZI prescribing information.
        
        Instructions:
        - Answer based ONLY on the provided document
        - Be precise and cite specific information
        - If information is not in the document, clearly state this
        - Always include the medical disclaimer
        - Focus on factual information about dosages, indications, side effects, etc.
        
        Question: {question}
        
        Medical Disclaimer: This information is for educational purposes only. Always consult healthcare professionals for medical advice.
        """
        
        # Get answer
        result = qa_chain({"query": medical_prompt})
        return result['result'], result['source_documents']
        
    except Exception as e:
        st.error(f"Error getting answer: {str(e)}")
        return None, None

# Main application flow
if api_key and uploaded_file:
    
    # Process document (only once)
    if not st.session_state.document_processed:
        st.info("📖 Processing your SKYRIZI document...")
        
        # Extract text
        text, pages = extract_pdf_text(uploaded_file)
        
        if text:
            st.success(f"✅ Successfully extracted text from {pages} pages!")
            
            # Show document stats
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Pages", pages)
            with col2:
                st.metric("Characters", f"{len(text):,}")
            with col3:
                st.metric("Words", f"{len(text.split()):,}")
            
            # Create vector database
            vectorstore = create_vector_database(text, api_key, chunk_size)
            
            if vectorstore:
                st.session_state.vectorstore = vectorstore
                st.session_state.document_processed = True
                st.success("🚀 Ready to answer questions!")
                
                # Show sample questions
                st.markdown("### 💡 Try these sample questions:")
                sample_questions = [
                    "What is SKYRIZI used to treat?",
                    "What is the dosage for Crohn's disease?",
                    "What are the common side effects?",
                    "How is SKYRIZI administered?",
                    "What are the contraindications?"
                ]
                
                for q in sample_questions:
                    if st.button(f"❓ {q}"):
                        st.session_state.messages.append({"role": "user", "content": q})
    
    # Chat interface (only if document is processed)
    if st.session_state.document_processed and st.session_state.vectorstore:
        
        st.markdown("---")
        st.subheader("💬 Ask Questions About SKYRIZI")
        
        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])
        
        # Chat input
        if question := st.chat_input("Ask about dosage, side effects, administration, etc."):
            
            # Add user question
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.write(question)
            
            # Get and display answer
            with st.chat_message("assistant"):
                with st.spinner("🔍 Searching SKYRIZI prescribing information..."):
                    
                    answer, sources = ask_question(
                        question, 
                        st.session_state.vectorstore, 
                        api_key
                    )
                    
                    if answer:
                        st.write(answer)
                        
                        # Show sources
                        if sources:
                            with st.expander("📄 View Source Information"):
                                for i, doc in enumerate(sources):
                                    st.markdown(f"**Source {i+1}:**")
                                    st.markdown(doc.page_content[:300] + "...")
                                    st.markdown("---")
                        
                        # Save to chat history
                        st.session_state.messages.append({"role": "assistant", "content": answer})

else:
    # Instructions for new users
    st.markdown("""
    ## 🚀 Welcome! Let's Get Started
    
    ### Step 1: Get Your OpenAI API Key
    1. Go to [OpenAI Platform](https://platform.openai.com/api-keys)
    2. Sign up or log in
    3. Create a new API key
    4. Copy and paste it in the sidebar ←
    
    ### Step 2: Upload Your SKYRIZI PDF
    - Use the file uploader in the sidebar ←
    - The system will process it automatically
    
    ### Step 3: Start Asking Questions!
    - Ask about dosages, side effects, administration
    - Get instant answers with source citations
    
    ---
    
    ### 🎯 Perfect Questions to Try:
    - **"What conditions does SKYRIZI treat?"**
    - **"What is the recommended dosage for psoriasis?"**
    - **"What are the most common side effects?"**
    - **"How should SKYRIZI be stored?"**
    - **"What are the contraindications?"**
    
    ### 💰 Cost Estimate:
    - This entire project costs ~$3-5 in OpenAI credits
    - Each question costs about $0.01-0.05
    - Perfect for learning and hackathon projects!
    """)
    
    # Show what RTX 3050 can do
    with st.expander("🎮 Your RTX 3050 Setup"):
        st.markdown("""
        **Great choice starting with APIs!**
        
        Your RTX 3050 is perfect for:
        - ✅ Running this chatbot smoothly
        - ✅ Future local AI experiments
        - ✅ Learning AI development
        
        **Why we're using APIs now:**
        - Easier to learn the concepts first
        - No complex GPU setup required
        - Professional-quality results immediately
        
        **Later you can explore:**
        - Local LLaMA models on your RTX 3050
        - Custom fine-tuning
        - Offline operation
        """)

# Footer with helpful info
st.markdown("---")
col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🆘 Having Issues?")
    st.markdown("""
    - **API Error**: Check your OpenAI key and account credits
    - **PDF Not Loading**: Make sure it's a text-based PDF
    - **Slow Responses**: Try reducing chunk size
    """)

with col2:
    st.markdown("### 🏆 Success Tips")
    st.markdown("""
    - **Be Specific**: Ask detailed medical questions
    - **Use Medical Terms**: "dosage", "contraindications", etc.
    - **Check Sources**: Always review the source information
    """)

st.markdown("""
<div style='text-align: center; color: #888;'>
    <p><strong>Healthcare Q&A Assistant</strong> | Built for RMK Hackathon</p>
    <p><em>⚠️ For informational purposes only - Always consult healthcare professionals</em></p>
</div>
""", unsafe_allow_html=True)
