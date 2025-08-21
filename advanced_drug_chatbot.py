import streamlit as st
import PyPDF2
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import tempfile
import os
from datetime import datetime
import json
import pickle
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# 🏥 Advanced Multi-Drug Information Chatbot with Gemini AI
# Handles RINVOQ, HUMIRA, SKYRIZI prescribing information

st.set_page_config(
    page_title="Multi-Drug Q&A Assistant (Gemini AI)",
    page_icon="💊",
    layout="wide"
)

st.title("💊 Advanced Drug Information Assistant (Powered by Gemini AI)")
st.markdown("### Ask questions about RINVOQ, HUMIRA, and SKYRIZI prescribing information")

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'vectorstore' not in st.session_state:
    st.session_state.vectorstore = None
if 'processed_docs' not in st.session_state:
    st.session_state.processed_docs = {}
if 'knowledge_base_ready' not in st.session_state:
    st.session_state.knowledge_base_ready = False
if 'embeddings_model' not in st.session_state:
    st.session_state.embeddings_model = None

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Configuration")

    # API Key - try to get from .env first, then user input
    default_api_key = os.getenv('GEMINI_API_KEY', '')
    if default_api_key:
        st.success("✅ Gemini API key loaded from .env file")
        api_key = default_api_key
    else:
        api_key = st.text_input(
            "Gemini API Key", 
            type="password",
            help="Get your key from https://ai.google.dev"
        )

    st.markdown("---")

    # Multiple file upload
    st.subheader("📁 Upload Drug Documents")
    uploaded_files = st.file_uploader(
        "Upload Prescribing Information PDFs", 
        type="pdf",
        accept_multiple_files=True,
        help="Upload RINVOQ, HUMIRA, SKYRIZI PDFs"
    )

    # Settings
    st.markdown("---")
    st.subheader("🔧 AI Settings")

    chunk_size = st.slider("Chunk Size", 800, 1500, 1000, 50)
    chunk_overlap = st.slider("Chunk Overlap", 100, 300, 200, 50)
    temperature = st.slider("AI Creativity", 0.0, 1.0, 0.1, 0.1)

    # Drug categories for better organization
    st.markdown("---")
    st.subheader("💊 Drug Categories")
    drug_categories = {
        "RINVOQ": "JAK Inhibitor - Rheumatoid Arthritis, Psoriatic Arthritis, Atopic Dermatitis",
        "HUMIRA": "TNF Blocker - Multiple Autoimmune Conditions", 
        "SKYRIZI": "IL-23 Antagonist - Psoriasis, Psoriatic Arthritis, Crohn's Disease"
    }

    for drug, description in drug_categories.items():
        st.info(f"**{drug}**: {description}")

@st.cache_resource
def load_embeddings_model():
    """Load sentence transformer model for embeddings"""
    try:
        model = SentenceTransformer('all-MiniLM-L6-v2')
        return model
    except Exception as e:
        st.error(f"Error loading embeddings model: {str(e)}")
        return None

def extract_pdf_with_metadata(uploaded_file):
    """Extract text with metadata for better organization"""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_file_path = tmp_file.name

        text = ""
        metadata = {
            'filename': uploaded_file.name,
            'drug_name': extract_drug_name(uploaded_file.name),
            'pages': 0,
            'sections': []
        }

        with open(tmp_file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            metadata['pages'] = len(pdf_reader.pages)

            for i, page in enumerate(pdf_reader.pages):
                page_text = page.extract_text()
                text += f"[Document: {metadata['drug_name']} - Page {i+1}]\n{page_text}\n\n"

        os.unlink(tmp_file_path)
        return text, metadata

    except Exception as e:
        st.error(f"Error processing {uploaded_file.name}: {str(e)}")
        return None, None

def extract_drug_name(filename):
    """Extract drug name from filename"""
    filename_lower = filename.lower()
    if 'rinvoq' in filename_lower:
        return 'RINVOQ'
    elif 'humira' in filename_lower:
        return 'HUMIRA'
    elif 'skyrizi' in filename_lower:
        return 'SKYRIZI'
    else:
        return filename.split('.')[0].upper()

def create_text_chunks(text, chunk_size, chunk_overlap):
    """Create text chunks manually"""
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        # Try to end at a sentence or paragraph boundary
        if end < len(text):
            last_period = chunk.rfind('.')
            last_newline = chunk.rfind('\n')
            boundary = max(last_period, last_newline)
            if boundary > start + chunk_size // 2:  # Don't make chunks too small
                chunk = text[start:start + boundary + 1]
                end = start + boundary + 1

        chunks.append(chunk.strip())
        start = end - chunk_overlap

        if start >= len(text):
            break

    return chunks

def create_enhanced_vectorstore(documents_data, chunk_size, chunk_overlap):
    """Create enhanced vector database with drug-specific metadata using sentence transformers"""
    try:
        # Load embeddings model
        embeddings_model = load_embeddings_model()
        if not embeddings_model:
            return None

        st.session_state.embeddings_model = embeddings_model

        all_chunks = []
        all_metadatas = []
        all_embeddings = []

        for doc_data in documents_data:
            text = doc_data['text']
            metadata = doc_data['metadata']

            # Create chunks
            chunks = create_text_chunks(text, chunk_size, chunk_overlap)

            # Create embeddings for chunks
            chunk_embeddings = embeddings_model.encode(chunks)

            # Add metadata to each chunk
            for i, (chunk, embedding) in enumerate(zip(chunks, chunk_embeddings)):
                chunk_metadata = {
                    'source': metadata['drug_name'],
                    'filename': metadata['filename'],
                    'chunk_id': i,
                    'total_chunks': len(chunks),
                    'content': chunk
                }
                all_chunks.append(chunk)
                all_metadatas.append(chunk_metadata)
                all_embeddings.append(embedding)

        st.write(f"📚 Created {len(all_chunks)} searchable chunks from {len(documents_data)} documents")

        # Store in a simple dictionary format
        vectorstore = {
            'chunks': all_chunks,
            'metadatas': all_metadatas,
            'embeddings': np.array(all_embeddings)
        }

        return vectorstore

    except Exception as e:
        st.error(f"Error creating knowledge base: {str(e)}")
        return None

def similarity_search(query, vectorstore, k=5):
    """Search for most similar chunks"""
    try:
        if not st.session_state.embeddings_model:
            return []

        # Encode query
        query_embedding = st.session_state.embeddings_model.encode([query])

        # Calculate similarities
        similarities = cosine_similarity(query_embedding, vectorstore['embeddings'])[0]

        # Get top k results
        top_indices = np.argsort(similarities)[::-1][:k]

        results = []
        for idx in top_indices:
            results.append({
                'content': vectorstore['chunks'][idx],
                'metadata': vectorstore['metadatas'][idx],
                'score': similarities[idx]
            })

        return results

    except Exception as e:
        st.error(f"Error in similarity search: {str(e)}")
        return []

def create_medical_prompt(context_chunks, question):
    """Create specialized prompt for Gemini with medical context"""
    context_text = "\n\n".join([chunk['content'] for chunk in context_chunks])

    prompt = f"""
You are an expert medical information assistant analyzing prescribing information for multiple medications.

Available medications in knowledge base: RINVOQ, HUMIRA, SKYRIZI

Context from prescribing information:
{context_text}

Instructions:
1. Answer based ONLY on the provided prescribing information above
2. Clearly identify which medication(s) you're discussing
3. Provide specific dosage information when asked
4. Include relevant warnings and contraindications
5. If comparing medications, use only the provided information
6. If information is not available in the context, clearly state this
7. Always include the medical disclaimer at the end
8. Be precise and factual
9. Use bullet points for clarity when appropriate

Question: {question}

Please provide a detailed answer following the format:
- Start with the relevant medication name(s)
- Provide specific, accurate information
- Include any relevant warnings or contraindications
- End with the medical disclaimer

Medical Disclaimer: This information is from prescribing information for educational purposes only. Always consult healthcare professionals for medical advice, diagnosis, or treatment decisions.
"""

    return prompt

def get_gemini_response(question, vectorstore, api_key, temperature):
    """Get response from Gemini AI with RAG context"""
    try:
        # Configure Gemini
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-1.5-flash')

        # Search for relevant chunks
        relevant_chunks = similarity_search(question, vectorstore, k=5)

        if not relevant_chunks:
            return "I couldn't find relevant information in the uploaded documents. Please make sure you've uploaded the prescribing information PDFs.", []

        # Create prompt with context
        prompt = create_medical_prompt(relevant_chunks, question)

        # Generate response
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=temperature,
                max_output_tokens=1000,
            )
        )

        return response.text, relevant_chunks

    except Exception as e:
        st.error(f"Error getting Gemini response: {str(e)}")
        return None, None

def display_source_analysis(sources):
    """Display enhanced source information"""
    if not sources:
        return

    st.markdown("### 📄 Source Analysis")

    # Group sources by medication
    sources_by_drug = {}
    for chunk in sources:
        drug = chunk['metadata'].get('source', 'Unknown')
        if drug not in sources_by_drug:
            sources_by_drug[drug] = []
        sources_by_drug[drug].append(chunk)

    # Display by medication
    for drug, chunks in sources_by_drug.items():
        with st.expander(f"📊 {drug} - {len(chunks)} relevant sections (similarity scores)"):
            for i, chunk in enumerate(chunks):
                score = chunk.get('score', 0)
                st.markdown(f"**Section {i+1}** (Similarity: {score:.3f})")
                st.markdown(chunk['content'][:400] + "...")
                st.markdown("---")

# Main application logic
if api_key and uploaded_files:

    if not st.session_state.knowledge_base_ready:
        st.info("📖 Processing uploaded documents...")

        documents_data = []
        processing_progress = st.progress(0)

        for i, uploaded_file in enumerate(uploaded_files):
            st.write(f"Processing: {uploaded_file.name}")

            text, metadata = extract_pdf_with_metadata(uploaded_file)
            if text and metadata:
                documents_data.append({
                    'text': text,
                    'metadata': metadata
                })
                st.session_state.processed_docs[metadata['drug_name']] = metadata

            processing_progress.progress((i + 1) / len(uploaded_files))

        if documents_data:
            # Show processing summary
            st.success(f"✅ Successfully processed {len(documents_data)} documents!")

            # Display document statistics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Documents", len(documents_data))
            with col2:
                total_pages = sum(doc['metadata']['pages'] for doc in documents_data)
                st.metric("Total Pages", total_pages)
            with col3:
                total_chars = sum(len(doc['text']) for doc in documents_data)
                st.metric("Total Characters", f"{total_chars:,}")

            # Create enhanced vector database
            vectorstore = create_enhanced_vectorstore(
                documents_data, chunk_size, chunk_overlap
            )

            if vectorstore:
                st.session_state.vectorstore = vectorstore
                st.session_state.knowledge_base_ready = True
                st.success("🚀 Enhanced knowledge base ready with Gemini AI!")

                # Show processed medications
                st.markdown("### 💊 Available Medications:")
                for drug_name, metadata in st.session_state.processed_docs.items():
                    st.info(f"**{drug_name}** - {metadata['pages']} pages from {metadata['filename']}")

    # Chat interface
    if st.session_state.knowledge_base_ready:
        st.markdown("---")
        st.subheader("💬 Ask About Drug Information")

        # Suggested questions organized by category
        st.markdown("### 💡 Try These Questions:")

        question_categories = {
            "Dosage & Administration": [
                "What is the dosage for RINVOQ in rheumatoid arthritis?",
                "How is HUMIRA administered for Crohn's disease?",
                "What is the maintenance dose for SKYRIZI?"
            ],
            "Indications & Uses": [
                "What conditions does RINVOQ treat?",
                "Compare the indications for HUMIRA vs SKYRIZI",
                "Which drug is used for psoriatic arthritis?"
            ],
            "Side Effects & Safety": [
                "What are the common side effects of HUMIRA?",
                "What are the contraindications for RINVOQ?",
                "Compare the safety profiles of all three drugs"
            ],
            "Drug Interactions": [
                "What are the drug interactions for SKYRIZI?",
                "Can HUMIRA be used with other immunosuppressants?",
                "What medications should be avoided with RINVOQ?"
            ]
        }

        cols = st.columns(len(question_categories))
        for i, (category, questions) in enumerate(question_categories.items()):
            with cols[i]:
                st.markdown(f"**{category}**")
                for question in questions:
                    if st.button(question, key=f"q_{hash(question)}"):
                        st.session_state.messages.append({"role": "user", "content": question})

        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])

        # Chat input
        if question := st.chat_input("Ask about dosage, indications, side effects, drug interactions..."):

            # Add user question
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.write(question)

            # Get and display answer
            with st.chat_message("assistant"):
                with st.spinner("🔍 Searching prescribing information with Gemini AI..."):

                    answer, sources = get_gemini_response(
                        question, 
                        st.session_state.vectorstore, 
                        api_key,
                        temperature
                    )

                    if answer:
                        st.write(answer)

                        # Enhanced source display
                        display_source_analysis(sources)

                        # Save to chat history
                        st.session_state.messages.append({"role": "assistant", "content": answer})

else:
    # Welcome screen with instructions
    st.markdown("""
    ## 🎯 Multi-Drug Information Assistant (Gemini AI Powered)

    ### What This App Does:
    - **Analyzes** RINVOQ, HUMIRA, and SKYRIZI prescribing information
    - **Answers** questions about dosage, administration, side effects using **Google Gemini AI**
    - **Compares** medications when asked
    - **Provides** source citations with similarity scores
    - **Uses RAG** (Retrieval Augmented Generation) for accurate responses

    ### 🚀 Quick Start:
    1. **Your Gemini API key** should already be loaded from .env file ✅
    2. **Upload the three PDF files** provided in your dataset
    3. **Start asking questions** about the medications

    ### 💡 Perfect for Advanced Healthcare AI:
    - ✅ Drug information extraction with Gemini AI
    - ✅ Advanced Q&A functionality 
    - ✅ Multiple document support with RAG
    - ✅ Medical context awareness
    - ✅ Semantic search with similarity scores
    - ✅ Source citation and analysis

    ### 🎪 Demo Questions You Can Try:
    """)

    demo_questions = [
        "What are the differences between RINVOQ, HUMIRA, and SKYRIZI?",
        "Which medication is best for rheumatoid arthritis?",
        "Compare the dosing schedules for all three drugs",
        "What are the contraindications for each medication?",
        "Which drug has the most drug interactions?"
    ]

    for i, q in enumerate(demo_questions, 1):
        st.markdown(f"**{i}.** {q}")

# Enhanced footer with Gemini AI info
st.markdown("---")
st.markdown("""
<div style='text-align: center; padding: 20px; background-color: #f0f2f6; border-radius: 10px;'>
    <h3>🚀 Advanced Healthcare AI with Gemini</h3>
    <p><strong>Drug Information Q&A Chatbot with RAG</strong></p>
    <p>Built with: Google Gemini AI • Sentence Transformers • RAG • Streamlit</p>
    <p><em>⚠️ For educational/hackathon purposes only - Always consult healthcare professionals</em></p>
</div>
""", unsafe_allow_html=True)