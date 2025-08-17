import streamlit as st
from agno.agent import Agent
from agno.models.openai import OpenAIChat
from dotenv import load_dotenv
import requests
import PyPDF2
from io import BytesIO

# Load environment variables
load_dotenv()

st.title("📚 PDF AI Assistant")

# Input fields
pdf_url = st.text_input(
    "Enter PDF URL:",
    "https://www.iitk.ac.in/esc101/share/downloads/javanotes5.pdf"
)
question = st.text_area("Ask a Question:", "Tell about subroutines with basic example")

if st.button("Ask"):
    if pdf_url and question:
        try:
            with st.spinner("Processing your request..."):
                # Download PDF
                response = requests.get(pdf_url, timeout=30)
                if response.status_code == 200:
                    pdf_file = BytesIO(response.content)
                    pdf_reader = PyPDF2.PdfReader(pdf_file)

                    # Extract text
                    full_text = ""
                    for page in pdf_reader.pages:
                        try:
                            text = page.extract_text()
                            if text:
                                full_text += text
                        except:
                            continue

                    if full_text.strip():
                        # Split text into chunks
                        chunk_size = 8000
                        text_chunks = [full_text[i:i+chunk_size] for i in range(0, len(full_text), chunk_size)]
                        context_text = "\n\n".join(text_chunks[:5])

                        # Create AI agent
                        doc_agent = Agent(
                            name="PDFAssistant",
                            model=OpenAIChat(id="gpt-4o"),
                            instructions=[
                                f"You have access to the following document:\n\n{context_text[:15000]}",
                                "Answer the user's question based only on the provided content.",
                                "Use quotes or references from the document where possible.",
                                "If the content does not answer the question, clearly state that.",
                            ],
                        )

                        # Stream response
                        response_text = ""
                        placeholder = st.empty()
                        for chunk in doc_agent.run(question, stream=True):
                            if hasattr(chunk, 'content') and chunk.content:
                                response_text += chunk.content
                                with placeholder.container():
                                    st.markdown(response_text + "▌")

                        with placeholder.container():
                            st.markdown(response_text)
                    else:
                        st.error("Could not extract text from PDF.")
                else:
                    st.error(f"Failed to download PDF: {response.status_code}")
        except Exception as e:
            st.error(f"Error: {e}")
