import os
import streamlit as st
import pandas as pd
from PyPDF2 import PdfReader
from langchain_openai import ChatOpenAI  # Updated import
from langchain.agents import initialize_agent, Tool, AgentType
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import ChatPromptTemplate
from langchain.document_loaders import TextLoader
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter  # Improved splitter
from fpdf import FPDF
from io import BytesIO
import json
import requests
import base64

# --- Configuration ---
# Set OpenAI API Key (replace with your own or use environment variables)
# It's highly recommended to use environment variables for sensitive keys.
# Example: os.environ['OPENAI_API_KEY'] = st.secrets["openai_api_key"]
os.environ['OPENAI_API_KEY'] = "YOUR_API_KEY"  # Replace with your actual API key

# Model configuration
LLM_MODEL = "gpt-4o"  # Consider using newer models like gpt-4o for better performance
TEXT_SPLITTER_CHUNK_SIZE = 2000  # Increased chunk size for potentially longer PDFs
TEXT_SPLITTER_CHUNK_OVERLAP = 200  # Added overlap for better context retention

# --- Helper Functions ---

def get_base64_image(image_path):
    """Reads an image file and returns its base64 encoded string."""
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode()
    except FileNotFoundError:
        st.warning(f"Background image not found at '{image_path}'. Please ensure the image exists.")
        return None
    except Exception as e:
        st.error(f"Error loading background image: {e}")
        return None

def set_background(image_base64):
    """Applies a background image to the Streamlit app using CSS."""
    if image_base64:
        page_bg_img = f"""
        <style>
        .stApp {{
            background: url("data:image/png;base64,{image_base64}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            color: white;
        }}
        /* More refined styling for better UI */
        .stTextInput > div > div > input, .stTextArea > div > textarea {{
            background-color: rgba(255, 255, 255, 0.8);
            color: #333; /* Darker text for better readability */
            border-radius: 8px;
            border: 1px solid #ccc;
            padding: 10px;
        }}
        .stFileUploader > label {{
            background-color: #4C4C6D;
            color: white;
            border-radius: 10px;
            border: none;
            padding: 10px 20px;
            font-size: 16px;
            cursor: pointer;
        }}
        .stButton > button {{
            background-color: #4C4C6D;
            color: white;
            border-radius: 10px;
            border: none;
            padding: 10px 20px;
            font-size: 16px;
            transition: background-color 0.3s ease;
        }}
        .stButton > button:hover {{
            background-color: #6A5ACD;
        }}
        .stSlider > div {{
            background-color: transparent;
        }}
        h1, h2, h3, h4, h5, h6, p, span, div, label {{
            color: white !important; /* Ensure text is white */
        }}
        .block-container {{
            padding-top: 5rem;
            padding-bottom: 5rem;
        }}
        /* Styling for the main content area to ensure readability */
        .main .block-container {{
            background-color: rgba(0, 0, 0, 0.5); /* Semi-transparent dark background */
            padding: 30px;
            border-radius: 15px;
            backdrop-filter: blur(5px); /* Blurs the background image */
        }}
        </style>
        """
        st.markdown(page_bg_img, unsafe_allow_html=True)

def extract_text_from_pdf(pdf_file_obj):
    """Extracts text from a PDF file object using PyPDF2."""
    try:
        reader = PdfReader(pdf_file_obj)
        text = "".join([page.extract_text() or "" for page in reader.pages])
        if not text.strip():
            return "The PDF appears to be empty or contains only images/scanned content which is not readable."
        return text
    except Exception as e:
        st.error(f"Error extracting text from PDF: {e}")
        return None

def summarize_document(text):
    """Summarizes the provided text using an LLM."""
    try:
        llm = ChatOpenAI(model=LLM_MODEL, temperature=0.3)  # Slightly increased temperature for more varied summaries
        prompt = ChatPromptTemplate.from_template(
            "You are an expert summarizer. Provide a concise and informative summary of the following text:\n\n{text}"
        )
        # Using the new runnable interface for potentially better performance and flexibility
        chain = prompt | llm
        summary = chain.invoke({"text": text})
        return summary.content
    except Exception as e:
        st.error(f"Error during document summarization: {e}")
        return None

def answer_question_on_document(text, question):
    """Answers a specific question based on the provided text."""
    try:
        llm = ChatOpenAI(model=LLM_MODEL, temperature=0.1) # Lower temperature for factual answers
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=TEXT_SPLITTER_CHUNK_SIZE,
            chunk_overlap=TEXT_SPLITTER_CHUNK_OVERLAP,
            length_function=len
        )
        docs = [Document(page_content=text)]
        split_docs = text_splitter.split_documents(docs)

        chain = load_qa_chain(llm, chain_type="stuff")
        answer = chain.run(input_documents=split_docs, question=question)
        return answer
    except Exception as e:
        st.error(f"Error during question answering: {e}")
        return None

def search_keyword_in_document(text, keyword):
    """Finds and returns lines containing the specified keyword in the text."""
    try:
        lines = text.split('\n')
        occurrences = [line.strip() for line in lines if keyword.lower() in line.lower()]
        return occurrences
    except Exception as e:
        st.error(f"Error during keyword search: {e}")
        return None

def analyze_dataset(file_obj, file_type, user_query):
    """Analyzes a dataset (CSV, XLSX, JSON) using LangChain's agent capabilities."""
    try:
        if file_type == "csv":
            df = pd.read_csv(file_obj)
        elif file_type == "xlsx":
            df = pd.read_excel(file_obj)
        elif file_type == "json":
            df = pd.read_json(file_obj)
        else:
            raise ValueError("Unsupported file type for dataset analysis.")

        # Use a more descriptive tool description
        tools = [
            Tool(
                name="Dataset Analyzer",
                func=lambda query: str(df.query(query)) if query else df.to_string(),
                description="Useful for answering questions about the dataset. Input should be a pandas query or an empty string to get the whole dataset."
            )
        ]

        llm = ChatOpenAI(model=LLM_MODEL, temperature=0.5) # Moderate temperature for creative insights
        agent = initialize_agent(
            tools,
            llm,
            agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            verbose=True,
            handle_parsing_errors=True # Gracefully handles potential errors in agent's thought process
        )

        # Construct a prompt that includes the dataframe and the user's query
        response = agent.run(f"Here's the dataset:\n{df.to_string()}\n\nUser question: {user_query}")
        return response
    except Exception as e:
        st.error(f"Error analyzing dataset: {e}")
        return None

def export_summary_to_pdf(summary_text, filename="research_summary.pdf"):
    """Exports a given text summary to a PDF file."""
    try:
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        # Add a title to the PDF
        pdf.set_font("Arial", 'B', 16)
        pdf.cell(200, 10, txt="Research Summary", ln=1, align='C')
        pdf.ln(10) # Add some space after the title

        pdf.set_font("Arial", size=12)
        # Write the summary text, handling newlines
        pdf.multi_cell(0, 10, summary_text.encode('latin-1', 'replace').decode('latin-1'))
        
        # Save the PDF to a BytesIO object for download
        pdf_output = BytesIO()
        pdf.output(pdf_output)
        pdf_output.seek(0) # Rewind the buffer to the beginning

        st.download_button(
            label="Download Summary as PDF",
            data=pdf_output,
            file_name=filename,
            mime="application/pdf"
        )
        return True
    except Exception as e:
        st.error(f"Error exporting to PDF: {e}")
        return False

# --- Streamlit App Layout and Logic ---

def main():
    st.set_page_config(
        page_title="AI Research Assistant",
        page_icon=":brain:",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # --- Background Image Setup ---
    background_image_path = "background.jpg"  # Ensure this image exists in the same directory or provide a full path
    image_base64 = get_base64_image(background_image_path)
    set_background(image_base64)

    # --- Title and Introduction ---
    st.title("AI Research Assistant :brain:")
    st.markdown("<h2 style='text-align: center; color: #e0e0e0;'>Analyze Documents 📄, Datasets 📊, and More with Advanced AI</h2>", unsafe_allow_html=True)
    st.markdown("---")

    # --- File Upload and User Inputs ---
    col1, col2 = st.columns([2, 1]) # Adjust column widths as needed

    with col1:
        uploaded_file = st.file_uploader(
            "Upload a document (PDF) or dataset (CSV, XLSX, JSON)",
            type=["pdf", "csv", "xlsx", "json"],
            help="Drag and drop your file here or click to upload."
        )

    with col2:
        user_query = st.text_input(
            "Ask a question about the uploaded file:",
            placeholder="e.g., What are the key findings? What is the average sales?",
            key="user_query_input"
        )
        keyword_search = st.text_input(
            "Or search for a specific keyword:",
            placeholder="e.g., 'conclusion', 'revenue'",
            key="keyword_search_input"
        )

    # --- Processing Logic ---
    if uploaded_file:
        file_name = uploaded_file.name
        file_type = file_name.split(".")[-1].lower()
        file_content_for_analysis = None

        if file_type == "pdf":
            st.subheader("PDF Analysis")
            with st.spinner("Extracting text from PDF..."):
                file_content_for_analysis = extract_text_from_pdf(uploaded_file)

            if file_content_for_analysis and file_content_for_analysis != "The PDF appears to be empty or contains only images/scanned content which is not readable.":
                st.success(f"Successfully processed '{file_name}'.")

                # Display summary (always)
                with st.expander("View Summary"):
                    with st.spinner("Generating summary..."):
                        summary = summarize_document(file_content_for_analysis)
                    if summary:
                        st.write(summary)
                        if st.button("Export Summary", key="export_pdf_button"):
                            export_summary_to_pdf(summary)

                # Answer question if provided
                if user_query:
                    st.subheader("Answer to your question:")
                    with st.spinner("Finding answer..."):
                        answer = answer_question_on_document(file_content_for_analysis, user_query)
                    if answer:
                        st.markdown(f"<p style='font-size: 16px;'>{answer}</p>", unsafe_allow_html=True)

                # Search for keyword if provided
                if keyword_search:
                    st.subheader(f"Keyword Search: '{keyword_search}'")
                    with st.spinner("Searching for keywords..."):
                        occurrences = search_keyword_in_document(file_content_for_analysis, keyword_search)
                    if occurrences:
                        st.success(f"Found {len(occurrences)} occurrence(s):")
                        for i, occ in enumerate(occurrences):
                            st.markdown(f"{i+1}. {occ}")
                    else:
                        st.markdown("<p style='text-align: center;'>No occurrences found.</p>", unsafe_allow_html=True)
            elif file_content_for_analysis: # Handle empty PDF case
                st.warning(file_content_for_analysis)
            else: # Handle extraction error
                st.error("Could not process the PDF. Please try again or check the file.")

        elif file_type in ["csv", "xlsx", "json"]:
            st.subheader("Dataset Analysis")
            with st.spinner(f"Processing {file_name}..."):
                # Pass the file object directly to the analysis function
                insights = analyze_dataset(uploaded_file, file_type, user_query)
            
            if insights:
                st.success(f"Analysis complete for '{file_name}'.")
                st.subheader("Analysis Results:")
                st.markdown(f"<p style='font-size: 16px;'>{insights}</p>", unsafe_allow_html=True)
            else:
                st.error(f"Could not analyze the dataset '{file_name}'. Please check the file format and your query.")
        
        else:
            st.error("Unsupported file type. Please upload a PDF, CSV, Excel, or JSON file.")

    else:
        st.info("Please upload a file to get started.")

if __name__ == "__main__":
    main()