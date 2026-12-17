# AI PDF Summarizer and Question Answering Assistant

An AI-powered web application that allows users to upload PDF documents, generate summaries, and ask questions about their document content. The application uses Retrieval-Augmented Generation (RAG) to retrieve relevant information and generate answers using Google Gemini.

## 1. Project Overview

Reading lengthy PDF documents and finding specific information can be time-consuming.

The AI PDF Assistant simplifies this process by allowing users to upload a PDF, generate summaries in different formats, and interact with the document through a question-answering interface.

It uses text embeddings and FAISS for semantic search and Google Gemini for AI-generated summaries and answers.

## 2. Features

- **PDF Upload:** Upload text-based PDF documents.
- **Text Extraction:** Extract text from PDF pages using PyPDF.
- **Text Chunking:** Divide extracted text into smaller, overlapping passages.
- **Text Embeddings:** Convert text passages into numerical vectors using Sentence Transformers.
- **Semantic Search:** Use FAISS to find relevant passages based on user questions.
- **AI Summarization:** Generate brief overviews, structured summaries, and study notes.
- **Question Answering:** Ask questions about the uploaded PDF and receive answers based on its content.
- **Source Highlighting:** Display the retrieved passages used to generate answers.
- **Chat History:** Maintain conversation history during the current session.
- **Download Options:** Download generated summaries, chat conversations, and extracted PDF text.
- **Dark Mode:** Switch between light and dark themes.
- **Sample Documents:** Try the application with built-in AI and machine learning sample PDFs.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application interface |
| PyPDF | Extract text from PDF documents |
| Sentence Transformers | Generate text embeddings |
| all-MiniLM-L6-v2 | Pre-trained embedding model |
| FAISS | Semantic similarity search and vector indexing |
| Google Gemini API | Generate summaries and answers |
| NumPy | Handle numerical embedding data |
| python-dotenv | Load API credentials from environment variables |

## 4. How the Project Works

The application follows these steps:

1. **PDF Upload:** The user uploads a PDF document.
2. **Text Extraction:** PyPDF extracts the document's text.
3. **Text Chunking:** The extracted text is divided into smaller overlapping passages.
4. **Embedding Generation:** Sentence Transformers converts each passage into a numerical vector.
5. **FAISS Indexing:** FAISS stores the vectors to support similarity search.
6. **Question Processing:** The user's question is also converted into an embedding.
7. **Information Retrieval:** FAISS retrieves the most relevant passages from the document.
8. **Answer Generation:** The retrieved passages and question are sent to Google Gemini.
9. **AI Response:** Gemini generates an answer based on the retrieved PDF content.

## 5. Retrieval-Augmented Generation (RAG)

RAG stands for Retrieval-Augmented Generation.

It combines two main processes:

- **Retrieval:** Finding relevant information from the uploaded PDF using embeddings and FAISS.
- **Generation:** Using Google Gemini to generate an answer based on the retrieved information.

This helps the application provide document-based answers instead of relying only on the language model's general knowledge.

## 6. Project Folder Structure

```text
AI_PDF_Assistant/
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
│
├── samples/
│   ├── intro_to_machine_learning.pdf
│   ├── deep_learning_and_neural_networks.pdf
│   └── transformers_and_llms.pdf
│
└── .streamlit/
    └── config.toml
```

Note: The samples folder is optional. It contains example PDFs used by the built-in sample document feature. The `.streamlit/config.toml` file is optional for Streamlit theme configuration.


## 7. Requirements

The project uses the following Python libraries:

```text
streamlit
google-genai
pypdf
sentence-transformers
faiss-cpu
python-dotenv
numpy
```

## 8. Limitations

- The application currently supports text-based PDFs. Scanned PDFs requiring OCR are not supported.
- Summary generation uses up to the first 60,000 characters of the extracted document.
- Chat history is maintained during the current application session and is not permanently stored.
- AI-generated answers depend on the quality and availability of the extracted document text.
- A working internet connection and a valid Gemini API key are required for AI-generated summaries and answers.

## 9. Future Enhancements

- Add OCR support for scanned PDF documents.
- Support additional document formats such as DOCX and TXT.
- Add permanent storage for chat history.
- Support multiple PDF documents in a single conversation.
- Improve document retrieval and answer evaluation.

## 10. Conclusion

The AI PDF Summarizer and Question Answering Assistant demonstrates how Generative AI, embeddings, semantic search, and Retrieval-Augmented Generation can be combined to make document analysis easier.

The project provides an interactive way to summarize documents, retrieve relevant information, and answer questions based on uploaded PDF content.