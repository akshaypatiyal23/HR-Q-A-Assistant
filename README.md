💼 Resume Q&A Assistant

Upload a resume, paste your Cohere API key, and ask questions about it in plain English. The app finds the most relevant parts of the document using semantic search, then has a language model write a grounded answer with page-level sources.

✨ Features
Ask in natural language. Questions like "What is the candidate's work experience?" are matched by meaning, not exact keywords.
Upload any PDF. Drop in a resume or HR document from the sidebar, or use the default file in the project folder.
Answers with sources. Every response lists the page numbers it drew from.
Follow-up questions. Recent messages are sent along, so you can ask "what about his second job?" and get a sensible reply.
Bring your own key. Enter your Cohere API key in the sidebar. Nothing is hardcoded.
Tunable retrieval. Adjust how many chunks are used and how strict the relevance filter is.
Clean chat UI. A gradient header, chat bubbles, sample questions, and a layout that works on phones.
🧠 How It Works
PDF ──► split into chunks ──► embed each chunk ──► FAISS index
                                                        │
Question ──► embed ──► find closest chunks ◄────────────┘
                              │
                              ▼
                 Cohere LLM writes the answer
                 using only those chunks
Load: PyPDFLoader extracts the text of each page.
Chunk: RecursiveCharacterTextSplitter splits the text into 500-character pieces with 100 characters of overlap.
Embed: all-MiniLM-L6-v2 (Sentence Transformers) converts each chunk into a 384-dimensional vector.
Index: FAISS stores the vectors for fast nearest-neighbor search.
Retrieve: The question is embedded the same way, and the closest chunks are returned if they pass the relevance threshold.
Generate: Cohere's command-a-03-2025 model answers using only the retrieved context.
🛠️ Tech Stack
Component	Tool
UI	Streamlit
PDF parsing	LangChain Community (PyPDFLoader)
Text splitting	LangChain Text Splitters
Embeddings	Sentence Transformers (all-MiniLM-L6-v2)
Vector search	FAISS (faiss-cpu)
LLM	Cohere Chat API (command-a-03-2025)
📁 Project Structure
resume-qa/
├── chat_loa.py        # Streamlit application
├── Rhea_resume.pdf    # Optional default document
└── README.md
🚀 Getting Started
Prerequisites
Python 3.9 to 3.12
A Cohere API key from dashboard.cohere.com
1. Clone or download the project
bash
cd resume-qa
2. Create and activate a virtual environment

macOS / Linux

bash
python3 -m venv venv
source venv/bin/activate

Windows

bash
python -m venv venv
venv\Scripts\activate
3. Install dependencies
bash
pip install streamlit pandas numpy faiss-cpu sentence-transformers cohere langchain-community langchain-text-splitters pypdf

Intel Mac note: if faiss-cpu fails to install, try pip install faiss-cpu==1.7.4 --only-binary=:all:. If PyTorch reports a NumPy conflict, pin numpy<2.

4. Run the app
bash
streamlit run chat_loa.py

Open http://localhost:8501 in your browser.

5. Use it
Paste your Cohere API key into the sidebar. You can also set it beforehand with export COHERE_API_KEY="your_key".
Upload a PDF, or leave the upload empty to use Rhea_resume.pdf if it's in the folder.
Ask a question or click one of the sample questions.
⚙️ Configuration
Setting	Where	Default	Purpose
Cohere API key	Sidebar or COHERE_API_KEY env var	None	Authenticates LLM calls
Chunks to retrieve	Sidebar slider	3	How many chunks are sent to the model
Relevance threshold	Sidebar slider	2.0	Maximum L2 distance; lower is stricter
Chunk size / overlap	RecursiveCharacterTextSplitter	500 / 100	Controls chunk granularity
COHERE_MODEL	Top of file	command-a-03-2025	Change to any Cohere chat model
EMBED_MODEL	Top of file	all-MiniLM-L6-v2	Change to any Sentence Transformers model

The distance caption under each answer shows the closest match's score next to the threshold, which makes tuning straightforward.

🔍 Troubleshooting
Problem	Fix
"Could not process this document"	The PDF may be scanned. Run it through OCR first, or use a text-based PDF.
Every question says "couldn't find anything"	Raise the relevance threshold in the sidebar until the best-match distance passes it.
Page stays on "Connecting"	Check the terminal for errors. The first run downloads the embedding model (about 90 MB).
"The Cohere API key was rejected"	Check the key, or generate a new one in the Cohere dashboard.
Segmentation fault on Intel Mac	The app sets KMP_DUPLICATE_LIB_OK and single-threaded OpenMP to avoid the PyTorch/FAISS conflict.
🔐 Security Notes
Never commit your API key to version control. Use the sidebar or an environment variable.
If a key was ever pasted into a shared file, revoke it in the Cohere dashboard and create a new one.
Uploaded files are processed in a temporary file that is deleted right after loading.
🗺️ Roadmap
[ ] Support for .docx and .txt uploads
[ ] OCR for scanned PDFs
[ ] Source highlighting in the original document
[ ] Persistent index storage between sessions
[ ] Multi-document search
🙏 Acknowledgements

Built with Streamlit, LangChain, Sentence Transformers, FAISS, and Cohere.
