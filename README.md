# AI Resume Analyzer Pro

Analyze resumes against job descriptions with AI. This Streamlit app extracts text from PDFs, semantically matches skills, and generates actionable suggestions plus a downloadable PDF report.

##  Features
- Smart PDF parsing (PyMuPDF)
- AI semantic matching (Sentence Transformers)
- NLP-powered skill extraction (spaCy)
- Match score with matched/missing/weak skills
- One-click PDF report generation
- Optional Gemini chat coach (if GEMINI_API_KEY is provided)

##  Prerequisites
- Python 3.8+ (3.9–3.11 recommended)
- pip
- 4GB+ RAM (first run downloads models)
- Internet access (initial model downloads)

##  Quickstart
### 1) Clone
`ash
git clone https://github.com/abheeshakespeare/AI-Resume-Analyzer.git
cd AI-Resume-Analyzer
`

### 2) Create and activate a virtual environment
Windows (PowerShell):
`powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
`

macOS/Linux:
`ash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
`

### 3) Install dependencies
Option A – One command installer:
`ash
python scripts/install_dependencies.py
`

Option B – Manual install:
`ash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
`
Notes:
- For GPU PyTorch, follow install instructions from the PyTorch website for your OS/CUDA.
- On Windows, ensure the .venv is activated and pip is up to date.

### 4) Run the app
`ash
streamlit run app.py
`
Open http://localhost:8501 in your browser.


### 5.) Setup .env File
.env file:
GEMINI_API_KEY=your_api_key_here
`

##  Using the analyzer
1. Upload a PDF resume (1–2 pages recommended)
2. Provide a job description (paste text or upload PDF)
3. Click Analyze Resume
4. Review match score, matched/missing/weak skills, and suggestions
5. Download the PDF report



##  Troubleshooting
- spaCy model missing or load errors
  - Run: python -m spacy download en_core_web_sm --force
- PyMuPDF (fitz) errors
  - Run: pip install --upgrade PyMuPDF
- Torch install issues
  - Install CPU or CUDA build following the PyTorch site instructions
- Streamlit not found
  - Activate the virtual environment and reinstall requirements
- Port already in use
  - streamlit run app.py --server.port 8502
- Models download each run
  - First run downloads models; subsequent runs are cached


