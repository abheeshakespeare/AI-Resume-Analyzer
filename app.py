import streamlit as st
import fitz  # PyMuPDF
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import spacy
import re
from typing import List, Dict, Tuple, Optional
import io
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.colors import red, green, blue, black, grey
from reportlab.lib import colors
import base64
import os
import logging
from datetime import datetime
import traceback
import json
import uuid
from pathlib import Path
from html import escape
import streamlit.components.v1 as components
import google.generativeai as genai
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configure Streamlit page
st.set_page_config(
    page_title="AI Resume Analyzer Pro",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load .env at startup so GEMINI_API_KEY in project root is picked up
load_dotenv()

# Custom CSS for mobile responsiveness and better UI
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        border-left: 4px solid #667eea;
        margin: 1rem 0;
    }
    
    .skill-tag {
        display: inline-block;
        background: #f0f2f6;
        color: #333;
        padding: 0.3rem 0.8rem;
        margin: 0.2rem;
        border-radius: 15px;
        font-size: 0.9rem;
    }
    
    .matched-skill {
        background: #d4edda;
        color: #155724;
        border: 1px solid #c3e6cb;
    }
    
    .missing-skill {
        background: #f8d7da;
        color: #721c24;
        border: 1px solid #f5c6cb;
    }
    
    .suggestion-box {
        background: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    
    @media (max-width: 768px) {
        .main-header h1 {
            font-size: 1.5rem;
        }
        .metric-card {
            padding: 1rem;
        }
    }
</style>
""", unsafe_allow_html=True)

class ResumeAnalyzer:
    """Main class for resume analysis functionality."""
    
    def __init__(self):
        """Initialize the analyzer with required models."""
        self.sentence_model = None
        self.nlp = None
        # Load and assign cached models so instance has working references
        loaded_sentence_model, loaded_nlp = self.load_models()
        self.sentence_model = loaded_sentence_model
        self.nlp = loaded_nlp
    
    @st.cache_resource
    def load_models(_self):
        """Load and cache the required ML models."""
        try:
            # Load sentence transformer model
            sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            logger.info("Sentence transformer model loaded successfully")
            
            # Load spaCy model
            try:
                nlp = spacy.load("en_core_web_sm")
                logger.info("SpaCy model loaded successfully")
            except OSError:
                st.warning("📦 Installing required language model...")
                import subprocess
                result = subprocess.run(
                    ["python", "-m", "spacy", "download", "en_core_web_sm"],
                    capture_output=True,
                    text=True
                )
                if result.returncode == 0:
                    nlp = spacy.load("en_core_web_sm")
                    st.success("✅ Language model installed successfully!")
                else:
                    st.error("❌ Failed to install language model. Please install manually.")
                    return None, None
            
            return sentence_model, nlp
            
        except Exception as e:
            logger.error(f"Error loading models: {str(e)}")
            st.error(f"❌ Error loading AI models: {str(e)}")
            return None, None
    
    def extract_text_from_pdf(self, pdf_file) -> Dict[str, str]:
        """
        Extract text from PDF with enhanced formatting preservation.
        Returns structured text with sections identified.
        """
        try:
            # Reset file pointer
            pdf_file.seek(0)
            pdf_document = fitz.open(stream=pdf_file.read(), filetype="pdf")
            
            full_text = ""
            sections = {
                'contact': '',
                'summary': '',
                'experience': '',
                'education': '',
                'skills': '',
                'projects': '',
                'other': ''
            }
            
            for page_num in range(len(pdf_document)):
                page = pdf_document.load_page(page_num)
                
                # Extract text blocks with position information
                blocks = page.get_text("dict")
                page_text = ""
                
                for block in blocks["blocks"]:
                    if "lines" in block:
                        for line in block["lines"]:
                            line_text = ""
                            for span in line["spans"]:
                                text = span["text"].strip()
                                if text:
                                    # Preserve formatting indicators
                                    if span["flags"] & 2**4:  # Bold
                                        text = f"**{text}**"
                                    line_text += text + " "
                            
                            if line_text.strip():
                                page_text += line_text.strip() + "\n"
                
                full_text += page_text + "\n\n"
            
            pdf_document.close()
            
            # Identify sections using common patterns
            sections = self._identify_sections(full_text)
            
            return {
                'full_text': full_text.strip(),
                'sections': sections
            }
            
        except Exception as e:
            logger.error(f"Error extracting PDF text: {str(e)}")
            raise Exception(f"Failed to extract text from PDF: {str(e)}")
    
    def _identify_sections(self, text: str) -> Dict[str, str]:
        """Identify different sections in the resume text."""
        sections = {
            'contact': '',
            'summary': '',
            'experience': '',
            'education': '',
            'skills': '',
            'projects': '',
            'other': ''
        }
        
        # Section patterns
        section_patterns = {
            'contact': r'(contact|phone|email|address|linkedin)',
            'summary': r'(summary|objective|profile|about)',
            'experience': r'(experience|employment|work|career|professional)',
            'education': r'(education|academic|degree|university|college)',
            'skills': r'(skills|technical|technologies|tools|competencies)',
            'projects': r'(projects|portfolio|achievements|accomplishments)'
        }
        
        lines = text.split('\n')
        current_section = 'other'
        
        for line in lines:
            line_lower = line.lower().strip()
            
            # Check if line is a section header
            for section, pattern in section_patterns.items():
                if re.search(pattern, line_lower) and len(line.strip()) < 50:
                    current_section = section
                    break
            
            # Add content to current section
            if line.strip():
                sections[current_section] += line + '\n'
        
        return sections
    
    def preprocess_text(self, text: str, preserve_keywords: bool = True) -> str:
        """Clean and preprocess text while preserving important keywords."""
        if not text:
            return ""
        
        try:
            # Basic cleaning
            text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
            text = re.sub(r'[^\w\s\.\-\+\#]', ' ', text)  # Keep alphanumeric and common symbols
            
            if not preserve_keywords:
                # Process with spaCy for lemmatization and stop word removal
                doc = self.nlp(text)
                processed_tokens = []
                
                for token in doc:
                    if (not token.is_stop and 
                        not token.is_punct and 
                        len(token.text) > 2 and
                        token.text.lower() not in ['page', 'resume', 'cv']):
                        processed_tokens.append(token.lemma_.lower())
                
                return ' '.join(processed_tokens)
            
            return text.strip()
            
        except Exception as e:
            logger.error(f"Error in text preprocessing: {str(e)}")
            return text.strip()
    
    def extract_skills_and_keywords(self, text: str, sections: Dict[str, str]) -> Dict[str, List[str]]:
        """Extract skills, technologies, and keywords from text and sections."""
        try:
            all_skills = set()
            section_skills = {}
            
            # Comprehensive skill patterns extended across CS roles
            skill_patterns = {
                'programming': r'\b(?:Python|Java|JavaScript|TypeScript|C\+\+|C#|PHP|Ruby|Go|Rust|Swift|Kotlin|Scala|R|MATLAB|Perl|Dart|Elixir|Haskell|Objective-C)\b',
                'web_frontend': r'\b(?:React|Angular|Vue\.js|Next\.js|Nuxt|Svelte|HTML|CSS|SASS|LESS|Bootstrap|Tailwind|jQuery|Webpack|Babel|Vite)\b',
                'web_backend': r'\b(?:Node\.js|Django|Flask|Spring|Spring Boot|Express|Laravel|Rails|ASP\.NET|FastAPI|NestJS|Koa|Hapi)\b',
                'databases': r'\b(?:MySQL|PostgreSQL|MongoDB|Redis|Elasticsearch|Oracle|SQL Server|SQLite|Cassandra|DynamoDB|Snowflake|BigQuery|Redshift|ClickHouse)\b',
                'cloud_devops': r'\b(?:AWS|Azure|GCP|Docker|Kubernetes|Jenkins|GitLab CI|GitHub Actions|Terraform|Ansible|Helm|Argo CD|Pulumi)\b',
                'data_science': r'\b(?:Machine Learning|Deep Learning|TensorFlow|PyTorch|Pandas|NumPy|Scikit-learn|Jupyter|Tableau|Power BI|XGBoost|LightGBM|CatBoost)\b',
                'mlops': r'\b(?:MLflow|Kubeflow|Weights & Biases|SageMaker|Vertex AI|TFX|Airflow|Prefect|DVC)\b',
                'mobile': r'\b(?:Android|iOS|SwiftUI|UIKit|Kotlin Multiplatform|Flutter|React Native)\b',
                'qa_testing': r'\b(?:Selenium|Cypress|Playwright|Jest|Mocha|JUnit|TestNG|PyTest|Robot Framework)\b',
                'security': r'\b(?:OWASP|Burp Suite|Nmap|Metasploit|Kali|SIEM|Splunk|Nessus|WAF|IAM|SOC)\b',
                'sre_infra': r'\b(?:Prometheus|Grafana|Datadog|New Relic|Elastic APM|Istio|Linkerd|Consul|Nomad)\b',
                'big_data': r'\b(?:Hadoop|Spark|Kafka|Flink|Hive|HBase|Airflow|Delta Lake|Iceberg|Hudi)\b',
                'nlp_cv': r'\b(?:spaCy|NLTK|transformers|OpenCV|Detectron|YOLO|Sentence Transformers|RAG|Vector DB|FAISS|Milvus|Qdrant|pgvector)\b',
                'blockchain': r'\b(?:Solidity|Ethereum|Web3|Ethers\.js|Hardhat|Truffle|Ganache|Metamask)\b',
                'embedded_iot': r'\b(?:Arduino|Raspberry Pi|ESP32|FreeRTOS|Zephyr|CAN bus|SPI|I2C|UART)\b',
                'game_dev': r'\b(?:Unity|Unreal|Cocos|Godot|OpenGL|DirectX|Shader)\b',
                'tools': r'\b(?:Git|JIRA|Confluence|Slack|Trello|Postman|VS Code|IntelliJ|Eclipse|Jenkins|Docker Compose)\b',
                'methodologies': r'\b(?:Agile|Scrum|Kanban|DevOps|CI/CD|TDD|BDD|DDD|Microservices|REST|GraphQL|gRPC|Event-Driven)\b'
            }
            
            # Extract skills using patterns
            for category, pattern in skill_patterns.items():
                matches = re.findall(pattern, text, re.IGNORECASE)
                category_skills = [match.strip() for match in matches]
                all_skills.update([skill.lower() for skill in category_skills])
                section_skills[category] = category_skills
            
            # Extract skills from specific sections
            skills_from_sections = {}
            for section_name, section_text in sections.items():
                if section_text:
                    section_extracted = set()
                    for pattern in skill_patterns.values():
                        matches = re.findall(pattern, section_text, re.IGNORECASE)
                        section_extracted.update([match.lower() for match in matches])
                    skills_from_sections[section_name] = list(section_extracted)
            
            # Use NLP to extract additional technical terms
            if self.nlp:
                doc = self.nlp(text)
                
                # Extract named entities that might be technologies
                for ent in doc.ents:
                    if ent.label_ in ["ORG", "PRODUCT"] and len(ent.text) > 2:
                        # Filter for technology-related entities
                        if any(keyword in ent.text.lower() for keyword in 
                              ['tech', 'soft', 'system', 'platform', 'framework', 'library']):
                            all_skills.add(ent.text.lower())
                
                # Extract noun phrases that might be skills
                for chunk in doc.noun_chunks:
                    if (2 <= len(chunk.text.split()) <= 3 and 
                        len(chunk.text) > 3 and
                        any(keyword in chunk.text.lower() for keyword in 
                            ['development', 'programming', 'analysis', 'management', 'design'])):
                        all_skills.add(chunk.text.lower())
            
            return {
                'all_skills': list(all_skills),
                'categorized_skills': section_skills,
                'section_skills': skills_from_sections
            }
            
        except Exception as e:
            logger.error(f"Error extracting skills: {str(e)}")
            return {'all_skills': [], 'categorized_skills': {}, 'section_skills': {}}
    
    @st.cache_data
    def calculate_semantic_similarity(_self, text1: str, text2: str) -> float:
        """Calculate semantic similarity between two texts."""
        try:
            if not text1 or not text2:
                return 0.0
            
            # Generate embeddings
            embeddings = _self.sentence_model.encode([text1, text2])
            
            # Calculate cosine similarity
            similarity = np.dot(embeddings[0], embeddings[1]) / (
                np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
            )
            
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Error calculating similarity: {str(e)}")
            return 0.0
    
    def analyze_skill_match(self, resume_skills: Dict, job_description: str) -> Dict:
        """Analyze skill match between resume and job description."""
        try:
            # Extract skills from job description
            job_skills_data = self.extract_skills_and_keywords(job_description, {})
            job_skills = set(job_skills_data['all_skills'])
            
            resume_all_skills = set(resume_skills['all_skills'])
            
            # Find matches and misses
            matched_skills = []
            missing_skills = []
            weak_matches = []
            
            # Direct matching
            direct_matches = resume_all_skills.intersection(job_skills)
            matched_skills.extend(list(direct_matches))
            
            # Semantic matching for remaining skills
            remaining_job_skills = job_skills - direct_matches
            remaining_resume_skills = resume_all_skills - direct_matches
            
            if remaining_job_skills and remaining_resume_skills and self.sentence_model:
                job_embeddings = self.sentence_model.encode(list(remaining_job_skills))
                resume_embeddings = self.sentence_model.encode(list(remaining_resume_skills))
                
                # Calculate similarity matrix
                similarity_matrix = np.dot(job_embeddings, resume_embeddings.T)
                
                for i, job_skill in enumerate(remaining_job_skills):
                    max_similarity = np.max(similarity_matrix[i])
                    best_match_idx = np.argmax(similarity_matrix[i])
                    best_resume_skill = list(remaining_resume_skills)[best_match_idx]
                    
                    if max_similarity > 0.7:  # Strong semantic match
                        matched_skills.append(job_skill)
                    elif max_similarity > 0.4:  # Weak match
                        weak_matches.append({
                            'job_skill': job_skill,
                            'resume_skill': best_resume_skill,
                            'similarity': max_similarity
                        })
                    else:
                        missing_skills.append(job_skill)
            else:
                missing_skills.extend(list(remaining_job_skills))
            
            # Calculate match percentage
            total_job_skills = len(job_skills)
            matched_count = len(matched_skills) + len(weak_matches) * 0.5
            match_percentage = (matched_count / total_job_skills * 100) if total_job_skills > 0 else 0
            
            return {
                'match_percentage': match_percentage,
                'matched_skills': matched_skills,
                'missing_skills': missing_skills,
                'weak_matches': weak_matches,
                'total_job_skills': total_job_skills,
                'job_skills': list(job_skills)
            }
            
        except Exception as e:
            logger.error(f"Error in skill analysis: {str(e)}")
            return {
                'match_percentage': 0,
                'matched_skills': [],
                'missing_skills': [],
                'weak_matches': [],
                'total_job_skills': 0,
                'job_skills': []
            }
    
    def generate_improvement_suggestions(self, analysis_result: Dict, 
                                       resume_sections: Dict[str, str]) -> List[Dict]:
        """Generate specific improvement suggestions."""
        suggestions = []
        
        try:
            missing_skills = analysis_result['missing_skills']
            weak_matches = analysis_result['weak_matches']
            
            # Priority order for missing skills
            skill_priority = {
                'programming': 1,
                'web_frontend': 2,
                'web_backend': 2,
                'databases': 3,
                'cloud_devops': 3,
                'data_science': 4,
                'tools': 5,
                'methodologies': 4
            }
            
            # Suggestions for missing skills
            for skill in missing_skills[:10]:  # Top 10 missing skills
                suggestion_text = f"Add '{skill}' to your resume"
                section_recommendation = self._recommend_section_for_skill(skill, resume_sections)
                
                suggestions.append({
                    'type': 'missing_skill',
                    'priority': 'high',
                    'skill': skill,
                    'suggestion': suggestion_text,
                    'section': section_recommendation,
                    'action': f"Include {skill} in your {section_recommendation} section"
                })
            
            # Suggestions for weak matches
            for weak_match in weak_matches[:5]:  # Top 5 weak matches
                job_skill = weak_match['job_skill']
                resume_skill = weak_match['resume_skill']
                
                suggestions.append({
                    'type': 'weak_match',
                    'priority': 'medium',
                    'skill': job_skill,
                    'suggestion': f"Strengthen your {resume_skill} experience to better match {job_skill}",
                    'section': 'experience',
                    'action': f"Add specific examples of {job_skill} usage in your work experience"
                })
            
            # General improvement suggestions
            general_suggestions = [
                {
                    'type': 'general',
                    'priority': 'medium',
                    'suggestion': 'Add quantifiable achievements with metrics (e.g., "Improved performance by 30%")',
                    'section': 'experience',
                    'action': 'Include specific numbers and percentages in your accomplishments'
                },
                {
                    'type': 'general',
                    'priority': 'low',
                    'suggestion': 'Use action verbs to start bullet points (e.g., "Developed", "Implemented", "Led")',
                    'section': 'experience',
                    'action': 'Review and update bullet points with strong action verbs'
                }
            ]
            
            suggestions.extend(general_suggestions)
            
            # Sort by priority
            priority_order = {'high': 1, 'medium': 2, 'low': 3}
            suggestions.sort(key=lambda x: priority_order[x['priority']])
            
            return suggestions
            
        except Exception as e:
            logger.error(f"Error generating suggestions: {str(e)}")
            return []
    
    def _recommend_section_for_skill(self, skill: str, resume_sections: Dict[str, str]) -> str:
        """Recommend which section to add a skill to."""
        skill_lower = skill.lower()
        
        # Technical skills usually go in skills section
        if any(keyword in skill_lower for keyword in 
               ['python', 'java', 'javascript', 'sql', 'aws', 'docker', 'react']):
            return 'skills'
        
        # Methodologies and processes can go in experience
        if any(keyword in skill_lower for keyword in 
               ['agile', 'scrum', 'devops', 'management', 'leadership']):
            return 'experience'
        
        # Default to skills section
        return 'skills'
    
    def create_pdf_report(self, analysis_result: Dict, suggestions: List[Dict], 
                         resume_filename: str) -> bytes:
        """Create a comprehensive PDF report."""
        try:
            buffer = io.BytesIO()
            doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=1*inch)
            styles = getSampleStyleSheet()
            story = []
            
            # Custom styles
            title_style = ParagraphStyle(
                'CustomTitle',
                parent=styles['Heading1'],
                fontSize=24,
                spaceAfter=30,
                textColor=colors.darkblue,
                alignment=1  # Center alignment
            )
            
            heading_style = ParagraphStyle(
                'CustomHeading',
                parent=styles['Heading2'],
                fontSize=16,
                spaceAfter=12,
                textColor=colors.darkblue
            )
            
            # Title and metadata
            story.append(Paragraph("AI Resume Analysis Report", title_style))
            story.append(Spacer(1, 20))
            
            # Analysis summary
            story.append(Paragraph("Analysis Summary", heading_style))
            
            summary_data = [
                ['Resume File:', resume_filename],
                ['Analysis Date:', datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
                ['Overall Match Score:', f"{analysis_result['match_percentage']:.1f}%"],
                ['Skills Matched:', f"{len(analysis_result['matched_skills'])}"],
                ['Skills Missing:', f"{len(analysis_result['missing_skills'])}"],
                ['Total Job Requirements:', f"{analysis_result['total_job_skills']}"]
            ]
            
            summary_table = Table(summary_data, colWidths=[2*inch, 3*inch])
            summary_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, -1), colors.lightgrey),
                ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 0), (-1, -1), 10),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            
            story.append(summary_table)
            story.append(Spacer(1, 20))
            
            # Matched skills
            if analysis_result['matched_skills']:
                story.append(Paragraph("✅ Matched Skills", heading_style))
                for skill in analysis_result['matched_skills'][:15]:  # Top 15
                    story.append(Paragraph(f"• {skill}", styles['Normal']))
                story.append(Spacer(1, 15))
            
            # Missing skills
            if analysis_result['missing_skills']:
                story.append(Paragraph("❌ Missing Skills", heading_style))
                for skill in analysis_result['missing_skills'][:15]:  # Top 15
                    story.append(Paragraph(f"• {skill}", styles['Normal']))
                story.append(Spacer(1, 15))
            
            # Improvement suggestions
            story.append(Paragraph("💡 Improvement Suggestions", heading_style))
            for i, suggestion in enumerate(suggestions[:10], 1):  # Top 10
                story.append(Paragraph(f"{i}. {suggestion['suggestion']}", styles['Normal']))
                if suggestion.get('action'):
                    story.append(Paragraph(f"   Action: {suggestion['action']}", styles['Normal']))
                story.append(Spacer(1, 8))
            
            # Build PDF
            doc.build(story)
            buffer.seek(0)
            return buffer.getvalue()
            
        except Exception as e:
            logger.error(f"Error creating PDF report: {str(e)}")
            return b""


# ------------------------
# Persistence utilities
# ------------------------
DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_session_id() -> str:
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex
    return st.session_state.session_id


def get_chat_file_path(session_id: str) -> Path:
    return DATA_DIR / f"chat_{session_id}.json"


def load_chat_payload(session_id: str) -> Dict:
    path = get_chat_file_path(session_id)
    if not path.exists():
        return {"messages": [], "analysis": {}, "resume_excerpt": "", "job_excerpt": ""}
    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        # Backward compatibility
        if isinstance(payload, list):
            return {"messages": payload, "analysis": {}, "resume_excerpt": "", "job_excerpt": ""}
        return payload
    except Exception:
        return {"messages": [], "analysis": {}, "resume_excerpt": "", "job_excerpt": ""}


def save_chat_payload(session_id: str, payload: Dict) -> None:
    try:
        with get_chat_file_path(session_id).open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🎯 AI Resume Analyzer Pro</h1>
        <p>Professional Resume Analysis with AI-Powered Insights</p>
    </div>
    """, unsafe_allow_html=True)
    # Session and chat persistence
    session_id = get_session_id()
    if "chat_loaded" not in st.session_state:
        loaded = load_chat_payload(session_id)
        st.session_state.chat_history = loaded.get("messages", [])
        st.session_state.resume_text = loaded.get("resume_excerpt", "") or st.session_state.get("resume_text", "")
        st.session_state.job_description = loaded.get("job_excerpt", "") or st.session_state.get("job_description", "")
        if loaded.get("analysis"):
            st.session_state.analysis_result = loaded.get("analysis", {})
        st.session_state.chat_loaded = True
    # Always initialize chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "analysis_ready" not in st.session_state:
        st.session_state.analysis_ready = False
    
    # Initialize analyzer
    try:
        analyzer = ResumeAnalyzer()
        if not analyzer.sentence_model or not analyzer.nlp:
            st.error("❌ Failed to initialize AI models. Please refresh the page.")
            return
    except Exception as e:
        st.error(f"❌ Error initializing application: {str(e)}")
        return
    
    # Sidebar for inputs
    with st.sidebar:
        st.header("📁 Upload Documents")
        
        # Resume upload
        st.subheader("1. Upload Resume")
        resume_file = st.file_uploader(
            "Choose PDF file",
            type=['pdf'],
            help="Upload resume in PDF format (1-3 pages supported)",
            key="resume_upload"
        )
        
        # Job description input
        st.subheader("2. Job Description")
        jd_input_method = st.radio(
            "Input method:",
            ["📝 Paste Text", "📄 Upload PDF"],
            key="jd_method"
        )
        
        job_description = ""
        if jd_input_method == "📝 Paste Text":
            job_description = st.text_area(
                "Paste job description:",
                height=200,
                placeholder="Paste the complete job description here...",
                key="jd_text"
            )
        else:
            jd_file = st.file_uploader(
                "Upload job description PDF",
                type=['pdf'],
                key="jd_upload"
            )
            if jd_file:
                try:
                    with st.spinner("Extracting job description..."):
                        jd_result = analyzer.extract_text_from_pdf(jd_file)
                        job_description = jd_result['full_text']
                        st.success("✅ Job description extracted!")
                except Exception as e:
                    st.error(f"❌ Error extracting job description: {str(e)}")
        
        # Analysis button
        analyze_button = st.button(
            "🚀 Analyze Resume",
            type="primary",
            disabled=not (resume_file and job_description),
            use_container_width=True
        )
        
        # Removed AskAI button system
    
    # Configure Gemini if available
    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    # Try multiple Gemini model IDs for compatibility across regions/SDKs
    preferred_model_ids = [
        "models/gemini-2.5-flash",
        "models/gemini-2.0-flash",
        "models/gemini-1.5-flash",
        "gemini-1.5-flash",
        "gemini-pro",
    ]
    selected_gemini_model_id = None
    gemini_available = False
    if gemini_api_key:
        try:
            genai.configure(api_key=gemini_api_key)
            # Probe models to find a working one
            for candidate in preferred_model_ids:
                try:
                    _ = genai.GenerativeModel(candidate)
                    selected_gemini_model_id = candidate
                    gemini_available = True
                    break
                except Exception:
                    continue
        except Exception:
            gemini_available = False

    # Session state for chat
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    # Trigger analysis when button is clicked
    if resume_file and job_description and analyze_button:
        try:
            # Extract resume text
            with st.spinner("🔍 Extracting resume content..."):
                resume_result = analyzer.extract_text_from_pdf(resume_file)
                resume_text = resume_result['full_text']
                resume_sections = resume_result['sections']
            
            if not resume_text:
                st.error("❌ Could not extract text from resume. Please check the file format.")
                return
            
            # Perform analysis
            with st.spinner("🤖 Analyzing resume with AI..."):
                # Extract skills from resume
                resume_skills = analyzer.extract_skills_and_keywords(resume_text, resume_sections)
                
                # Analyze skill match
                analysis_result = analyzer.analyze_skill_match(resume_skills, job_description)
                
                # Generate suggestions
                suggestions = analyzer.generate_improvement_suggestions(analysis_result, resume_sections)
                # Persist context for chat and future reruns
                st.session_state.resume_text = resume_text
                st.session_state.job_description = job_description
                st.session_state.analysis_result = analysis_result
                st.session_state.suggestions = suggestions
                st.session_state.analysis_ready = True
            
        except Exception as e:
            logger.error(f"Analysis error: {str(e)}")
            st.error(f"❌ Analysis failed: {str(e)}")
            st.error("Please check your files and try again.")

    # Main content area (persist after analysis)
    if st.session_state.get("analysis_ready"):
        try:
            st.success("✅ Analysis completed!")
            
            # Load from session state
            analysis_result = st.session_state.get("analysis_result", {})
            suggestions = st.session_state.get("suggestions", [])
            resume_text = st.session_state.get("resume_text", "")
            job_description = st.session_state.get("job_description", "")
            
            # Create main area and right chat sidebar
            col_main, col_chat = st.columns([3, 1])
            
            with col_main:
                # Match score
                st.subheader("📊 Match Score")
                match_percentage = analysis_result['match_percentage']
                
                # Color-coded display
                if match_percentage >= 80:
                    color = "#28a745"
                    status = "Excellent Match! 🎉"
                elif match_percentage >= 60:
                    color = "#ffc107"
                    status = "Good Match 👍"
                else:
                    color = "#dc3545"
                    status = "Needs Improvement 📈"
                
                st.markdown(f"""
                <div class="metric-card">
                    <h2 style="color: {color}; margin: 0;">{match_percentage:.1f}%</h2>
                    <p style="margin: 5px 0 0 0; color: #666;">{status}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Progress bar
                st.progress(match_percentage / 100)
                
                # Skills breakdown
                st.subheader("🎯 Skills Analysis")
                
                # Tabs for different categories
                tab1, tab2, tab3 = st.tabs(["✅ Matched Skills", "❌ Missing Skills", "⚠️ Weak Matches"])
                
                with tab1:
                    if analysis_result['matched_skills']:
                        st.success(f"Found {len(analysis_result['matched_skills'])} matching skills!")
                        skills_html = ""
                        for skill in analysis_result['matched_skills']:
                            skills_html += f'<span class="skill-tag matched-skill">✅ {skill}</span>'
                        st.markdown(skills_html, unsafe_allow_html=True)
                    else:
                        st.info("No direct skill matches found.")
                
                with tab2:
                    if analysis_result['missing_skills']:
                        st.warning(f"Found {len(analysis_result['missing_skills'])} missing skills:")
                        skills_html = ""
                        for skill in analysis_result['missing_skills'][:20]:  # Show top 20
                            skills_html += f'<span class="skill-tag missing-skill">❌ {skill}</span>'
                        st.markdown(skills_html, unsafe_allow_html=True)
                    else:
                        st.success("No critical skills missing!")
                
                with tab3:
                    if analysis_result['weak_matches']:
                        st.info(f"Found {len(analysis_result['weak_matches'])} partial matches:")
                        for weak_match in analysis_result['weak_matches']:
                            st.write(f"⚠️ **{weak_match['job_skill']}** (similar to your {weak_match['resume_skill']})")
                    else:
                        st.info("No weak matches identified.")
                
                # Improvement suggestions
                st.subheader("💡 Improvement Suggestions")
                
                if suggestions:
                    for i, suggestion in enumerate(suggestions[:10], 1):
                        priority_emoji = {"high": "🔴", "medium": "🟡", "low": "🟢"}
                        emoji = priority_emoji.get(suggestion['priority'], "🔵")
                        
                        st.markdown(f"""
                        <div class="suggestion-box">
                            <strong>{emoji} Priority {suggestion['priority'].title()}</strong><br>
                            {suggestion['suggestion']}<br>
                            <small><em>Recommended section: {suggestion.get('section', 'N/A')}</em></small>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.info("No specific suggestions available.")
            
            with col_main:
                st.subheader("📄 Document Info")
                
                # Resume preview
                with st.expander("Resume Preview", expanded=False):
                    st.text_area(
                        "Resume Content",
                        resume_text[:1000] + "..." if len(resume_text) > 1000 else resume_text,
                        height=200,
                        disabled=True
                    )
                
                # Job description preview
                with st.expander("Job Description Preview", expanded=False):
                    st.text_area(
                        "Job Description",
                        job_description[:1000] + "..." if len(job_description) > 1000 else job_description,
                        height=200,
                        disabled=True
                    )
                
                # Download report
                st.subheader("📥 Download Report")
                if st.button("Generate PDF Report", type="secondary", use_container_width=True):
                    with st.spinner("Generating PDF report..."):
                        try:
                            pdf_bytes = analyzer.create_pdf_report(
                                analysis_result, 
                                suggestions, 
                                resume_file.name
                            )
                            
                            if pdf_bytes:
                                st.download_button(
                                    label="📄 Download PDF Report",
                                    data=pdf_bytes,
                                    file_name=f"resume_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                                    mime="application/pdf",
                                    use_container_width=True
                                )
                                st.success("✅ PDF report generated!")
                            else:
                             st.error("❌ Failed to generate PDF report.")
                        except Exception as e:
                            st.error(f"❌ Error generating report: {str(e)}")

            # Right chat sidebar (only works after analysis)
            with col_chat:
                st.markdown("### 🧠 Chatbot")
                # Chat container with fixed height and scroll like ChatGPT
                chat_container = st.container()
                components.html(
                    """
                    <style>
                      .chatbox-scroll { max-height: 65vh; overflow-y: auto; padding-right: 6px; }
                      .msg { display: flex; margin: 8px 0; }
                      .msg.user { justify-content: flex-end; }
                      .bubble { max-width: 90%; padding: 10px 12px; border-radius: 14px; line-height: 1.4; }
                      .user .bubble { background: #3b82f6; color: #fff; border-bottom-right-radius: 4px; }
                      .assistant .bubble { background: #23262d; color: #e5e7eb; border-bottom-left-radius: 4px; border: 1px solid #2f323a; }
                      .sysinfo { color: #9ca3af; font-size: 12px; margin: 6px 0 4px; text-align: center; }
                    </style>
                    <script>window.scrollChatToEnd = () => { const el = document.querySelector('.chatbox-scroll'); if (el) el.scrollTop = el.scrollHeight; };</script>
                    """,
                    height=0,
                )
                if not gemini_available:
                    st.info("Set GEMINI_API_KEY to enable the chatbot.")
                else:
                    # Compose analysis context
                    ar = st.session_state.get("analysis_result", analysis_result)
                    matched = ", ".join(ar.get('matched_skills', [])[:20]) if ar else ""
                    missing = ", ".join(ar.get('missing_skills', [])[:20]) if ar else ""
                    weak = ", ".join([wm['job_skill'] for wm in ar.get('weak_matches', [])][:10]) if ar else ""
                    resume_preview = (st.session_state.get("resume_text", "") or "")[:2500]
                    jd_preview = (st.session_state.get("job_description", "") or "")[:2000]

                    analysis_context = (
                        "You are an expert resume coach. Using the analysis results below, "
                        "provide specific, numbered, and concise guidance.\n\n"
                        f"Match: {ar.get('match_percentage', 0):.1f}%\n"
                        f"Matched Skills: {matched}\n"
                        f"Missing Skills: {missing}\n"
                        f"Weak Matches: {weak}\n\n"
                        f"Resume (excerpt):\n{resume_preview}\n\n"
                        f"Job Description (excerpt):\n{jd_preview}\n"
                    )

                    # Save analysis + excerpts for persistence
                    save_chat_payload(session_id, {
                        "messages": st.session_state.chat_history,
                        "analysis": ar or {},
                        "resume_excerpt": resume_preview,
                        "job_excerpt": jd_preview,
                        "updated_at": datetime.now().isoformat()
                    })

                    # Render history (ChatGPT-like bubbles)
                    with chat_container:
                        html_msgs = [
                            f'<div class="msg {escape(m["role"])}"><div class="bubble">{escape(m["content"])}</div></div>'
                            for m in st.session_state.chat_history
                        ]
                        components.html(
                            """
                            <div class="chatbox-scroll">%s</div>
                            <script>setTimeout(window.scrollChatToEnd, 50)</script>
                            """ % ("".join(html_msgs)),
                            height=420,
                        )

                    # Controls
                    # Use unique keys to avoid interfering with Streamlit reruns
                    cols = st.columns([1, 1])
                    with cols[0]:
                        clear_clicked = st.button("Clear", key="chat_clear_btn", use_container_width=True)
                    with cols[1]:
                        _ = st.empty()
                    if clear_clicked:
                        st.session_state.chat_history = []
                        save_chat_payload(session_id, {
                            "messages": [],
                            "analysis": ar or {},
                            "resume_excerpt": resume_preview,
                            "job_excerpt": jd_preview,
                            "updated_at": datetime.now().isoformat()
                        })

                    user_prompt = st.chat_input("Ask about your resume or improvements", key="chat_input_box")
                    if user_prompt:
                        st.session_state.chat_history.append({"role": "user", "content": user_prompt})
                        save_chat_payload(session_id, {
                            "messages": st.session_state.chat_history,
                            "analysis": ar or {},
                            "resume_excerpt": resume_preview,
                            "job_excerpt": jd_preview,
                            "updated_at": datetime.now().isoformat()
                        })
                        with st.spinner("Thinking..."):
                            try:
                                    model_id = selected_gemini_model_id or preferred_model_ids[-1]
                                    model = genai.GenerativeModel(model_id)
                                    history = [{"role": ("user" if m["role"] == "user" else "model"), "parts": [m["content"]]} for m in st.session_state.chat_history]
                                    chat = model.start_chat(history=[{"role": "user", "parts": [analysis_context]}] + history)
                                    response = chat.send_message("Consider the above analysis context and the conversation. " + user_prompt)
                                    # Prefer streaming-like concatenation if possible; else fallback to text
                                    answer = (getattr(response, "text", None) or "").strip()
                                    if not answer and hasattr(response, "candidates") and response.candidates:
                                        try:
                                            answer = response.candidates[0].content.parts[0].text
                                        except Exception:
                                            answer = ""
                                    if not answer:
                                        answer = "Sorry, I couldn't generate a response."
                            except Exception as e:
                                answer = f"Error: {str(e)}"
                            st.session_state.chat_history.append({"role": "assistant", "content": answer})
                            # Re-render with the new assistant message and auto-scroll
                            with chat_container:
                                html_msgs = [
                                    f'<div class=\"msg {escape(m["role"]) }\"><div class=\"bubble\">{escape(m["content"])}</div></div>'
                                    for m in st.session_state.chat_history
                                ]
                                components.html(
                                    """
                                    <div class="chatbox-scroll">%s</div>
                                    <script>setTimeout(window.scrollChatToEnd, 50)</script>
                                    """ % ("".join(html_msgs)),
                                    height=420,
                                )
                                save_chat_payload(session_id, {
                                    "messages": st.session_state.chat_history,
                                    "analysis": ar or {},
                                    "resume_excerpt": resume_preview,
                                    "job_excerpt": jd_preview,
                                    "updated_at": datetime.now().isoformat()
                                })
        
        except Exception as e:
            logger.error(f"Analysis render error: {str(e)}")
            st.error(f"❌ Rendering failed: {str(e)}")
    else:
        # Welcome screen
        st.markdown("""
        ## 🚀 Welcome to AI Resume Analyzer Pro
        
        ### How it works:
        1. **📄 Upload your resume** (PDF format, 1-3 pages)
        2. **📝 Provide job description** (paste text or upload PDF)
        3. **🤖 Get AI analysis** with detailed insights
        4. **📊 View results** and improvement suggestions
        5. **📥 Download report** as PDF
        
        ### ✨ Features:
        - **Smart PDF parsing** - Handles various resume formats and layouts
        - **AI-powered analysis** - Uses advanced NLP and machine learning
        - **Semantic matching** - Goes beyond keyword matching
        - **Detailed suggestions** - Specific recommendations for improvement
        - **Professional reports** - Download comprehensive PDF analysis
        - **Mobile responsive** - Works on all devices
        
        ### 🎯 What you'll get:
        - Overall match percentage
        - Matched vs missing skills
        - Priority-based improvement suggestions
        - Section-specific recommendations
        - Professional PDF report
        
        **Start by uploading your resume in the sidebar!** 👈
        """)
        
        # Sample metrics for demonstration
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Resumes Analyzed", "10,000+", "↗️ 15%")
        with col2:
            st.metric("Average Match Improvement", "23%", "↗️ 5%")
        with col3:
            st.metric("Success Rate", "94%", "↗️ 2%")

        # Right chat sidebar placeholder (only works after analysis)
        _, col_chat = st.columns([3, 1])
        with col_chat:
            st.markdown("### 🧠 Chatbot")
            st.info("Run an analysis to enable the chatbot.")

if __name__ == "__main__":
    main()