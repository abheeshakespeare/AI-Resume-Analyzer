import streamlit as st
import fitz  # PyMuPDF
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import spacy
import re
from typing import List, Dict, Tuple
import io
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Bullet
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.colors import red, green, blue, black
import base64

# Configure Streamlit page
st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Example job description for testing
EXAMPLE_JOB_DESCRIPTION = """
Senior Software Engineer - Full Stack Development

We are seeking a Senior Software Engineer to join our dynamic team. The ideal candidate will have:

Required Skills:
- 5+ years of experience in software development
- Proficiency in Python, JavaScript, and React
- Experience with cloud platforms (AWS, Azure, or GCP)
- Strong knowledge of databases (SQL and NoSQL)
- Experience with containerization (Docker, Kubernetes)
- Familiarity with CI/CD pipelines
- Version control systems (Git)
- Agile development methodologies
- RESTful API development
- Test-driven development (TDD)

Preferred Skills:
- Machine Learning and AI experience
- DevOps practices
- Microservices architecture
- Performance optimization
- Team leadership experience

Responsibilities:
- Design and develop scalable web applications
- Collaborate with cross-functional teams
- Mentor junior developers
- Participate in code reviews
- Implement best practices for software development
- Troubleshoot and debug applications
- Stay updated with latest technology trends
"""

@st.cache_resource
def load_models():
    """Load and cache the sentence transformer model and spaCy model."""
    try:
        # Load sentence transformer model
        sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Load spaCy model for NLP processing
        try:
            nlp = spacy.load("en_core_web_sm")
        except OSError:
            st.warning("spaCy English model not found. Installing...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
            nlp = spacy.load("en_core_web_sm")
        
        return sentence_model, nlp
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None, None

def extract_text_from_pdf(pdf_file) -> str:
    """Extract text from PDF file using PyMuPDF while preserving formatting."""
    try:
        # Read PDF file
        pdf_document = fitz.open(stream=pdf_file.read(), filetype="pdf")
        text = ""
        
        for page_num in range(len(pdf_document)):
            page = pdf_document.load_page(page_num)
            # Extract text with formatting preservation
            text += page.get_text("text")
            text += "\n\n"  # Add page breaks
        
        pdf_document.close()
        return text.strip()
    except Exception as e:
        st.error(f"Error extracting text from PDF: {str(e)}")
        return ""

def preprocess_text(text: str, nlp) -> str:
    """Clean and preprocess text for better analysis."""
    if not text:
        return ""
    
    # Remove extra whitespace and normalize
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    
    # Process with spaCy for better text understanding
    doc = nlp(text)
    
    # Extract meaningful tokens (remove stop words, punctuation)
    processed_tokens = []
    for token in doc:
        if not token.is_stop and not token.is_punct and len(token.text) > 2:
            processed_tokens.append(token.lemma_.lower())
    
    return ' '.join(processed_tokens)

def extract_skills_from_text(text: str, nlp) -> List[str]:
    """Extract skills and technical terms from text."""
    doc = nlp(text)
    skills = set()
    
    # Common skill patterns
    skill_patterns = [
        r'\b(?:Python|Java|JavaScript|React|Angular|Vue|Node\.js|Django|Flask)\b',
        r'\b(?:AWS|Azure|GCP|Docker|Kubernetes|Jenkins|Git|GitHub)\b',
        r'\b(?:SQL|MySQL|PostgreSQL|MongoDB|Redis|Elasticsearch)\b',
        r'\b(?:HTML|CSS|Bootstrap|Tailwind|SASS|LESS)\b',
        r'\b(?:Machine Learning|AI|Deep Learning|TensorFlow|PyTorch)\b',
        r'\b(?:Agile|Scrum|DevOps|CI/CD|TDD|API|REST|GraphQL)\b'
    ]
    
    # Extract using regex patterns
    for pattern in skill_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        skills.update([match.lower() for match in matches])
    
    # Extract named entities that might be technologies
    for ent in doc.ents:
        if ent.label_ in ["ORG", "PRODUCT"] and len(ent.text) > 2:
            skills.add(ent.text.lower())
    
    # Extract noun phrases that might be skills
    for chunk in doc.noun_chunks:
        if len(chunk.text.split()) <= 3 and len(chunk.text) > 2:
            skills.add(chunk.text.lower())
    
    return list(skills)

@st.cache_data
def calculate_similarity(resume_text: str, job_text: str, _sentence_model) -> float:
    """Calculate semantic similarity between resume and job description."""
    try:
        # Generate embeddings
        resume_embedding = _sentence_model.encode([resume_text])
        job_embedding = _sentence_model.encode([job_text])
        
        # Calculate cosine similarity
        similarity = np.dot(resume_embedding[0], job_embedding[0]) / (
            np.linalg.norm(resume_embedding[0]) * np.linalg.norm(job_embedding[0])
        )
        
        return float(similarity)
    except Exception as e:
        st.error(f"Error calculating similarity: {str(e)}")
        return 0.0

def analyze_skill_gaps(resume_skills: List[str], job_skills: List[str], 
                      resume_text: str, job_text: str, sentence_model) -> Dict:
    """Analyze skill gaps using semantic similarity."""
    missing_skills = []
    weak_skills = []
    strong_skills = []
    
    # Convert skills to embeddings for semantic comparison
    if job_skills:
        job_embeddings = sentence_model.encode(job_skills)
        
        for job_skill in job_skills:
            job_embedding = sentence_model.encode([job_skill])
            max_similarity = 0
            best_match = None
            
            # Check against resume skills
            if resume_skills:
                resume_embeddings = sentence_model.encode(resume_skills)
                similarities = np.dot(job_embedding, resume_embeddings.T).flatten()
                max_similarity = np.max(similarities)
                best_match_idx = np.argmax(similarities)
                best_match = resume_skills[best_match_idx]
            
            # Also check direct mention in resume text
            if job_skill.lower() in resume_text.lower():
                max_similarity = max(max_similarity, 0.9)
            
            # Categorize based on similarity threshold
            if max_similarity < 0.3:
                missing_skills.append(job_skill)
            elif max_similarity < 0.6:
                weak_skills.append((job_skill, best_match, max_similarity))
            else:
                strong_skills.append((job_skill, best_match, max_similarity))
    
    return {
        'missing': missing_skills,
        'weak': weak_skills,
        'strong': strong_skills
    }

def generate_suggestions(skill_analysis: Dict, resume_text: str, job_text: str) -> List[str]:
    """Generate improvement suggestions based on analysis."""
    suggestions = []
    
    # Missing skills suggestions
    if skill_analysis['missing']:
        suggestions.append("🔴 **Critical Missing Skills:**")
        for skill in skill_analysis['missing'][:5]:  # Top 5 missing skills
            suggestions.append(f"   • Add experience with **{skill}** to your resume")
            suggestions.append(f"   • Consider taking courses or projects involving **{skill}**")
    
    # Weak skills suggestions
    if skill_analysis['weak']:
        suggestions.append("🟡 **Skills to Strengthen:**")
        for skill, match, similarity in skill_analysis['weak'][:3]:
            suggestions.append(f"   • Expand on your **{skill}** experience (currently matches with {match})")
            suggestions.append(f"   • Add specific projects or achievements using **{skill}**")
    
    # General resume improvement suggestions
    suggestions.extend([
        "📈 **General Improvements:**",
        "   • Add quantifiable achievements (e.g., 'Improved performance by 30%')",
        "   • Use action verbs to start bullet points (e.g., 'Developed', 'Implemented', 'Led')",
        "   • Include specific technologies and tools used in each role",
        "   • Add relevant certifications or training programs",
        "   • Ensure your resume includes keywords from the job description"
    ])
    
    # Check for measurable metrics
    if not re.search(r'\d+%|\d+\s*(?:years?|months?)|increased|improved|reduced', resume_text, re.IGNORECASE):
        suggestions.append("   • Add measurable metrics to demonstrate impact")
    
    return suggestions

def create_pdf_report(match_percentage: float, skill_analysis: Dict, 
                     suggestions: List[str]) -> bytes:
    """Create a PDF report with analysis results."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []
    
    # Title
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        spaceAfter=30,
        textColor=blue
    )
    story.append(Paragraph("AI Resume Analysis Report", title_style))
    story.append(Spacer(1, 20))
    
    # Match percentage
    story.append(Paragraph(f"<b>Overall Match Score: {match_percentage:.1f}%</b>", styles['Heading2']))
    story.append(Spacer(1, 12))
    
    # Strong skills
    if skill_analysis['strong']:
        story.append(Paragraph("<b>✅ Strong Skills Match:</b>", styles['Heading3']))
        for skill, _, similarity in skill_analysis['strong']:
            story.append(Paragraph(f"• {skill} ({similarity:.1%} match)", styles['Normal']))
        story.append(Spacer(1, 12))
    
    # Weak skills
    if skill_analysis['weak']:
        story.append(Paragraph("<b>⚠️ Skills to Improve:</b>", styles['Heading3']))
        for skill, match, similarity in skill_analysis['weak']:
            story.append(Paragraph(f"• {skill} (currently {similarity:.1%} match)", styles['Normal']))
        story.append(Spacer(1, 12))
    
    # Missing skills
    if skill_analysis['missing']:
        story.append(Paragraph("<b>❌ Missing Skills:</b>", styles['Heading3']))
        for skill in skill_analysis['missing']:
            story.append(Paragraph(f"• {skill}", styles['Normal']))
        story.append(Spacer(1, 12))
    
    # Suggestions
    story.append(Paragraph("<b>📋 Improvement Suggestions:</b>", styles['Heading3']))
    for suggestion in suggestions:
        if suggestion.startswith('   •'):
            story.append(Paragraph(suggestion[4:], styles['Normal']))
        else:
            story.append(Paragraph(suggestion, styles['Heading4']))
    
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

def main():
    """Main Streamlit application."""
    st.title("🤖 AI Resume Analyzer")
    st.markdown("Upload your resume and job description to get AI-powered insights and recommendations!")
    
    # Load models
    sentence_model, nlp = load_models()
    if not sentence_model or not nlp:
        st.error("Failed to load required models. Please refresh the page.")
        return
    
    # Sidebar for inputs
    st.sidebar.header("📁 Upload Documents")
    
    # Resume upload
    resume_file = st.sidebar.file_uploader(
        "Upload Resume (PDF)",
        type=['pdf'],
        help="Upload your resume in PDF format"
    )
    
    # Job description input
    st.sidebar.subheader("Job Description")
    job_input_method = st.sidebar.radio(
        "Choose input method:",
        ["Upload PDF", "Paste Text", "Use Example"]
    )
    
    job_text = ""
    if job_input_method == "Upload PDF":
        job_file = st.sidebar.file_uploader(
            "Upload Job Description (PDF)",
            type=['pdf'],
            help="Upload job description in PDF format"
        )
        if job_file:
            job_text = extract_text_from_pdf(job_file)
    elif job_input_method == "Paste Text":
        job_text = st.sidebar.text_area(
            "Paste job description:",
            height=200,
            placeholder="Paste the job description here..."
        )
    else:  # Use Example
        job_text = EXAMPLE_JOB_DESCRIPTION
        st.sidebar.info("Using example job description for testing")
    
    # Main content area
    if resume_file and job_text:
        # Extract resume text
        with st.spinner("Extracting text from resume..."):
            resume_text = extract_text_from_pdf(resume_file)
        
        if not resume_text:
            st.error("Could not extract text from resume. Please check the file.")
            return
        
        # Create columns for layout
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.header("📊 Analysis Results")
            
            # Calculate similarity
            with st.spinner("Analyzing resume..."):
                # Preprocess texts
                processed_resume = preprocess_text(resume_text, nlp)
                processed_job = preprocess_text(job_text, nlp)
                
                # Calculate match percentage
                similarity_score = calculate_similarity(processed_resume, processed_job, sentence_model)
                match_percentage = similarity_score * 100
                
                # Extract skills
                resume_skills = extract_skills_from_text(resume_text, nlp)
                job_skills = extract_skills_from_text(job_text, nlp)
                
                # Analyze skill gaps
                skill_analysis = analyze_skill_gaps(
                    resume_skills, job_skills, resume_text, job_text, sentence_model
                )
                
                # Generate suggestions
                suggestions = generate_suggestions(skill_analysis, resume_text, job_text)
            
            # Display match percentage
            st.subheader("🎯 Overall Match Score")
            
            # Color-coded progress bar
            if match_percentage >= 80:
                color = "green"
                status = "Excellent Match! 🎉"
            elif match_percentage >= 60:
                color = "orange"
                status = "Good Match 👍"
            else:
                color = "red"
                status = "Needs Improvement 📈"
            
            st.markdown(f"""
            <div style="background-color: #f0f2f6; padding: 20px; border-radius: 10px; margin: 10px 0;">
                <h3 style="color: {color}; margin: 0;">{match_percentage:.1f}%</h3>
                <p style="margin: 5px 0 0 0; color: #666;">{status}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Progress bar
            st.progress(match_percentage / 100)
            
            # Skills analysis
            st.subheader("🔍 Skills Analysis")
            
            # Create tabs for different skill categories
            tab1, tab2, tab3 = st.tabs(["✅ Strong Skills", "⚠️ Weak Skills", "❌ Missing Skills"])
            
            with tab1:
                if skill_analysis['strong']:
                    st.success(f"Found {len(skill_analysis['strong'])} strong skill matches!")
                    for skill, match, similarity in skill_analysis['strong']:
                        st.write(f"• **{skill}** ({similarity:.1%} match)")
                else:
                    st.info("No strong skill matches found.")
            
            with tab2:
                if skill_analysis['weak']:
                    st.warning(f"Found {len(skill_analysis['weak'])} skills that could be strengthened:")
                    for skill, match, similarity in skill_analysis['weak']:
                        st.write(f"• **{skill}** (currently {similarity:.1%} match with '{match}')")
                else:
                    st.info("No weak skills identified.")
            
            with tab3:
                if skill_analysis['missing']:
                    st.error(f"Found {len(skill_analysis['missing'])} missing critical skills:")
                    for skill in skill_analysis['missing']:
                        st.write(f"• **{skill}**")
                else:
                    st.success("No critical skills missing!")
            
            # Suggestions
            st.subheader("💡 Improvement Suggestions")
            for suggestion in suggestions:
                if suggestion.startswith('🔴') or suggestion.startswith('🟡') or suggestion.startswith('📈'):
                    st.markdown(f"**{suggestion}**")
                else:
                    st.markdown(suggestion)
        
        with col2:
            st.header("📄 Document Preview")
            
            # Resume preview
            with st.expander("Resume Preview", expanded=False):
                st.text_area("Resume Content", resume_text[:1000] + "..." if len(resume_text) > 1000 else resume_text, height=200, disabled=True)
            
            # Job description preview
            with st.expander("Job Description Preview", expanded=False):
                st.text_area("Job Description", job_text[:1000] + "..." if len(job_text) > 1000 else job_text, height=200, disabled=True)
            
            # Download report
            st.subheader("📥 Download Report")
            if st.button("Generate PDF Report", type="primary"):
                with st.spinner("Generating PDF report..."):
                    pdf_bytes = create_pdf_report(match_percentage, skill_analysis, suggestions)
                    
                    st.download_button(
                        label="📄 Download PDF Report",
                        data=pdf_bytes,
                        file_name="resume_analysis_report.pdf",
                        mime="application/pdf"
                    )
                    st.success("PDF report generated successfully!")
    
    else:
        # Welcome message
        st.markdown("""
        ## 🚀 How to Use the AI Resume Analyzer
        
        1. **Upload your resume** (PDF format) using the sidebar
        2. **Provide a job description** by:
           - Uploading a PDF job posting
           - Pasting the text directly
           - Using our example job description
        3. **Get instant analysis** including:
           - Overall match percentage
           - Skills gap analysis
           - Personalized improvement suggestions
           - Downloadable PDF report
        
        ### 🎯 What You'll Get:
        - **Semantic Analysis**: AI-powered understanding beyond keyword matching
        - **Skill Gap Identification**: Missing and weak skills highlighted
        - **Actionable Suggestions**: Specific recommendations for improvement
        - **Professional Report**: Download your analysis as a PDF
        
        ### 🔧 Powered By:
        - **Sentence Transformers**: For semantic similarity analysis
        - **spaCy**: For natural language processing
        - **PyMuPDF**: For accurate PDF text extraction
        
        Start by uploading your resume in the sidebar! 👈
        """)
        
        # Show example if no inputs
        if st.checkbox("Preview Example Job Description"):
            st.subheader("Example Job Description")
            st.text_area("", EXAMPLE_JOB_DESCRIPTION, height=300, disabled=True)

if __name__ == "__main__":
    main()
