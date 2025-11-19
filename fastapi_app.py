"""
DeepFqke Detection Web App

A comprehensive web app for verifying fake content such as images, texts and videos.

Author: University of Saida Team

Version: 1.0.0
"""

# Libraries imports
import os
import tempfile
import logging
import time
from pathlib import Path
from typing import Dict, Any, Optional, List

# Third-party imports
import uvicorn
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from huggingface_hub import InferenceClient
from huggingface_hub.utils import HfHubHTTPError

# Application logging Config
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# FastAPI Initialization
app = FastAPI(
    title="DeepFake Detection API",
    description="Professional AI-powered deepfake detection service",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc"
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class TextAnalysisRequest(BaseModel):
    """Request model for text analysis endpoint."""
    text: str
    model: str = "fakespot-ai/roberta-base-ai-text-detection-v1"
    
    class Config:
        schema_extra = {
            "example": {
                "text": "This is a sample text to analyze for AI generation.",
                "model": "fakespot-ai/roberta-base-ai-text-detection-v1"
            }
        }

class DetectionResult(BaseModel):
    """Individual detection result with label and confidence."""
    label: str
    score: float
    percentage: float

class AnalysisResponse(BaseModel):
    """Standard response format for all analysis endpoints."""
    success: bool
    results: List[DetectionResult]
    verdict: str
    confidence: float
    is_deepfake: bool


class DeepfakeDetector:
    """
    Main detection engine for deepfake analysis.
    
    This class handles all AI model interactions and provides a unified interface
    for image and text analysis using Hugging Face models.
    """
    
    # Supported image formats
    SUPPORTED_IMAGE_FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
    
    def __init__(self, api_key: str):
        """
        Initialize the deepfake detector with API credentials.
        
        Args:
            api_key: Hugging Face API token for model access
        """
        self.api_key = api_key
        self.client = None
        self._initialize_client()
    
    def _initialize_client(self) -> None:
        """Set up the Hugging Face inference client."""
        try:
            self.client = InferenceClient(
                provider="hf-inference",
                api_key=self.api_key,
            )
            logger.info("✅ Hugging Face client initialized successfully")
        except Exception as e:
            logger.error(f"❌ Failed to initialize Hugging Face client: {e}")
            raise ConnectionError(f"Could not connect to Hugging Face API: {e}")
    
    def validate_image_path(self, image_path: str) -> bool:
        """
        Validate image file path and format.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            True if valid, False otherwise
        """
        path = Path(image_path)
        
        # File Existence Checking
        if not path.exists():
            logger.warning(f"Image file not found: {image_path}")
            return False
        
        # File Extension Checking
        if path.suffix.lower() not in self.SUPPORTED_IMAGE_FORMATS:
            logger.warning(f"Unsupported image format: {path.suffix}")
            return False
        
        return True
    
    def detect_deepfake(self, image_path: str, model_name: str = "Organika/sdxl-detector") -> Optional[Dict[str, Any]]:
        """
        Analyze an image for deepfake detection.
        
        Args:
            image_path: Path to the image file
            model_name: Hugging Face model identifier
            
        Returns:
            Detection results or None if failed
        """
        if not self.validate_image_path(image_path):
            return None
        
        try:
            logger.info(f"🔍 Analyzing image with model: {model_name}")
            result = self.client.image_classification(image_path, model=model_name)
            logger.info("✅ Image analysis completed successfully")
            return result
            
        except HfHubHTTPError as e:
            logger.error(f"❌ Hugging Face API error: {e}")
            return None
        except Exception as e:
            logger.error(f"❌ Unexpected error during detection: {e}")
            return None
    
    def classify_text(self, text: str, model_name: str = "fakespot-ai/roberta-base-ai-text-detection-v1") -> Optional[Dict[str, Any]]:
        """
        Analyze text for AI generation detection.
        
        Args:
            text: Text content to analyze
            model_name: Hugging Face model identifier
            
        Returns:
            Classification results or None if failed
        """
        try:
            logger.info(f"📝 Analyzing text with model: {model_name}")
            result = self.client.text_classification(text, model=model_name)
            logger.info("✅ Text analysis completed successfully")
            return result
        except Exception as e:
            logger.error(f"❌ Text classification error: {e}")
            return None



# Global detector instance for reuse across requests
_detector_instance = None

def get_detector() -> DeepfakeDetector:
    """
    Get or create a singleton detector instance.
    
    Returns:
        Initialized DeepfakeDetector instance
    """
    global _detector_instance
    
    if _detector_instance is None:
        # Get API key from environment variable
        api_key = os.environ.get("HF_TOKEN")
        if not api_key:
            raise ValueError("HF_TOKEN environment variable not set. Please set it before running the app.")
        _detector_instance = DeepfakeDetector(api_key)
        logger.info("Detector instance created and cached")
    
    return _detector_instance

def format_results(results: List[Dict[str, Any]]) -> AnalysisResponse:
    """
    Format raw model results into standardized response format.
    
    This function normalizes different model outputs and provides consistent
    labeling across all detection types.
    
    Args:
        results: Raw results from Hugging Face models
        
    Returns:
        Standardized AnalysisResponse object
    """
    # Empty or Invalid Results Handling
    if not results:
        logger.warning("No results provided to format_results")
        return AnalysisResponse(
            success=False,
            results=[],
            verdict="Analysis failed - no results returned",
            confidence=0.0,
            is_deepfake=False
        )
    
    # Process each result and normalize labels
    formatted_results = []
    for result in results:
        # Normalize labels to consistent format
        original_label = result.get('label', 'Unknown').lower()
        
        # Map various model outputs to standard labels
        if 'human' in original_label or 'real' in original_label:
            mapped_label = 'REAL'
        elif any(term in original_label for term in ['artificial', 'ia', 'fake', 'generated']):
            mapped_label = 'FAKE'
        else:
            # Keep original label if no mapping found
            mapped_label = result.get('label', 'Unknown').upper()
        
        # Create standardized result
        formatted_results.append(DetectionResult(
            label=mapped_label,
            score=result.get('score', 0),
            percentage=result.get('score', 0) * 100
        ))
    
    # Determine overall verdict based on top prediction
    top_prediction = results[0]
    original_label = top_prediction.get('label', '').lower()
    confidence = top_prediction.get('score', 0) * 100
    
    # Check if content is likely deepfake/AI-generated
    is_deepfake = any(term in original_label for term in ['artificial', 'ia', 'fake', 'generated'])
    
    # Create human-readable verdict
    content_type = "DEEPFAKE" if is_deepfake else "REAL"
    verdict = f"{content_type} (Confidence: {confidence:.2f}%)"
    
    return AnalysisResponse(
        success=True,
        results=formatted_results,
        verdict=verdict,
        confidence=confidence,
        is_deepfake=is_deepfake
    )


@app.get("/", response_class=HTMLResponse, summary="Main Application Interface")
async def serve_main_page():
    """
    Serve the main web application interface.
    
    Returns:
        HTML page with the complete deepfake detection interface
    """
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>DeepFake Detector</title>
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: #2c3e50;
                min-height: 100vh;
                color: white;
            }
            
            .container {
                max-width: 1200px;
                margin: 0 auto;
                padding: 20px;
            }
            
            .header {
                text-align: center;
                margin-bottom: 30px;
            }
            
            .header h1 {
                font-size: 2.5rem;
                margin-bottom: 10px;
                color: #3498db;
                font-weight: 600;
            }
            
            .main-content {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 30px;
                margin-bottom: 30px;
            }
            
            .upload-section, .results-section {
                background: rgba(255, 255, 255, 0.1);
                backdrop-filter: blur(10px);
                border-radius: 15px;
                padding: 30px;
                border: 1px solid rgba(255, 255, 255, 0.2);
            }
            
            .section-title {
                font-size: 1.5rem;
                margin-bottom: 20px;
                display: flex;
                align-items: center;
                gap: 10px;
            }
            
            .tabs {
                display: flex;
                margin-bottom: 20px;
                background: rgba(255, 255, 255, 0.1);
                border-radius: 10px;
                padding: 5px;
            }
            
            .tab {
                flex: 1;
                padding: 10px 20px;
                text-align: center;
                cursor: pointer;
                border-radius: 8px;
                transition: all 0.3s ease;
            }
            
            .tab.active {
                background: rgba(255, 255, 255, 0.2);
                color: #3498db;
            }
            
            .tab-content {
                display: none;
            }
            
            .tab-content.active {
                display: block;
            }
            
            .upload-area {
                border: 2px dashed rgba(255, 255, 255, 0.3);
                border-radius: 10px;
                padding: 40px;
                text-align: center;
                cursor: pointer;
                transition: all 0.3s ease;
                margin-bottom: 20px;
            }
            
            .upload-area:hover {
                border-color: #3498db;
                background: rgba(52, 152, 219, 0.1);
            }
            
            .upload-area.dragover {
                border-color: #3498db;
                background: rgba(52, 152, 219, 0.2);
            }
            
            .upload-icon {
                font-size: 3rem;
                margin-bottom: 15px;
                opacity: 0.7;
            }
            
            .file-input {
                display: none;
            }
            
            .text-input {
                width: 100%;
                min-height: 120px;
                padding: 15px;
                border: 1px solid rgba(255, 255, 255, 0.3);
                border-radius: 10px;
                background: rgba(255, 255, 255, 0.1);
                color: white;
                font-size: 14px;
                resize: vertical;
            }
            
            .text-input::placeholder {
                color: rgba(255, 255, 255, 0.6);
            }
            
            .analyze-btn {
                width: 100%;
                padding: 15px;
                background: #3498db;
                border: none;
                border-radius: 10px;
                color: white;
                font-size: 16px;
                font-weight: bold;
                cursor: pointer;
                transition: all 0.3s ease;
                margin-top: 20px;
            }
            
            .analyze-btn:hover {
                background: #2980b9;
                transform: translateY(-1px);
                box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
            }
            
            .analyze-btn:disabled {
                opacity: 0.6;
                cursor: not-allowed;
                transform: none;
            }
            
            .preview-image {
                max-width: 100%;
                max-height: 300px;
                border-radius: 10px;
                margin: 20px 0;
            }
            
            .results-container {
                min-height: 400px;
            }
            
            .result-item {
                background: rgba(255, 255, 255, 0.1);
                border-radius: 10px;
                padding: 15px;
                margin-bottom: 15px;
                display: flex;
                justify-content: space-between;
                align-items: center;
            }
            
            .result-label {
                font-weight: bold;
            }
            
            .result-confidence {
                font-size: 1.2rem;
                color: #3498db;
            }
            
            .verdict {
                text-align: center;
                padding: 20px;
                border-radius: 10px;
                margin-top: 20px;
                font-size: 1.2rem;
                font-weight: bold;
            }
            
            .verdict.real {
                background: rgba(76, 175, 80, 0.2);
                border: 2px solid #4caf50;
                color: #4caf50;
            }
            
            .verdict.fake {
                background: rgba(244, 67, 54, 0.2);
                border: 2px solid #f44336;
                color: #f44336;
            }
            
            .loading {
                display: none;
                text-align: center;
                padding: 40px;
            }
            
            .spinner {
                border: 3px solid rgba(255, 255, 255, 0.3);
                border-radius: 50%;
                border-top: 3px solid #3498db;
                width: 40px;
                height: 40px;
                animation: spin 1s linear infinite;
                margin: 0 auto 20px;
            }
            
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
            
            .error {
                background: rgba(244, 67, 54, 0.2);
                border: 1px solid #f44336;
                color: #f44336;
                padding: 15px;
                border-radius: 10px;
                margin: 20px 0;
            }
            
            @media (max-width: 768px) {
                .main-content {
                    grid-template-columns: 1fr;
                }
                
                .header h1 {
                    font-size: 2rem;
                }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>DeepFake</h1>
                <p>Advanced AI-powered detection for images and text</p>
            </div>
            
            <div class="main-content">
                <div class="upload-section">
                    <div class="section-title">
                        Upload & Analyze
                    </div>
                    
                    <div class="tabs">
                        <div class="tab active" onclick="switchTab('image')">Image</div>
                        <div class="tab" onclick="switchTab('text')">Text</div>
                        <div class="tab" onclick="switchTab('video')">Video</div>
                    </div>
                    
                    <div id="image-tab" class="tab-content active">
                        <div class="upload-area" onclick="document.getElementById('imageInput').click()">
                            <div class="upload-icon">+</div>
                            <p>Click to upload an image or drag & drop</p>
                            <small>Supports: JPG, PNG, BMP, GIF, WebP</small>
                        </div>
                        <input type="file" id="imageInput" class="file-input" accept="image/*" onchange="handleImageUpload(event)">
                        <img id="previewImage" class="preview-image" style="display: none;">
                        <button id="analyzeImageBtn" class="analyze-btn" onclick="analyzeImage()" disabled>
                            Analyze Image
                        </button>
                    </div>
                    
                    <div id="text-tab" class="tab-content">
                        <textarea id="textInput" class="text-input" placeholder="Enter text to analyze for AI generation..."></textarea>
                        <button id="analyzeTextBtn" class="analyze-btn" onclick="analyzeText()">
                            Analyze Text
                        </button>
                    </div>
                    
                    <div id="video-tab" class="tab-content">
                        <div class="upload-area" onclick="document.getElementById('videoInput').click()">
                            <div class="upload-icon">+</div>
                            <p>Click to upload a video or drag & drop</p>
                            <small>Supports: MP4, AVI, MOV, MKV, WebM</small>
                        </div>
                        <input type="file" id="videoInput" class="file-input" accept="video/*" onchange="handleVideoUpload(event)">
                        <video id="previewVideo" class="preview-image" style="display: none;" controls></video>
                        <div id="videoInfo" style="display: none; margin: 10px 0; padding: 10px; background: rgba(255,255,255,0.1); border-radius: 5px;"></div>
                        <button id="analyzeVideoBtn" class="analyze-btn" onclick="analyzeVideo()" disabled>
                            Analyze Video
                        </button>
                    </div>
                </div>
                
                <div class="results-section">
                    <div class="section-title">
                        Detection Results
                    </div>
                    
                    <div class="results-container">
                        <div id="defaultMessage" style="text-align: center; padding: 40px; opacity: 0.7;">
                            <div style="font-size: 2rem; margin-bottom: 20px; font-weight: bold;">AI</div>
                            <p>Upload an image or enter text to start analysis</p>
                        </div>
                        
                        <div id="loadingMessage" class="loading">
                            <div class="spinner"></div>
                            <p>Analyzing with AI models...</p>
                        </div>
                        
                        <div id="resultsContent" style="display: none;"></div>
                    </div>
                </div>
            </div>
        </div>
        
        <script>
            let currentFile = null;
            
            function switchTab(tabName) {
                // Update tab buttons
                document.querySelectorAll('.tab').forEach(tab => tab.classList.remove('active'));
                event.target.classList.add('active');
                
                // Update tab content
                document.querySelectorAll('.tab-content').forEach(content => content.classList.remove('active'));
                document.getElementById(tabName + '-tab').classList.add('active');
                
                // Clear results
                clearResults();
            }
            
            function handleImageUpload(event) {
                const file = event.target.files[0];
                if (file) {
                    currentFile = file;
                    const reader = new FileReader();
                    reader.onload = function(e) {
                        const preview = document.getElementById('previewImage');
                        preview.src = e.target.result;
                        preview.style.display = 'block';
                        document.getElementById('analyzeImageBtn').disabled = false;
                    };
                    reader.readAsDataURL(file);
                    clearResults();
                }
            }
            
            function handleVideoUpload(event) {
                const file = event.target.files[0];
                if (file) {
                    currentFile = file;
                    const reader = new FileReader();
                    reader.onload = function(e) {
                        const preview = document.getElementById('previewVideo');
                        const info = document.getElementById('videoInfo');
                        
                        preview.src = e.target.result;
                        preview.style.display = 'block';
                        
                        // Show video info
                        const fileSize = (file.size / (1024 * 1024)).toFixed(2);
                        info.innerHTML = `
                            <strong>File: ${file.name}</strong><br>
                            Size: ${fileSize} MB<br>
                            Type: ${file.type}
                        `;
                        info.style.display = 'block';
                        
                        document.getElementById('analyzeVideoBtn').disabled = false;
                    };
                    reader.readAsDataURL(file);
                    clearResults();
                }
            }
            
            async function analyzeImage() {
                if (!currentFile) return;
                
                showLoading();
                
                const formData = new FormData();
                formData.append('file', currentFile);
                formData.append('model', 'Organika/sdxl-detector');
                
                try {
                    const response = await fetch('/analyze-image', {
                        method: 'POST',
                        body: formData
                    });
                    
                    const result = await response.json();
                    displayResults(result);
                } catch (error) {
                    showError('Failed to analyze image: ' + error.message);
                }
            }
            
            async function analyzeText() {
                const text = document.getElementById('textInput').value.trim();
                if (!text) {
                    showError('Please enter some text to analyze');
                    return;
                }
                
                showLoading();
                
                try {
                    const response = await fetch('/analyze-text', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({
                            text: text,
                            model: 'fakespot-ai/roberta-base-ai-text-detection-v1'
                        })
                    });
                    
                    const result = await response.json();
                    displayResults(result);
                } catch (error) {
                    showError('Failed to analyze text: ' + error.message);
                }
            }
            
            async function analyzeVideo() {
                if (!currentFile) return;
                
                showLoading();
                
                const formData = new FormData();
                formData.append('file', currentFile);
                formData.append('model', 'dima806/deepfake_vs_real_image_detection');
                formData.append('max_frames', '30');
                
                try {
                    const response = await fetch('/analyze-video', {
                        method: 'POST',
                        body: formData
                    });
                    
                    const result = await response.json();
                    displayVideoResults(result);
                } catch (error) {
                    showError('Failed to analyze video: ' + error.message);
                }
            }
            
            function showLoading() {
                document.getElementById('defaultMessage').style.display = 'none';
                document.getElementById('resultsContent').style.display = 'none';
                document.getElementById('loadingMessage').style.display = 'block';
            }
            
            function clearResults() {
                document.getElementById('defaultMessage').style.display = 'block';
                document.getElementById('resultsContent').style.display = 'none';
                document.getElementById('loadingMessage').style.display = 'none';
            }
            
            function displayResults(result) {
                document.getElementById('loadingMessage').style.display = 'none';
                document.getElementById('defaultMessage').style.display = 'none';
                
                const resultsContent = document.getElementById('resultsContent');
                resultsContent.style.display = 'block';
                
                if (!result.success) {
                    resultsContent.innerHTML = '<div class="error">Analysis failed. Please try again.</div>';
                    return;
                }
                
                let html = '';
                
                // Display individual results
                result.results.forEach((item, index) => {
                    html += `
                        <div class="result-item">
                            <div class="result-label">${item.label}</div>
                            <div class="result-confidence">${item.percentage.toFixed(2)}%</div>
                        </div>
                    `;
                });
                
                // Display verdict
                const verdictClass = result.is_deepfake ? 'fake' : 'real';
                html += `
                    <div class="verdict ${verdictClass}">
                        ${result.verdict}
                    </div>
                `;
                
                resultsContent.innerHTML = html;
            }
            
            function displayVideoResults(result) {
                document.getElementById('loadingMessage').style.display = 'none';
                document.getElementById('defaultMessage').style.display = 'none';
                
                const resultsContent = document.getElementById('resultsContent');
                resultsContent.style.display = 'block';
                
                if (!result.success) {
                    resultsContent.innerHTML = '<div class="error">Video analysis failed. Please try again.</div>';
                    return;
                }
                
                let html = '';
                
                // Video analysis summary
                html += `
                    <div style="margin-bottom: 20px; padding: 15px; background: rgba(255,255,255,0.1); border-radius: 10px;">
                        <h3>Video Analysis Summary</h3>
                        <p><strong>Total Frames:</strong> ${result.total_frames}</p>
                        <p><strong>Analyzed Frames:</strong> ${result.analyzed_frames}</p>
                        <p><strong>Processing Time:</strong> ${result.processing_time.toFixed(2)}s</p>
                        <p><strong>Average Confidence:</strong> ${result.average_confidence.toFixed(2)}%</p>
                    </div>
                `;
                
                // Frame-by-frame results (show first 10)
                if (result.results && result.results.length > 0) {
                    html += '<h4>Frame Analysis (First 10 frames):</h4>';
                    const framesToShow = result.results.slice(0, 10);
                    
                    framesToShow.forEach((frame, index) => {
                        const frameClass = frame.label.toLowerCase().includes('fake') ? 'fake' : 'real';
                        html += `
                            <div class="result-item" style="margin-bottom: 10px;">
                                <div>
                                    <strong>Frame ${frame.frame_number}</strong> 
                                    <small>(${frame.timestamp.toFixed(2)}s)</small><br>
                                    <span class="${frameClass}">${frame.label}</span>
                                </div>
                                <div class="result-confidence">${frame.percentage.toFixed(2)}%</div>
                            </div>
                        `;
                    });
                    
                    if (result.results.length > 10) {
                        html += `<p><em>... and ${result.results.length - 10} more frames</em></p>`;
                    }
                }
                
                // Overall verdict
                const verdictClass = result.is_deepfake ? 'fake' : 'real';
                html += `
                    <div class="verdict ${verdictClass}" style="margin-top: 20px;">
                        ${result.overall_verdict}
                    </div>
                `;
                
                resultsContent.innerHTML = html;
            }
            
            function showError(message) {
                document.getElementById('loadingMessage').style.display = 'none';
                document.getElementById('defaultMessage').style.display = 'none';
                
                const resultsContent = document.getElementById('resultsContent');
                resultsContent.style.display = 'block';
                resultsContent.innerHTML = `<div class="error">${message}</div>`;
            }
            
            // Drag and drop functionality
            const uploadArea = document.querySelector('.upload-area');
            
            uploadArea.addEventListener('dragover', (e) => {
                e.preventDefault();
                uploadArea.classList.add('dragover');
            });
            
            uploadArea.addEventListener('dragleave', () => {
                uploadArea.classList.remove('dragover');
            });
            
            uploadArea.addEventListener('drop', (e) => {
                e.preventDefault();
                uploadArea.classList.remove('dragover');
                
                const files = e.dataTransfer.files;
                if (files.length > 0) {
                    const file = files[0];
                    if (file.type.startsWith('image/')) {
                        document.getElementById('imageInput').files = files;
                        handleImageUpload({ target: { files: files } });
                    }
                }
            });
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.post("/analyze-image")
async def analyze_image(file: UploadFile = File(...), model: str = Form("Organika/sdxl-detector")):
    """Analyze uploaded image for deepfake detection."""
    try:
        # File type Validation
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Uploaded file Saving Temp
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_path = tmp_file.name
        
        # Get detector and analyze
        detector = get_detector()
        results = detector.detect_deepfake(tmp_path, model)
        
        # Temporary file Cleanup
        os.unlink(tmp_path)
        
        if results:
            return format_results(results)
        else:
            raise HTTPException(status_code=500, detail="Analysis failed")
            
    except Exception as e:
        logger.error(f"Image analysis error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze-text")
async def analyze_text(request: TextAnalysisRequest):
    """Analyze text for AI generation detection."""
    try:
        detector = get_detector()
        results = detector.classify_text(request.text, request.model)
        
        if results:
            return format_results(results)
        else:
            raise HTTPException(status_code=500, detail="Text analysis failed")
            
    except Exception as e:
        logger.error(f"Text analysis error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class VideoAnalysisRequest(BaseModel):
    """Request model for video analysis endpoint."""
    model: str = "dima806/deepfake_vs_real_image_detection"
    
    class Config:
        schema_extra = {
            "example": {
                "model": "dima806/deepfake_vs_real_image_detection"
            }
        }

class VideoDetectionResult(BaseModel):
    """Individual frame detection result."""
    frame_number: int
    timestamp: float
    label: str
    score: float
    percentage: float

class VideoAnalysisResponse(BaseModel):
    """Complete video analysis response with frame-by-frame results."""
    success: bool
    total_frames: int
    analyzed_frames: int
    results: List[VideoDetectionResult]
    overall_verdict: str
    average_confidence: float
    is_deepfake: bool
    processing_time: float

def extract_frames_from_video(video_path: str, max_frames: int = 30, interval: int = 1):
    """Extract frames from video for analysis."""
    try:
        import cv2
    except ImportError:
        raise ImportError("OpenCV is required for video processing. Install it with: pip install opencv-python-headless")
    
    frames = []
    timestamps = []
    frame_numbers = []
    
    try:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if frame_count > max_frames:
            step = frame_count // max_frames
        else:
            step = interval
        
        current_frame = 0
        extracted_count = 0
        
        while cap.isOpened() and extracted_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            if current_frame % step == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
                timestamps.append(current_frame / fps)
                frame_numbers.append(current_frame)
                extracted_count += 1
            
            current_frame += 1
        
        cap.release()
        return frames, timestamps, frame_numbers
        
    except Exception as e:
        logger.error(f"Error extracting frames: {e}")
        return [], [], []

def analyze_video_frames(frames, timestamps, frame_numbers, model_name):
    """Analyze extracted frames for deepfake detection."""
    detector = get_detector()
    results = []
    
    logger.info(f"Analyzing {len(frames)} frames using model: {model_name}")
    
    for i, (frame, timestamp, frame_num) in enumerate(zip(frames, timestamps, frame_numbers)):
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
                from PIL import Image
                img = Image.fromarray(frame)
                img.save(tmp_file.name, 'JPEG')
                tmp_path = tmp_file.name
            
            # Frame Analysis
            frame_results = detector.detect_deepfake(tmp_path, model_name)
            
            # Temp File Cleanup
            os.unlink(tmp_path)
            
            if frame_results and len(frame_results) > 0:
                top_result = frame_results[0]
                original_label = top_result.get('label', 'Unknown').lower()
                if 'human' in original_label:
                    mapped_label = 'REAL'
                elif 'artificial' in original_label or 'ia' in original_label or 'fake' in original_label:
                    mapped_label = 'FAKE'
                else:
                    mapped_label = top_result.get('label', 'Unknown').upper()
                
                results.append(VideoDetectionResult(
                    frame_number=frame_num,
                    timestamp=timestamp,
                    label=mapped_label,
                    score=top_result.get('score', 0),
                    percentage=top_result.get('score', 0) * 100
                ))
            
        except Exception as e:
            logger.error(f"Error analyzing frame {frame_num}: {e}")
            continue
    
    return results

@app.post("/analyze-video")
async def analyze_video(file: UploadFile = File(...), model: str = Form("dima806/deepfake_vs_real_image_detection"), max_frames: int = Form(30)):
    """Analyze uploaded video for deepfake detection."""
    import time
    start_time = time.time()
    
    try:
        # File Type Validation
        if not file.content_type.startswith('video/'):
            raise HTTPException(status_code=400, detail="File must be a video")
        
        # Save uploaded video temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_path = tmp_file.name
        
        # Video Frames Extraction
        frames, timestamps, frame_numbers = extract_frames_from_video(tmp_path, max_frames)
        
        if not frames:
            os.unlink(tmp_path)
            raise HTTPException(status_code=500, detail="Failed to extract frames from video")
        
        # Frames Analysis
        results = analyze_video_frames(frames, timestamps, frame_numbers, model)
        
        # Temp Vid File Cleanup
        os.unlink(tmp_path)
        
        if not results:
            raise HTTPException(status_code=500, detail=f"No frames could be analyzed. Extracted {len(frames)} frames from video, but analysis failed for all frames. Please check if the model '{model}' is available.")
        
        # Stats Calc
        total_frames = len(frame_numbers) if frame_numbers else len(frames)
        analyzed_frames = len(results)
        
        # Verdict Determination using weighted confidence and threshold
        fake_scores = []
        real_scores = []
        
        for result in results:
            if result.label == 'FAKE':
                fake_scores.append(result.score)
            else:
                real_scores.append(result.score)
        
        # Calculate statistics
        avg_fake_confidence = sum(fake_scores) / len(fake_scores) if fake_scores else 0
        avg_real_confidence = sum(real_scores) / len(real_scores) if real_scores else 0
        
        fake_count = len(fake_scores)
        real_count = len(real_scores)
        fake_percentage = (fake_count / analyzed_frames) * 100 if analyzed_frames > 0 else 0
        
        # Determine verdict using multiple criteria:
        # 1. If fake frames exceed 15% threshold, mark as deepfake
        # 2. Otherwise use weighted scoring (count * confidence)
        
        if fake_percentage >= 15:
            # Suspicious: significant fake frames detected
            is_deepfake = True
            average_confidence = avg_fake_confidence * 100
            verdict = f"DEEPFAKE DETECTED - {fake_count}/{analyzed_frames} frames ({fake_percentage:.1f}% fake, {average_confidence:.1f}% avg confidence)"
        else:
            # Use weighted scoring for final determination
            fake_weight = fake_count * avg_fake_confidence
            real_weight = real_count * avg_real_confidence
            
            if fake_weight > real_weight:
                is_deepfake = True
                average_confidence = avg_fake_confidence * 100
                verdict = f"DEEPFAKE DETECTED - {fake_count}/{analyzed_frames} frames ({average_confidence:.1f}% avg confidence)"
            else:
                is_deepfake = False
                average_confidence = avg_real_confidence * 100
                verdict = f"REAL VIDEO - {real_count}/{analyzed_frames} frames ({average_confidence:.1f}% avg confidence)"
        
        processing_time = time.time() - start_time
        
        return VideoAnalysisResponse(
            success=True,
            total_frames=total_frames,
            analyzed_frames=analyzed_frames,
            results=results,
            overall_verdict=verdict,
            average_confidence=average_confidence,
            is_deepfake=is_deepfake,
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Video analysis error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health", summary="Health Check")
async def health_check():
    """
    Check if the API service is running properly.
    
    Returns:
        Status information about the service
    """
    return {
        "status": "healthy", 
        "message": "Deepfake Detection API is running",
        "version": "1.0.0"
    }



def main():
    """
    Start the FastAPI application server.
    
    This function configures and runs the web server with appropriate settings
    for development and production environments.
    """
    logger.info(" Starting DeepFake Detection API server...")
    
    # Server Config
    config = {
        "app": "fastapi_app:app",
        "host": "127.0.0.1",
        "port": 8000,
        "reload": True,  
        "log_level": "info"
    }
    
    try:
        uvicorn.run(**config)
    except KeyboardInterrupt:
        logger.info(" Server shutdown requested by user")
    except Exception as e:
        logger.error(f" Server startup failed: {e}")
        raise

if __name__ == "__main__":
    main()
