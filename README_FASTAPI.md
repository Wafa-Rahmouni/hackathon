# DeepFake Detection API

A comprehensive web application for verifying fake content including images, text, and videos using AI-powered detection models from Hugging Face.

## Overview

This FastAPI-based application provides a professional AI detection service with both REST API endpoints and an interactive web interface. It uses state-of-the-art machine learning models to analyze content and determine authenticity.

## Features

- **Image Analysis**: Detect deepfake and AI-generated images using advanced computer vision models
- **Text Analysis**: Identify AI-generated text content with high accuracy
- **Video Analysis**: Frame-by-frame analysis of videos to detect manipulated content
- **Web Interface**: Modern, responsive HTML interface with real-time results
- **REST API**: Programmatic access to all detection capabilities
- **Error Handling**: Comprehensive error handling and validation
- **CORS Support**: Cross-origin resource sharing enabled for integration
- **Logging**: Detailed logging for monitoring and debugging

## System Requirements

- Python 3.7 or higher
- Hugging Face API token (optional, default token included)
- Internet connection for model inference

## Installation

1. Install required dependencies:
```bash
pip install -r requirements_fastapi.txt
```

2. Set up your Hugging Face API token (optional):
```bash
set HF_TOKEN=your_token_here
```

If no token is provided, the application uses a default token for basic functionality.

## Running the Application

Start the FastAPI server:
```bash
python fastapi_app.py
```

The application will start on `http://localhost:8000`

Access the web interface at:
- Main interface: `http://localhost:8000/`
- API documentation: `http://localhost:8000/api/docs`
- Alternative API docs: `http://localhost:8000/api/redoc`

## Web Interface

The application provides a user-friendly interface with three main tabs:

### Image Tab
- Upload images in JPG, PNG, BMP, GIF, or WebP format
- Drag and drop support
- Real-time image preview
- Instant deepfake detection results

### Text Tab
- Enter text for AI-generation analysis
- Supports long-form content
- Identifies AI-generated text patterns
- Confidence scoring

### Video Tab
- Upload video files (MP4, AVI, MOV, MKV, WebM)
- Frame-by-frame analysis
- Processing time tracking
- Summary statistics

## API Endpoints

### Image Analysis
**POST** `/analyze-image`

Upload an image file for deepfake detection.

Request:
- Content-Type: multipart/form-data
- Parameters:
  - `file`: Image file (required)
  - `model`: Model identifier (optional, default: Organika/sdxl-detector)

Response:
```json
{
  "success": true,
  "results": [
    {
      "label": "REAL",
      "score": 0.85,
      "percentage": 85.0
    }
  ],
  "verdict": "REAL (Confidence: 85.00%)",
  "confidence": 85.0,
  "is_deepfake": false
}
```

### Text Analysis
**POST** `/analyze-text`

Analyze text for AI generation.

Request:
```json
{
  "text": "Your text to analyze",
  "model": "fakespot-ai/roberta-base-ai-text-detection-v1"
}
```

Response:
```json
{
  "success": true,
  "results": [
    {
      "label": "REAL",
      "score": 0.92,
      "percentage": 92.0
    }
  ],
  "verdict": "REAL (Confidence: 92.00%)",
  "confidence": 92.0,
  "is_deepfake": false
}
```

### Video Analysis
**POST** `/analyze-video`

Analyze video file for deepfake detection.

Request:
- Content-Type: multipart/form-data
- Parameters:
  - `file`: Video file (required)
  - `model`: Model identifier (optional)
  - `max_frames`: Maximum frames to analyze (optional, default: 30)

Response:
```json
{
  "success": true,
  "total_frames": 150,
  "analyzed_frames": 30,
  "processing_time": 45.5,
  "average_confidence": 87.3,
  "results": [
    {
      "frame_number": 1,
      "timestamp": 0.0,
      "label": "REAL",
      "percentage": 88.5
    }
  ],
  "overall_verdict": "REAL (Confidence: 87.30%)",
  "is_deepfake": false
}
```

## Supported Models

### Image Detection
- **Organika/sdxl-detector** (default): Detects AI-generated images from SDXL and similar models
- **dima806/deepfake_vs_real_image_detection**: General deepfake detection

### Text Detection
- **fakespot-ai/roberta-base-ai-text-detection-v1** (default): Identifies AI-generated text

## Response Format

All API responses follow a standardized format:

- `success`: Boolean indicating operation success
- `results`: Array of detection results with labels and confidence scores
- `verdict`: Human-readable verdict string
- `confidence`: Overall confidence percentage
- `is_deepfake`: Boolean indicating if content is likely fake

## Supported File Formats

### Images
- JPEG (.jpg, .jpeg)
- PNG (.png)
- BMP (.bmp)
- GIF (.gif)
- WebP (.webp)

### Videos
- MP4 (.mp4)
- AVI (.avi)
- MOV (.mov)
- MKV (.mkv)
- WebM (.webm)

## Error Handling

The application handles various error scenarios:

- **Invalid file format**: Returns error message with supported formats
- **File not found**: Validates file existence before processing
- **API errors**: Graceful handling of Hugging Face API failures
- **Network issues**: Timeout and connection error handling
- **Invalid input**: Validation of request parameters

## Configuration

### Environment Variables

- `HF_TOKEN`: Hugging Face API token for model access
- Default token is included for basic functionality

### Application Settings

- **Host**: localhost
- **Port**: 8000
- **CORS**: Enabled for all origins (configure for production)
- **Logging Level**: INFO

## Performance Considerations

- Image analysis typically completes in 5-15 seconds
- Text analysis completes in 2-5 seconds
- Video analysis depends on file size and frame count
- Frame sampling: Default 30 frames per video

## Production Deployment

For production use:

1. Configure specific CORS origins instead of allowing all
2. Use environment variables for API tokens
3. Implement rate limiting
4. Add authentication/authorization
5. Use a production WSGI server (Gunicorn, Uvicorn with multiple workers)
6. Enable HTTPS/SSL
7. Monitor logs and performance metrics

Example production startup:
```bash
uvicorn fastapi_app:app --host 0.0.0.0 --port 8000 --workers 4
```

## Troubleshooting

### API Token Issues
- Ensure HF_TOKEN environment variable is set correctly
- Check token validity on Hugging Face website
- Verify internet connection

### Model Loading Errors
- Check internet connectivity
- Verify Hugging Face API availability
- Ensure sufficient disk space for model caching

### File Upload Issues
- Verify file format is supported
- Check file size limits
- Ensure proper file permissions

## Architecture

The application consists of:

- **DeepfakeDetector Class**: Core detection engine handling model interactions
- **FastAPI App**: REST API server with CORS middleware
- **HTML Interface**: Interactive web UI with JavaScript frontend
- **Response Models**: Pydantic models for request/response validation

## Logging

Application logs include:
- Model initialization status
- Analysis progress and completion
- Error messages and stack traces
- API request/response information

View logs in console output or configure file logging as needed.

## License

University of Saida Team - Version 1.0.0

## Support

For issues or questions, refer to:
- Hugging Face documentation: https://huggingface.co/docs
- FastAPI documentation: https://fastapi.tiangolo.com/
- Application logs for detailed error information
