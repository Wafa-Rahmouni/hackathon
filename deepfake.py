
import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, Optional

from huggingface_hub import InferenceClient
from huggingface_hub.utils import HfHubHTTPError

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DeepfakeDetector:
    """A class to handle deepfake detection using Hugging Face models."""
    
    def __init__(self, api_key: str, model_name: str = "Organika/sdxl-detector"):
        """
        Initialize the deepfake detector.
        
        Args:
            api_key (str): Hugging Face API key
            model_name (str): Model to use for detection
        """
        self.api_key = api_key
        self.model_name = model_name
        self.client = None
        self._initialize_client()
    
    def _initialize_client(self) -> None:
        """Initialize the Hugging Face client."""
        try:
            self.client = InferenceClient(
                provider="hf-inference",
                api_key=self.api_key,
            )
            logger.info("Successfully initialized Hugging Face client")
        except Exception as e:
            logger.error(f"Failed to initialize client: {e}")
            raise
    
    def validate_image_path(self, image_path: str) -> bool:
        """Validate if the image path exists and is a valid image file."""
        path = Path(image_path)
        
        if not path.exists():
            logger.error(f"Image file not found: {image_path}")
            return False
        
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
        if path.suffix.lower() not in valid_extensions:
            logger.error(f"Unsupported image format: {path.suffix}")
            return False
        
        return True
    
    def detect_deepfake(self, image_path: str) -> Optional[Dict[str, Any]]:
        """
        Detect if an image is a deepfake.
        
        Args:
            image_path (str): Path to the image file
            
        Returns:
            Dict containing detection results or None if failed
        """
        if not self.validate_image_path(image_path):
            return None
        
        try:
            logger.info(f"Analyzing image: {image_path}")
            result = self.client.image_classification(
                image_path, 
                model=self.model_name
            )
            
            logger.info("Analysis completed successfully")
            return result
            
        except HfHubHTTPError as e:
            logger.error(f"Hugging Face API error: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error during detection: {e}")
            return None
    
    def format_results(self, results: Dict[str, Any]) -> str:
        """Format detection results for display."""
        if not results:
            return "No results to display"
        
        output = "\n" + "="*50 + "\n"
        output += "DEEPFAKE DETECTION RESULTS\n"
        output += "="*50 + "\n"
        
        for i, prediction in enumerate(results, 1):
            label = prediction.get('label', 'Unknown')
            confidence = prediction.get('score', 0) * 100
            
            output += f"{i}. {label}: {confidence:.2f}%\n"
        
        # Determine overall verdict
        if results:
            top_prediction = results[0]
            is_deepfake = 'fake' in top_prediction.get('label', '').lower()
            confidence = top_prediction.get('score', 0) * 100
            
            output += "\n" + "-"*30 + "\n"
            if is_deepfake:
                output += f"⚠️  VERDICT: Likely DEEPFAKE (Confidence: {confidence:.2f}%)\n"
            else:
                output += f"✅ VERDICT: Likely REAL (Confidence: {confidence:.2f}%)\n"
            output += "-"*30 + "\n"
        
        return output

def main():
    """Main function to run the deepfake detector."""
    parser = argparse.ArgumentParser(
        description="Detect deepfake images using Hugging Face models"
    )
    parser.add_argument(
        "image_path", 
        nargs='?', 
        default="photo_2025-11-18_08-28-43.jpg",
        help="Path to the image file to analyze (default:photo_2025-11-18_08-28-43.jpg)"
    )
    parser.add_argument(
        "--model", 
        default="Organika/sdxl-detector",
        help="Hugging Face model to use for detection"
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Hugging Face API key (can also use HF_TOKEN env var)"
    )
    parser.add_argument(
        "--verbose", 
        "-v", 
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Get API key from args or environment
    api_key = args.api_key or os.environ.get("HF_TOKEN")
    if not api_key:
        logger.error("No API key provided. Use --api-key or set HF_TOKEN environment variable")
        sys.exit(1)
    
    try:
        # Initialize detector
        detector = DeepfakeDetector(api_key, args.model)
        
        # Perform detection
        results = detector.detect_deepfake(args.image_path)
        
        if results:
            print(detector.format_results(results))
        else:
            logger.error("Detection failed")
            sys.exit(1)
            
    except KeyboardInterrupt:
        logger.info("Detection interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()