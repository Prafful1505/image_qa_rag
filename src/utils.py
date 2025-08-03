import os

def ensure_dir(directory):
    """Create directory if it doesn't exist."""
    os.makedirs(directory, exist_ok=True)

def list_images(image_dir):
    """List all image files in a directory."""
    return [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]