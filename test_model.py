import numpy as np
from model import load_or_build_model
from preprocessing import preprocess_canvas_image
from PIL import Image, ImageDraw

# Create a simple test image
def create_test_image():
    img = Image.new("RGB", (320, 320), "white")
    draw = ImageDraw.Draw(img)
    # Draw a simple circle
    draw.ellipse([100, 100, 200, 200], fill="black")
    return img

# Test the model
def test_model():
    # Load categories
    with open("labels.txt", "r") as f:
        categories = [line.strip() for line in f if line.strip()]
    
    # Load model
    model = load_or_build_model(
        model_path="models/sketch_cnn.h5",
        input_shape=(64, 64, 1),
        num_classes=len(categories)
    )
    
    # Create test image
    test_img = create_test_image()
    
    # Preprocess and predict
    batch = preprocess_canvas_image(test_img)
    predictions = model.predict(batch, verbose=0)
    
    # Get top 5 predictions
    top_indices = np.argsort(predictions[0])[-5:][::-1]
    top_probs = predictions[0][top_indices]
    
    print("Top 5 predictions:")
    for i, (idx, prob) in enumerate(zip(top_indices, top_probs)):
        if idx < len(categories):
            print(f"{i+1}. {categories[idx]}: {prob*100:.2f}%")

if __name__ == "__main__":
    test_model()