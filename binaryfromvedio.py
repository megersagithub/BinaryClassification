import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load the trained model (adjust path if needed)
model = load_model('D:/mag/binary calssification/models/chair.h5')  # Replace with your saved model path

# Define preprocessing function for a single frame
def preprocess_frame(frame, target_size=(512, 512)):
    # Resize the frame to model's input size
    frame_resized = cv2.resize(frame, target_size)
    # Convert to grayscale
    frame_gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
    # Normalize pixel values to [0, 1]
    frame_norm = frame_gray / 255.0
    # Add channel dimension (grayscale: 1 channel)
    frame_norm = np.expand_dims(frame_norm, axis=-1)
    # Add batch dimension (shape: (1, 512, 512, 1))
    frame_norm = np.expand_dims(frame_norm, axis=0)
    return frame_norm

# Initialize camera (0 for default webcam, try 1 or 2 if 0 fails)
cap = cv2.VideoCapture(0)

# Check if camera opened successfully
if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame from camera.")
        break

    # Preprocess the frame
    preprocessed_frame = preprocess_frame(frame)

    # Predict using the model
    prediction = model.predict(preprocessed_frame, verbose=0)[0][0]  # Sigmoid output (probability)

    # Interpret prediction
    label = 'Chair' if prediction > 0.5 else 'Back'
    confidence = prediction if prediction > 0.5 else 1 - prediction
    text = f"{label} ({confidence:.2f})"

    # Render the result on the frame
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    # Display the frame
    cv2.imshow('Live Prediction', frame)

    # Exit loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close windows
cap.release()
cv2.destroyAllWindows()