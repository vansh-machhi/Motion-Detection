import cv2

# Start video capture from webcam (0 = default camera)
cap = cv2.VideoCapture(0)

# Read two initial frames
ret, frame1 = cap.read()
ret, frame2 = cap.read()

while cap.isOpened():

    # Find difference between two frames
    diff = cv2.absdiff(frame1, frame2)

    # Convert to grayscale
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

    # Apply blur to remove noise
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Apply threshold to get binary image
    _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)

    # Dilate image to fill gaps
    dilated = cv2.dilate(thresh, None, iterations=3)

    # Find contours of moving objects
    contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        # Ignore small movements
        if cv2.contourArea(contour) < 1000:
            continue

        # Draw rectangle around moving object
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(frame1, (x, y), (x+w, y+h), (0,255,0), 2)

    # Show results
    cv2.imshow("Motion Detection", frame1)
    cv2.imshow("Threshold", thresh)

    # Update frames
    frame1 = frame2
    ret, frame2 = cap.read()

    # Press ESC to exit
    if not ret or cv2.waitKey(30) & 0xFF == 27:
        break

# Release camera
cap.release()
cv2.destroyAllWindows()