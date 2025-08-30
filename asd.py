import cv2
import numpy as np
import matplotlib.pyplot as plt

image = ('image.jpg')

def display_image(title, image):
  plt.figure(figsize=(10, 10))
  if len(image.shape) == 2:
    plt.imshow(image, cmap='gray')
  else:
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
  plt.title(title)
  plt.imshow(image)
  plt.axis('off')

def interactive_edge_detection(image_path):
  cv2.imread('image.jpg')
  if image is None:
    print('Error: Image not found.')
    return

gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
display_image('Original Grayscale image', gray_image)

print('Select an option for edge detection:')
print('1. Sobel')
print('2. Canny')
print('3. Laplacian')
print('4. Gaussian Smoothing')
print('5. Median Filtering')
print('6. Exit')

while True:
  choice = input('Enter your choice (1-6): ')
  if choice == '1':
    sobel_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
    combined_sobel = cv2.bitwise_or(sobel_x.astype(np.uint8), sobel_y.astype(np.uint8))
    display_image('Sobel Edge Detection', combined_sobel)

  elif choice == 2:
    print('Adjust thresholds for Canny edge detection (default: 100, 200)')
    lower = int(input('Enter lower threshold: '))
    upper = int(input('Enter upper threshold: '))
    edges = cv2.Canny(gray_image, lower, upper)
    display_image('Canny Edge Detection', edges)
  elif choice == 3:
    laplacian = cv2.Laplacian(gray_image, cv2.CV_64F)
    display_image('Laplacian Edge Detection', laplacian)
  elif choice == 4:
    print('Adjust kernel size for Gaussian smoothing (MUST BE ODD) (default: 5)')
    kernel_size = int(input('Enter kernel size: '))
    blurred = cv2.GaussianBlur(gray_image, (kernel_size, kernel_size), 0)
    display_image('Gaussian Smoothing', blurred)
  elif choice == 5:
    print('Adjust kernel size for Median filtering (MUST BE ODD) (default: 5)')
    kernel_size = int(input('Enter kernel size: '))
    median = cv2.medianBlur(gray_image, kernel_size)
    display_image('Median Filtering', median)
  elif choice == 6:
    print('Exiting...')
    break
  else:
    print('Invalid choice. Please try again.')
interactive_edge_detection('image.jpg')
