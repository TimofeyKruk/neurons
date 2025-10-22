from transformers import AutoImageProcessor, AutoModel
from PIL import Image
import requests
import cv2 as cv
import matplotlib.pyplot as plt

img_logo = cv.imread('DATA/neurons_logo.jpg', cv.IMREAD_GRAYSCALE)
img_frame = Image.open("DATA/neurons_frame.jpg")

processor = AutoImageProcessor.from_pretrained('facebook/dinov2-small')
model = AutoModel.from_pretrained('facebook/dinov2-small')

inputs = processor(images=img_frame, return_tensors="pt")
outputs = model(**inputs)
last_hidden_states = outputs.last_hidden_state

plt.imshow(last_hidden_states)
print("Done")