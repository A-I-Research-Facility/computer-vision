import cv2

img = cv2.imread('man.jpg')

resized = cv2.resize(img, (640, 480))
greyscaled = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(img, (15, 15), 0)
edges = cv2.Canny(img, 100, 200)

cv2.imshow('resized image', resized)
cv2.imshow('greyscaled image', greyscaled)
cv2.imshow('blurred image', blurred)
cv2.imshow('edges of image', edges)

cv2.waitKey(0)
cv2.destroyAllWindows()
