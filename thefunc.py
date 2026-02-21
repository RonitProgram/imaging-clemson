import cv2
import numpy as np

def getcontours(eb_rng):
    gray_eb = cv2.cvtColor(eb_rng, cv2.COLOR_BGR2GRAY)
    edged = cv2.Canny(gray_eb, 0, 255)
    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    max1 = []
    for contour in contours:
        if cv2.contourArea(contour) > 250:
            max1.append(contour)

    return max1

def my_function(x):
    return x * 2

def extract(right_box):
    gray = cv2.cvtColor(right_box, cv2.COLOR_BGR2GRAY)

    diff = cv2.absdiff(right_box, cv2.merge([gray, gray, gray]))
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

    _, mask = cv2.threshold(diff_gray, 20, 255, cv2.THRESH_BINARY)

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))

    ncontours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    largest = max(ncontours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(largest)

    img_box = right_box.copy()
    cv2.rectangle(img_box, (x, y), (x+w, y+h), (0, 255, 0), 2)

    return x, y, w, h, diff
    # cv2.imshow("Detected Box", img_box)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()