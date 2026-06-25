import cv2
import numpy as np

img = cv2.imread('DSC00337.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    print("Image not found!")
    exit()

subset = img[0:10, 0:10].copy()
blurred = cv2.GaussianBlur(subset, (3, 3), 0)

# Safer noise addition
noise = np.random.normal(0, 10, subset.shape).astype(np.int16)
noisy_blurred = np.clip(blurred.astype(np.int16) + noise, 0, 255).astype(np.uint8)

deblurred = cv2.GaussianBlur(noisy_blurred, (3, 3), 0)
output = cv2.cvtColor(deblurred, cv2.COLOR_GRAY2BGR)

# Draw values
for i in range(10):
    for j in range(10):
        dn = int(deblurred[i, j])
        cv2.putText(output, str(dn), (j*10+1, i*10+9), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 1)

# Scale up the image by 10x
scaled_output = cv2.resize(output, (output.shape[1]*10, output.shape[0]*10), interpolation=cv2.INTER_NEAREST)

cv2.imshow("Scaled Output", scaled_output)
cv2.waitKey(0)
cv2.destroyAllWindows()

