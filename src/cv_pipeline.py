"""Classical CV utilities for the FCVG101 coursework."""
from pathlib import Path
import cv2
import numpy as np

def load_image(path_or_bytes):
    if isinstance(path_or_bytes, (str, Path)):
        image = cv2.imread(str(path_or_bytes))
    else:
        arr = np.frombuffer(path_or_bytes, np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image.")
    return image

def filter_images(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    box = cv2.blur(image, (5, 5))
    gaussian = cv2.GaussianBlur(image, (5, 5), 1.2)
    median = cv2.medianBlur(image, 5)
    return {"Original": image, "Box (5x5)": box, "Gaussian (5x5)": gaussian,
            "Median (5x5)": median, "Grayscale": gray}

def gradients_edges(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    magnitude_vis = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    canny = cv2.Canny(gray, 100, 200)
    return {"Sobel X": cv2.convertScaleAbs(gx), "Sobel Y": cv2.convertScaleAbs(gy),
            "Gradient magnitude": magnitude_vis, "Canny": canny}

def frequency_analysis(image, cutoff=30):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    f = np.fft.fft2(gray)
    fs = np.fft.fftshift(f)
    magnitude = 20 * np.log(np.abs(fs) + 1)
    h, w = gray.shape
    yy, xx = np.ogrid[:h, :w]
    center = (h // 2, w // 2)
    mask = ((xx-center[1])**2 + (yy-center[0])**2 <= cutoff**2).astype(np.float32)
    filtered = np.fft.ifft2(np.fft.ifftshift(fs * mask)).real
    filtered = np.clip(filtered, 0, 255).astype(np.uint8)
    mag_vis = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return {"FFT magnitude": mag_vis, "Low-pass filtered": filtered}

def harris(image, max_points=250):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_f = np.float32(gray)
    response = cv2.cornerHarris(gray_f, 2, 3, 0.04)
    response = cv2.dilate(response, None)
    threshold = 0.01 * response.max()
    ys, xs = np.where(response > threshold)
    if len(xs) > max_points:
        order = np.argsort(response[ys, xs])[-max_points:]
        xs, ys = xs[order], ys[order]
    out = image.copy()
    for x, y in zip(xs, ys):
        cv2.circle(out, (int(x), int(y)), 2, (0, 0, 255), -1)
    return out, int(len(xs))

def detect_features(image, method="ORB"):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if method.upper() == "SIFT" and hasattr(cv2, "SIFT_create"):
        detector = cv2.SIFT_create()
    else:
        detector = cv2.ORB_create(nfeatures=1000)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    out = cv2.drawKeypoints(image, keypoints, None, color=(0, 255, 0),
                            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    return out, keypoints, descriptors, detector

def match_features(image1, image2, method="ORB", ratio=0.75):
    _, kp1, des1, detector = detect_features(image1, method)
    gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)
    kp2, des2 = detector.detectAndCompute(gray2, None)
    if des1 is None or des2 is None or len(des1) < 2 or len(des2) == 0:
        return None, 0
    if method.upper() == "SIFT" and hasattr(cv2, "SIFT_create"):
        matcher = cv2.BFMatcher(cv2.NORM_L2)
    else:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(des1, des2, k=2)
    good = [m for pair in pairs if len(pair) == 2 for m, n in [pair] if m.distance < ratio*n.distance]
    vis = cv2.drawMatches(image1, kp1, image2, kp2, good, None,
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    return vis, len(good)

def image_metrics(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {
        "width": int(image.shape[1]), "height": int(image.shape[0]),
        "channels": int(image.shape[2]) if image.ndim == 3 else 1,
        "mean_intensity": float(np.mean(gray)),
        "std_intensity": float(np.std(gray)),
        "laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var())
    }
