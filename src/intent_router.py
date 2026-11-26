"""Lightweight keyword-based request routing for the assistant UI."""
def detect_intent(text):
    text=(text or '').lower()
    if any(k in text for k in ['calibrat','checkerboard','intrinsic','distortion']):return 'Camera calibration'
    if any(k in text for k in ['match','two image','compare view','correspondence']):return 'Feature matching'
    if any(k in text for k in ['classif','tumor','tumour','predict','diagnos']):return 'Classification'
    if any(k in text for k in ['feature','orb','sift','harris','corner','keypoint']):return 'Feature detection'
    if any(k in text for k in ['frequency','fft','spectrum','low pass','low-pass']):return 'Frequency analysis'
    if any(k in text for k in ['edge','sobel','canny','gradient']):return 'Edge detection'
    if any(k in text for k in ['filter','smooth','denoise','blur','median','gaussian']):return 'Filtering'
    if any(k in text for k in ['measure','metric','sharp','quality','analyze','analyse','overview']):return 'Overview'
    return 'Overview'
