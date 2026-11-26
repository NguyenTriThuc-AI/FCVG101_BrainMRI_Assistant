"""Basic intent-routing checks."""
from intent_router import detect_intent

cases={
    'please calibrate camera':'Camera calibration',
    'find feature matches between two images':'Feature matching',
    'classify this MRI':'Classification',
    'detect ORB keypoints':'Feature detection',
    'show FFT frequency spectrum':'Frequency analysis',
    'find edges with canny':'Edge detection',
    'apply a gaussian filter':'Filtering',
    'measure image sharpness':'Overview',
}
for query,expected in cases.items():
    actual=detect_intent(query)
    assert actual==expected,(query,actual,expected)
print(f'Intent routing passed {len(cases)} tests.')
