"""Checkerboard camera calibration for FCVG101.

Usage:
  python src/calibrate.py --images data/calibration --output outputs/calibration

Assumptions : 6 x 9 inner corners; 20 mm square size. All images are rotated
into portrait orientation and resized to a common 1071 x 1428 working size.
The resulting focal lengths are therefore in working-resolution pixels.
"""
import argparse, glob, json, os
import cv2
import numpy as np
from PIL import Image, ImageOps



def normalize_image(path, target_size=(1071, 1428)):
   


    try:
        # Read image using PIL (more tolerant of image encodings)
        with Image.open(path) as pil_image:
            pil_image = ImageOps.exif_transpose(pil_image)
            pil_image = pil_image.convert("RGB")
            image = np.array(pil_image)

        # Convert RGB to BGR for OpenCV
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        h, w = image.shape[:2]

        if w > h:
            image = cv2.rotate(
                image,
                cv2.ROTATE_90_CLOCKWISE
            )

        image = cv2.resize(
            image,
            target_size,
            interpolation=cv2.INTER_AREA
        )

        return image

    except Exception as e:
        raise ValueError(
            f"Cannot read image: {path}. Reason: {e}"
        )



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--images', required=True, help='Folder containing calibration images')
    parser.add_argument('--output', default='outputs/calibration')
    parser.add_argument('--square-size-mm', type=float, default=20.0)
    parser.add_argument('--columns', type=int, default=6, help='Inner corners across the board')
    parser.add_argument('--rows', type=int, default=9, help='Inner corners down the board')
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    target_size = (1071, 1428)
    pattern = (args.columns, args.rows)
    object_template = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    object_template[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2)
    object_template *= args.square_size_mm
    object_points, image_points, names = [], [], []

    paths = sorted(p for p in glob.glob(os.path.join(args.images, '*'))
                   if p.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')))
    for path in paths:
        image = normalize_image(path, target_size)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCornersSB(
            gray, pattern,
            flags=cv2.CALIB_CB_EXHAUSTIVE + cv2.CALIB_CB_ACCURACY)
        if not found:
            print('Checkerboard not detected:', os.path.basename(path))
            continue
        object_points.append(object_template.copy())
        image_points.append(corners.astype(np.float32))
        names.append(os.path.basename(path))
        preview = image.copy()
        cv2.drawChessboardCorners(preview, pattern, corners, found)
        cv2.imwrite(os.path.join(args.output, os.path.splitext(os.path.basename(path))[0] + '_corners.jpg'), preview)

    if len(names) < 3:
        raise RuntimeError(f'Need at least 3 successful detections; found {len(names)}')
    rms, camera_matrix, distortion, rotations, translations = cv2.calibrateCamera(
        object_points, image_points, target_size, None, None)
    per_image_error = {}
    for name, obj, img, rvec, tvec in zip(names, object_points, image_points, rotations, translations):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, camera_matrix, distortion)
        error = cv2.norm(img, projected, cv2.NORM_L2) / (len(projected) ** 0.5)
        per_image_error[name] = float(error)

    for path in paths:
        image = normalize_image(path, target_size)
        undistorted = cv2.undistort(image, camera_matrix, distortion)
        stem = os.path.splitext(os.path.basename(path))[0]
        cv2.imwrite(os.path.join(args.output, stem + '_original.jpg'), image)
        cv2.imwrite(os.path.join(args.output, stem + '_undistorted.jpg'), undistorted)

    results = {
        'used_images': names,
        'image_size_working_pixels': list(target_size),
        'inner_corner_pattern_columns_rows': list(pattern),
        'square_size_mm_assumed': args.square_size_mm,
        'rms_reprojection_error_px': float(rms),
        'camera_matrix_K': camera_matrix.tolist(),
        'distortion_coefficients_k1_k2_p1_p2_k3': distortion.ravel().tolist(),
        'per_image_reprojection_error_px': per_image_error,
        'interpretation': 'ApEproximate calibration. Physical square size was assumed, not independently measured; focal lengths are in working-resolution pixels.'
    }
    with open(os.path.join(args.output, 'calibration_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


def calibrate(images_dir, pattern=(6, 9), square_size_m=0.02,
              output_json='outputs/calibration/calibration_results.json'):

    target_size = (1071, 1428)

    os.makedirs(os.path.dirname(output_json) or '.', exist_ok=True)

    object_template = np.zeros(
        (pattern[0] * pattern[1], 3), np.float32
    )

    object_template[:, :2] = np.mgrid[
        0:pattern[0], 0:pattern[1]
    ].T.reshape(-1, 2)

    # Use metres as the translation unit
    object_template *= square_size_m

    object_points = []
    image_points = []
    names = []
    original_images = {}

    paths = sorted(
        p for p in glob.glob(os.path.join(images_dir, '*'))
        if p.lower().endswith(
            ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
        )
    )

    for path in paths:
        image = normalize_image(path, target_size)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        found, corners = cv2.findChessboardCornersSB(
            gray,
            pattern,
            flags=cv2.CALIB_CB_EXHAUSTIVE +
                  cv2.CALIB_CB_ACCURACY
        )

        if not found:
            continue

        object_points.append(object_template.copy())
        image_points.append(corners.astype(np.float32))
        names.append(os.path.basename(path))
        original_images[path] = image

    if len(names) < 3:
        raise RuntimeError(
            f'Need at least 3 successful detections; found {len(names)}'
        )

    rms, camera_matrix, distortion, rotations, translations = (
        cv2.calibrateCamera(
            object_points,
            image_points,
            target_size,
            None,
            None
        )
    )

    per_image_error = {}

    for name, obj, img, rvec, tvec in zip(
        names, object_points, image_points,
        rotations, translations
    ):
        projected, _ = cv2.projectPoints(
            obj, rvec, tvec, camera_matrix, distortion
        )

        error = cv2.norm(
            img, projected, cv2.NORM_L2
        ) / (len(projected) ** 0.5)

        per_image_error[name] = float(error)

    # Generate undistortion comparison
    first_path = paths[0]
    original = original_images[first_path]

    undistorted = cv2.undistort(
        original, camera_matrix, distortion
    )

    comparison_path = os.path.join(
        os.path.dirname(output_json),
        'undistortion_comparison.jpg'
    )

    comparison = cv2.hconcat([original, undistorted])

    cv2.imwrite(comparison_path, comparison)

    results = {
        'used_images': names,
        'image_size': list(target_size),
        'pattern': list(pattern),
        'square_size_m': square_size_m,
        'rms_reprojection_error': float(rms),
        'camera_matrix': camera_matrix.tolist(),
        'distortion_coefficients': distortion.ravel().tolist(),
        'per_image_reprojection_error': per_image_error,
        'undistortion_comparison': comparison_path
    }

    with open(output_json, 'w') as f:
        json.dump(results, f, indent=2)

    return results

if __name__ == '__main__':
    main()
