import cv2
import numpy as np
import os


def process_dominoes(image_path, output_dir="output"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image {image_path}")
        return

    # Work on a copy for visualization
    vis = img.copy()

    # 1. Preprocessing to find dominoes
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Bilateral filter to smooth grain but keep edges
    blurred = cv2.bilateralFilter(gray, 15, 75, 75)

    # Since dominoes are white, they should be the brightest part of the image.
    # Let's try a simple high-value threshold first.
    _, thresh = cv2.threshold(blurred, 200, 255, cv2.THRESH_BINARY)

    cv2.imwrite(os.path.join(output_dir, "1_thresh.jpg"), thresh)

    # Morphological operations to merge parts of the domino
    kernel = np.ones((15, 15), np.uint8)
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    cv2.imwrite(os.path.join(output_dir, "2_closed.jpg"), closed)

    # Find contours
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    domino_data = []
    domino_count = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 10000:  # Filter small shapes (adjust based on image size)
            continue

        # Bounding box and aspect ratio check
        rect = cv2.minAreaRect(cnt)
        (x, y), (w, h), angle = rect
        if w == 0 or h == 0:
            continue
        aspect_ratio = max(w, h) / min(w, h)

        # Dominoes are roughly 2:1
        if aspect_ratio < 1.5 or aspect_ratio > 2.5:
            continue

        # Get Dominant color of the contour to filter false positives
        mask = np.zeros(gray.shape, np.uint8)
        cv2.drawContours(mask, [cnt], -1, 255, -1)

        hsv_roi = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mean_hsv = cv2.mean(hsv_roi, mask=mask)

        # Dominoes are white: High V
        if mean_hsv[2] < 120:
            continue

        # Dominoes in this image seem to have some Saturation due to blue tint,
        # but wood is even more saturated or has different hue.
        # Let's be lenient on saturation but check area.
        if area < 100000:
            continue

        domino_count += 1

        # Perspective Transform
        box = cv2.boxPoints(rect)
        box = np.array(box, dtype="float32")

        # Sort points
        s = box.sum(axis=1)
        tl = box[np.argmin(s)]
        br = box[np.argmax(s)]
        diff = np.diff(box, axis=1)
        tr = box[np.argmin(diff)]
        bl = box[np.argmax(diff)]

        # Determine orientation
        w_dist = np.linalg.norm(tr - tl)
        h_dist = np.linalg.norm(bl - tl)

        if w_dist > h_dist:
            new_box = np.array([bl, tl, tr, br], dtype="float32")
        else:
            new_box = np.array([tl, tr, br, bl], dtype="float32")

        dst = np.array([[0, 0], [200, 0], [200, 400], [0, 400]], dtype="float32")
        M = cv2.getPerspectiveTransform(new_box, dst)
        warped = cv2.warpPerspective(img, M, (200, 400))

        cv2.imwrite(
            os.path.join(output_dir, f"domino_{domino_count}_warped.jpg"), warped
        )

        # 2. Pip Detection on warped
        # Use Grayscale for better contrast with colored pips
        warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

        # Adaptive thresholding to find pips (blobs darker than surroundings)
        pip_mask = cv2.adaptiveThreshold(
            warped_gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            51,
            15,
        )

        # Remove edges and divider
        pip_mask[180:220, :] = 0  # Divider
        pip_mask[:, 0:15] = 0  # Left
        pip_mask[:, 185:200] = 0  # Right
        pip_mask[0:15, :] = 0  # Top
        pip_mask[385:400, :] = 0  # Bottom

        # Morphological cleanup
        pip_mask = cv2.morphologyEx(pip_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        cv2.imwrite(
            os.path.join(output_dir, f"domino_{domino_count}_pip_mask.jpg"), pip_mask
        )

        # Split into two halves
        top_half = pip_mask[0:180, :]
        bottom_half = pip_mask[220:400, :]

        def count_pips_in_half(half):
            p_cnts, _ = cv2.findContours(
                half, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            count = 0
            for pc in p_cnts:
                p_a = cv2.contourArea(pc)
                if 150 < p_a < 3000:
                    count += 1
            return count

        pips_top = count_pips_in_half(top_half)
        pips_bottom = count_pips_in_half(bottom_half)
        pip_count = pips_top + pips_bottom

        # Draw on visualization
        box_int = np.int64(box)
        cv2.drawContours(vis, [box_int], 0, (0, 255, 0), 3)
        cv2.putText(
            vis,
            f"D{domino_count}: {pips_top}/{pips_bottom}",
            (int(x), int(y)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2,
        )

        domino_data.append(
            {
                "id": domino_count,
                "pips": pip_count,
                "pips_top": pips_top,
                "pips_bottom": pips_bottom,
                "rect": rect,
            }
        )

    # Save visualization
    cv2.imwrite(os.path.join(output_dir, "detection_result.jpg"), vis)

    # Print Summary
    print("-" * 30)
    print(f"Total Dominoes found: {domino_count}")
    total_pips = sum(d["pips"] for d in domino_data)
    for d in domino_data:
        print(f"Domino {d['id']}: {d['pips']} pips")
    print("-" * 30)
    print(f"Total pips in image: {total_pips}")
    print("-" * 30)

    return domino_data


if __name__ == "__main__":
    img_path = "/Users/spadnos/dev/dominoes/data/processed/dominoes.jpg"
    process_dominoes(img_path)
