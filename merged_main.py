import os
import re
import math
import subprocess
import cv2
import numpy as np
import rawpy
import exifread
import lensfunpy


# RAW formats that must be converted to a camera-colored JPEG first. Anything not
# in this set (e.g. an already-developed .jpg/.tif) skips conversion and is sent
# straight to lens correction.
RAW_EXTENSIONS = (
    ".3fr", ".ari", ".arw", ".bay", ".cap", ".ce1", ".ce2", ".cr2", ".cr3",
    ".crw", ".cs1", ".dcr", ".dcs", ".dng", ".drf", ".erf", ".fff", ".gpr",
    ".iiq", ".k25", ".kdc", ".mdc", ".mef", ".mfw", ".mos", ".mrw", ".nef",
    ".nrw", ".orf", ".pef", ".ptx", ".pxn", ".raf", ".raw", ".rw2", ".rwl",
    ".rwz", ".sr2", ".srf", ".srw", ".x3f",
)

# Already-developed image formats that skip conversion and go straight to lens
# correction. Together with RAW_EXTENSIONS these define everything the batch
# processor will pick up from an input folder.
DEVELOPED_EXTENSIONS = (".jpg", ".jpeg", ".tif", ".tiff", ".png")
IMAGE_EXTENSIONS = RAW_EXTENSIONS + DEVELOPED_EXTENSIONS


def _first_numeric_value(tag, default=None):
    """Convert the first EXIF value (including Ratio values) to float safely."""
    if tag is None:
        return default

    values = getattr(tag, "values", None)
    value = values[0] if values else tag

    try:
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        text = str(value).strip()
        if "/" in text:
            numerator, denominator = text.split("/", 1)
            try:
                return float(numerator) / float(denominator)
            except (TypeError, ValueError, ZeroDivisionError):
                pass
    return default


def _normalize_name(value: str | None) -> str:
    """Normalize camera/lens names for reliable loose-match ranking."""
    if not value:
        return ""
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def _select_camera(db: lensfunpy.Database, maker: str | None, model: str | None):
    """Return the closest camera match instead of trusting loose-search order."""
    cameras = db.find_cameras(maker, model, loose_search=True)
    if not cameras:
        return None

    wanted_maker = _normalize_name(maker)
    wanted_model = _normalize_name(model)

    def score(camera):
        camera_maker = _normalize_name(camera.maker)
        camera_model = _normalize_name(camera.model)
        model_score = (
            3 if camera_model == wanted_model
            else 2 if wanted_model and camera_model.endswith(wanted_model)
            else 1 if wanted_model and wanted_model in camera_model
            else 0
        )
        maker_score = (
            2 if camera_maker == wanted_maker
            else 1 if wanted_maker and wanted_maker in camera_maker
            else 0
        )
        return model_score, maker_score, getattr(camera, "score", 0)

    return max(cameras, key=score)


def _infer_lens_from_spec(db: lensfunpy.Database, camera, metadata: dict):
    """
    Infer a lens only when the RAW MakerNote specification yields a unique match.

    This is deliberately conservative: applying the wrong distortion profile is
    worse than returning a clear error.
    """
    min_focal = metadata.get("lens_min_focal")
    max_focal = metadata.get("lens_max_focal")
    wide_aperture = metadata.get("lens_wide_aperture")

    if min_focal is None or max_focal is None or wide_aperture is None:
        return None

    candidates = []
    for lens in db.find_lenses(camera):
        if (
            abs(lens.min_focal - min_focal) <= 0.05
            and abs(lens.max_focal - max_focal) <= 0.05
            and lens.min_aperture is not None
            and abs(lens.min_aperture - wide_aperture) <= 0.1
        ):
            candidates.append(lens)

    if len(candidates) == 1:
        return candidates[0]

    # Nikon LensType bit 7 means AF-P. Use it only to break an otherwise
    # specification-identical tie, never as a broad guess.
    lens_type = metadata.get("lens_type")
    if lens_type is not None and int(lens_type) & 0x80:
        af_p_candidates = [
            lens for lens in candidates
            if "af-p" in lens.model.casefold() or "afp" in _normalize_name(lens.model)
        ]
        if len(af_p_candidates) == 1:
            return af_p_candidates[0]

    return None


def extract_nef_metadata(image_path: str) -> dict:
    """
    Extracts camera and lens metadata directly from the RAW file headers.
    """
    metadata = {
        "maker": None,
        "model": None,
        "lens_model": None,
        "focal_length": 50.0,
        "aperture": 4.0,
        "distance": 10.0,
        "lens_type": None,
        "lens_min_focal": None,
        "lens_max_focal": None,
        "lens_wide_aperture": None,
        "lens_tele_aperture": None,
    }

    with open(image_path, 'rb') as f:
        # Nikon lens specifications live in MakerNote data, which is skipped
        # when details=False.
        tags = exifread.process_file(f, details=True)

    if 'Image Make' in tags:
        maker = str(tags['Image Make']).strip()
        if "NIKON" in maker.upper():
            maker = "Nikon"
        metadata["maker"] = maker

    if 'Image Model' in tags:
        model = str(tags['Image Model']).strip()
        # Clean up repeated vendor prefix nomenclature (e.g., "NIKON D7500" -> "D7500")
        if model.upper().startswith("NIKON "):
            model = model[6:].strip()
        metadata["model"] = model

    possible_lens_tags = [
        'EXIF LensModel', 'EXIF LensName', 'Image LensModel',
        'MakerNote LensType', 'MakerNote LensModel', 'EXIF LensName'
    ]
    for lens_tag in possible_lens_tags:
        # LensType is numeric feature flags, not a human-readable model.
        if lens_tag == 'MakerNote LensType':
            continue
        if lens_tag in tags and str(tags[lens_tag]).strip() not in ('', 'None', 'Unknown'):
            metadata["lens_model"] = str(tags[lens_tag]).strip()
            break

    metadata["focal_length"] = _first_numeric_value(
        tags.get('EXIF FocalLength'), metadata["focal_length"]
    )
    metadata["aperture"] = _first_numeric_value(
        tags.get('EXIF FNumber'), metadata["aperture"]
    )
    metadata["distance"] = _first_numeric_value(
        tags.get('EXIF SubjectDistance'), metadata["distance"]
    )
    metadata["lens_type"] = _first_numeric_value(tags.get('MakerNote LensType'))

    lens_spec = tags.get('MakerNote LensMinMaxFocalMaxAperture')
    lens_values = getattr(lens_spec, "values", None)
    if lens_values and len(lens_values) >= 4:
        metadata["lens_min_focal"] = _first_numeric_value(lens_values[0])
        metadata["lens_max_focal"] = _first_numeric_value(lens_values[1])
        metadata["lens_wide_aperture"] = _first_numeric_value(lens_values[2])
        metadata["lens_tele_aperture"] = _first_numeric_value(lens_values[3])

    return metadata


def crop_black_borders(undistorted_image: np.ndarray, undist_coords: np.ndarray) -> np.ndarray:
    """
    Analyzes the lens transformation map to find the largest clean inner rectangle,
    cropping out the warped black borders automatically.
    """
    h, w = undistorted_image.shape[:2]
    x_coords = undist_coords[..., 0]
    y_coords = undist_coords[..., 1]

    valid_mask = (x_coords >= 0) & (x_coords <= w - 1) & (y_coords >= 0) & (y_coords <= h - 1)
    mask_uint8 = (valid_mask * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return undistorted_image

    largest_contour = max(contours, key=cv2.contourArea)
    x, y, bounding_w, bounding_h = cv2.boundingRect(largest_contour)

    pad_w = int(bounding_w * 0.015)
    pad_h = int(bounding_h * 0.015)

    crop_x1 = max(0, x + pad_w)
    crop_y1 = max(0, y + pad_h)
    crop_x2 = min(w, x + bounding_w - pad_w)
    crop_y2 = min(h, y + bounding_h - pad_h)

    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        return undistorted_image

    return undistorted_image[crop_y1:crop_y2, crop_x1:crop_x2]


def linear_16bit_to_srgb_8bit(image: np.ndarray) -> np.ndarray:
    """Convert linear 16-bit RGB/BGR values to display-ready 8-bit sRGB."""
    linear = image.astype(np.float32) / np.float32(65535.0)
    srgb = np.where(
        linear <= 0.0031308,
        linear * 12.92,
        1.055 * np.power(linear, 1.0 / 2.4) - 0.055,
    )
    return np.clip(srgb * 255.0 + 0.5, 0, 255).astype(np.uint8)



# ---- Tunable, conservative thresholds -------------------------------------
_ANGLE_TOL_DEG = 25.0        # how far from pure vertical/horizontal a segment may be
_MIN_LEN_FRAC = 0.04         # ignore segments shorter than this fraction of the diagonal
_RANSAC_ITERS = 600
_INLIER_COS_TOL = 0.9986     # ~3 deg: segment-direction vs direction-to-VP agreement
_MIN_VERT_INLIERS = 8        # need this many supporting lines to trust a VP
_MIN_HORIZ_INLIERS = 8
_MAX_CORRECTION_DEG = 45.0   # refuse implausibly large warps (likely a misdetection)
_MIN_CORRECTION_DEG = 0.30   # below this, the image is already upright -> do nothing
_DEFAULT_STRENGTH = 0.5      # ACR 'Auto'-style: partial, balanced correction (0..1)
_DEFAULT_MAX_ZOOM = 1.25     # never zoom/crop more than this to fill (keeps >=80%)


def _detect_segments(gray):
    try:
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        lines = lsd.detect(gray)[0]
        if lines is not None and len(lines):
            return lines.reshape(-1, 4).astype(np.float64)
    except Exception:
        pass
    edges = cv2.Canny(gray, 60, 180)
    minlen = max(20.0, 0.04 * math.hypot(*gray.shape[::-1]))
    h = cv2.HoughLinesP(edges, 1, np.pi / 180.0, 80,
                        minLineLength=minlen, maxLineGap=10)
    if h is None:
        return np.empty((0, 4))
    return h.reshape(-1, 4).astype(np.float64)


def _classify(segs, diag):
    min_len = _MIN_LEN_FRAC * diag
    vert, horiz = [], []
    for x1, y1, x2, y2 in segs:
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < min_len:
            continue
        ang = math.degrees(math.atan2(abs(dy), abs(dx)))  # 0=horiz, 90=vert
        if ang >= 90 - _ANGLE_TOL_DEG:
            vert.append((x1, y1, x2, y2))
        elif ang <= _ANGLE_TOL_DEG:
            horiz.append((x1, y1, x2, y2))
    return vert, horiz


def _seg_line(s):
    p1 = np.array([s[0], s[1], 1.0])
    p2 = np.array([s[2], s[3], 1.0])
    l = np.cross(p1, p2)
    n = math.hypot(l[0], l[1])
    return l / n if n > 1e-9 else None


def _seg_dir_mid(s):
    dx, dy = s[2] - s[0], s[3] - s[1]
    n = math.hypot(dx, dy)
    d = np.array([dx / n, dy / n])
    mid = np.array([(s[0] + s[2]) / 2.0, (s[1] + s[3]) / 2.0])
    return d, mid


def _estimate_vp(segs):
    """RANSAC vanishing point (homogeneous) from a family of segments."""
    if len(segs) < 2:
        return None, 0
    lines, dirs, mids = [], [], []
    for s in segs:
        l = _seg_line(s)
        if l is None:
            continue
        d, m = _seg_dir_mid(s)
        lines.append(l); dirs.append(d); mids.append(m)
    if len(lines) < 2:
        return None, 0
    lines = np.array(lines); dirs = np.array(dirs); mids = np.array(mids)
    n = len(lines)
    rng = np.random.default_rng(12345)
    best_inliers, best_vp = None, None
    best_count = 0
    for _ in range(_RANSAC_ITERS):
        i, j = rng.integers(0, n, 2)
        if i == j:
            continue
        vp = np.cross(lines[i], lines[j])
        if abs(vp[2]) < 1e-6:
            # VP near infinity -> treat as direction
            if np.hypot(vp[0], vp[1]) < 1e-9:
                continue
            vdir = np.array([vp[0], vp[1]])
            vdir /= np.hypot(*vdir)
            cos = np.abs(dirs @ vdir)
        else:
            pt = vp[:2] / vp[2]
            toward = pt[None, :] - mids
            norms = np.hypot(toward[:, 0], toward[:, 1])
            ok = norms > 1e-6
            cos = np.zeros(n)
            tn = toward[ok] / norms[ok, None]
            cos[ok] = np.abs(np.sum(dirs[ok] * tn, axis=1))
        inliers = cos >= _INLIER_COS_TOL
        c = int(inliers.sum())
        if c > best_count:
            best_count, best_inliers, best_vp = c, inliers, vp
    if best_vp is None or best_count < 2:
        return None, 0
    # Refine: VP is null-space of inlier lines (SVD)
    L = lines[best_inliers]
    _, _, vt = np.linalg.svd(L)
    vp = vt[-1]
    return vp, best_count


def _intrinsics(w, h, focal_mm, crop_factor):
    if not focal_mm or focal_mm <= 0:
        focal_mm = 50.0
    if not crop_factor or crop_factor <= 0:
        crop_factor = 1.0
    sensor_w = 36.0 / crop_factor          # full-frame width is 36 mm
    f_px = focal_mm * (w / sensor_w)
    K = np.array([[f_px, 0, w / 2.0],
                  [0, f_px, h / 2.0],
                  [0, 0, 1.0]])
    return K


def _rot_align(a, b):
    """Minimal rotation matrix sending unit vector a to unit vector b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    c = float(np.dot(a, b))
    if s < 1e-9:
        return np.eye(3) if c > 0 else -np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))


def auto_upright_correction(image, focal_length_mm, crop_factor,
                            strength=_DEFAULT_STRENGTH,
                            max_zoom=_DEFAULT_MAX_ZOOM, debug=False):
    """Make verticals vertical / horizontals horizontal via vanishing points.

    Returns a corrected (and re-cropped) image, or the original image unchanged
    when there is no reliable straight-line reference to lock onto.
    """
    h, w = image.shape[:2]
    diag = math.hypot(w, h)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    segs = _detect_segments(gray)
    if len(segs) == 0:
        return (image, "no-segments") if debug else image
    vert, horiz = _classify(segs, diag)

    K = _intrinsics(w, h, focal_length_mm, crop_factor)
    Kinv = np.linalg.inv(K)

    vp_v, nv = _estimate_vp(vert)
    vp_h, nh = _estimate_vp(horiz)

    have_v = vp_v is not None and nv >= _MIN_VERT_INLIERS
    have_h = vp_h is not None and nh >= _MIN_HORIZ_INLIERS

    if not have_v and not have_h:
        return (image, "low-confidence") if debug else image

    # Back-project VPs into 3D camera-ray directions.
    up_cam = right_cam = None
    if have_v:
        up_cam = Kinv @ vp_v
        up_cam /= np.linalg.norm(up_cam)
        if up_cam[1] > 0:           # point the "up" ray upward (image -y)
            up_cam = -up_cam
    if have_h:
        right_cam = Kinv @ vp_h
        right_cam /= np.linalg.norm(right_cam)
        if right_cam[0] < 0:        # point the "right" ray to +x
            right_cam = -right_cam

    if have_v and have_h and abs(float(np.dot(up_cam, right_cam))) < 0.25:
        # Two-VP rectification: map the camera-observed world axes onto the
        # canonical image axes (X right, Y up = -y, Z forward).
        x_axis = right_cam / np.linalg.norm(right_cam)
        y_axis = up_cam - float(up_cam @ x_axis) * x_axis
        y_axis /= np.linalg.norm(y_axis)
        z_axis = np.cross(x_axis, y_axis); z_axis /= np.linalg.norm(z_axis)
        A = np.column_stack([x_axis, y_axis, z_axis])
        B = np.array([[1.0, 0.0, 0.0],
                      [0.0, -1.0, 0.0],
                      [0.0, 0.0, -1.0]])
        R = B @ A.T
    elif have_v:
        R = _rot_align(up_cam, np.array([0.0, -1.0, 0.0]))
    else:
        R = _rot_align(right_cam, np.array([1.0, 0.0, 0.0]))

    # Reject implausibly large corrections (likely a misdetection).
    angle = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))
    if angle > _MAX_CORRECTION_DEG:
        return (image, f"too-large({angle:.1f})") if debug else image
    # Negligible tilt: leave the image exactly as-is (no warp, no re-crop).
    if angle < _MIN_CORRECTION_DEG:
        return (image, f"no-op({angle:.2f})") if debug else image

    # ACR 'Auto'-style partial correction: apply only a fraction of the full
    # rectifying rotation, so verticals are *eased* toward vertical rather than
    # forced dead-straight. On top of the user's chosen strength, the amount is
    # automatically reduced if needed so that filling the frame never requires
    # zooming/cropping more than `max_zoom` (so we never "cut too much").
    strength = max(0.0, min(1.0, float(strength)))
    max_zoom = max(1.0, float(max_zoom))
    min_scale = 1.0 / max_zoom
    rvec_full, _ = cv2.Rodrigues(R)

    def H_at(t):
        Rt, _ = cv2.Rodrigues(rvec_full * t)
        return K @ Rt @ Kinv

    # Largest correction fraction t in [0, strength] whose fill-scale >= min_scale.
    lo, hi = 0.0, strength
    s_hi = _scale_to_fill(H_at(hi), w, h)
    if s_hi is not None and s_hi >= min_scale:
        t = hi                      # full requested strength fits within max_zoom
    else:
        for _ in range(28):         # back off until the zoom cap is satisfied
            mid = (lo + hi) / 2.0
            sm = _scale_to_fill(H_at(mid), w, h)
            if sm is not None and sm >= min_scale:
                lo = mid
            else:
                hi = mid
        t = lo

    applied = angle * t
    if applied < _MIN_CORRECTION_DEG:
        return (image, f"no-op(applied={applied:.2f})") if debug else image

    H = H_at(t)
    s = _scale_to_fill(H, w, h)
    if s is None:
        return (image, "skip-fill") if debug else image
    s = min(1.0, max(min_scale, s))
    warped = cv2.warpPerspective(image, H, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    cw, ch = int(round(s * w)), int(round(s * h))
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    crop = warped[y0:y0 + ch, x0:x0 + cw]
    out = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
    info = (f"ok(full={angle:.1f},applied={applied:.1f},t={t:.2f},"
            f"zoom={1/s:.2f}x,v={nv},h={nh})")
    return (out, info) if debug else out


def _point_in_quad(p, quad):
    x, y = p
    inside = False
    n = len(quad)
    j = n - 1
    for i in range(n):
        xi, yi = quad[i]
        xj, yj = quad[j]
        if ((yi > y) != (yj > y)) and \
           (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _scale_to_fill(H, w, h):
    """Largest centered rectangle of aspect w:h that fits inside the valid
    (warped) image region. Returns the scale fraction s in (0,1], or None."""
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    quad = []
    for (x, y) in src:
        v = H @ np.array([x, y, 1.0])
        quad.append((v[0] / v[2], v[1] / v[2]))
    cx, cy = w / 2.0, h / 2.0

    def fits(sc):
        hw, hh = sc * w / 2.0, sc * h / 2.0
        corners = [(cx - hw, cy - hh), (cx + hw, cy - hh),
                   (cx + hw, cy + hh), (cx - hw, cy + hh)]
        return all(_point_in_quad(c, quad) for c in corners)

    if not fits(0.05):
        return None
    lo, hi = 0.05, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2.0
        if fits(mid):
            lo = mid
        else:
            hi = mid
    return lo


def _largest_interior_rectangle(mask):
    """Largest all-True axis-aligned rectangle. Computed on a downscaled mask
    for speed, then scaled back to full resolution."""
    H, W = mask.shape
    scale = max(1.0, max(H, W) / 800.0)
    sh, sw = int(round(H / scale)), int(round(W / scale))
    small = cv2.resize(mask.astype(np.uint8), (sw, sh),
                       interpolation=cv2.INTER_NEAREST).astype(bool)

    best_area = 0
    best = None
    height = np.zeros(sw, dtype=np.int32)
    for i in range(sh):
        row = small[i]
        height = np.where(row, height + 1, 0)
        h2 = np.append(height, 0)
        stack = []
        for k in range(len(h2)):
            start = k
            while stack and stack[-1][1] > h2[k]:
                idx, ht = stack.pop()
                area = ht * (k - idx)
                if area > best_area:
                    best_area = area
                    best = (idx, i - ht + 1, k - idx, ht)
                start = idx
            stack.append((start, h2[k]))
    if best is None or best_area == 0:
        return None
    x, y, rw, rh = best
    # scale back; shrink slightly to stay strictly inside valid pixels
    X = int(math.ceil(x * scale)); Y = int(math.ceil(y * scale))
    RW = int(math.floor(rw * scale)); RH = int(math.floor(rh * scale))
    pad_w = max(1, int(0.005 * RW)); pad_h = max(1, int(0.005 * RH))
    X += pad_w; Y += pad_h; RW -= 2 * pad_w; RH -= 2 * pad_h
    if RW <= 0 or RH <= 0:
        return None
    return (X, Y, RW, RH)


def convert_raw_to_jpg_and_consume_source(
    input_raw_path, output_jpg_path, adobe_dng_cli, exiftool_executable
):
    """Converts a single RAW format file to its exact full-size, camera-colored JPEG
    using local portable binaries, then deletes the original source file.
    """

    base_dir = os.path.dirname(input_raw_path) or "."
    base_name = os.path.splitext(os.path.basename(input_raw_path))[0]

    temp_dng_name = f"{base_name}_temp_conversion.dng"
    temp_dng_path = os.path.join(base_dir, temp_dng_name)

    # Step 1: Execute standard lossless DNG wrap to stabilize the raw header
    dng_cmd = [
        adobe_dng_cli,
        "-c",
        "-p2",  # Instructs Adobe to embed a full-size preview block
        "-fl",
        "-o",
        temp_dng_name,
        input_raw_path,
    ]

    success = False
    try:
        print(f"Normalizing RAW data map for: {base_name}")
        subprocess.run(dng_cmd, check=True, stdout=subprocess.PIPE)

        if not os.path.exists(temp_dng_path):
            raise FileNotFoundError("DNG construction pipeline timed out.")

        # Step 2: Extract the absolute maximum embedded image data block
        extract_cmd = [
            exiftool_executable,
            "-b",
            "-JpgFromRaw",
            "-PreviewImage",
            temp_dng_path,
        ]

        with open(output_jpg_path, "wb") as out_file:
            subprocess.run(extract_cmd, stdout=out_file, check=True)

        print(f"✓ Success! Perfect JPG created at: {output_jpg_path}")
        success = True

    except subprocess.CalledProcessError as e:
        print(f"✗ Extraction failed for {base_name}. Error: {e}")
        success = False

    finally:
        # Step 3: Global Data Cleanup
        if os.path.exists(temp_dng_path):
            os.remove(temp_dng_path)

        # Consume the original raw file only if the output JPEG was fully generated
        if success and os.path.exists(input_raw_path):
            os.remove(input_raw_path)
            print(f"Cleanup: Consumed source raw file ({input_raw_path})")

    return success


def raw_lens_correction_pipeline(
    input_raw_path: str,
    output_image_path: str,
    adobe_dng_cli: str,
    exiftool_executable: str,
    enable_perspective: bool = True,
    perspective_strength: float = _DEFAULT_STRENGTH,
    perspective_max_zoom: float = _DEFAULT_MAX_ZOOM,
) -> bool:
    """
    End-to-end pipeline that merges the two solo workflows:

      1. Read EXIF from the source image and match the camera/lens in Lensfun.
      2. If the source is a RAW file, convert it to a full-size, camera-colored
         JPEG (Adobe DNG + exiftool). If it is already a developed image
         (e.g. .jpg/.tif), skip conversion and use it directly.
      3. Apply Lensfun geometric distortion correction onto that image.
      4. Optionally auto-straighten verticals/horizontals (perspective/upright)
         using detected vanishing points, when a reliable line reference exists.
    """
    if not os.path.exists(input_raw_path):
        print(f"[!] Error: Source file not found at {input_raw_path}")
        return False

    is_raw = os.path.splitext(input_raw_path)[1].casefold() in RAW_EXTENSIONS
    print(
        f"[+] Processing {'RAW' if is_raw else 'Image'} File: "
        f"{os.path.basename(input_raw_path)}"
    )

    # 1. Parse EXIF data from the source (must happen before a RAW is consumed)
    meta = extract_nef_metadata(input_raw_path)
    print(f"    -> Parsed Metadata | Maker: {meta['maker']} | Model: {meta['model']} | Lens Tag: {meta['lens_model']}")
    print(f"    -> Target Settings | Focal Length: {meta['focal_length']}mm | Aperture: f/{meta['aperture']}")
    if meta["lens_min_focal"] is not None:
        print(
            "    -> MakerNote Lens  | "
            f"{meta['lens_min_focal']:g}-{meta['lens_max_focal']:g}mm "
            f"f/{meta['lens_wide_aperture']:g}-{meta['lens_tele_aperture']:g}"
        )

    # 2. Match profiles in Lensfun Database
    db = lensfunpy.Database()

    camera = _select_camera(db, meta["maker"], meta["model"])

    if camera:
        print(f"    -> Camera Matched  | {camera.maker} {camera.model} (Crop Factor: {camera.crop_factor})")
    else:
        print(
            f"    -> Note: Camera profile '{meta['maker']} {meta['model']}' was not "
            "found in the Lensfun database. Lens distortion correction will be "
            "skipped (color + perspective are still applied)."
        )

    lens = None
    if camera and meta["lens_model"]:
        # Camera maker and lens maker are not necessarily the same (for example,
        # a Sigma lens on a Nikon body), so do not constrain maker here.
        lenses = db.find_lenses(
            camera, lens=meta["lens_model"], loose_search=True
        )
        if lenses:
            lens = max(lenses, key=lambda item: getattr(item, "score", 0))

    if camera and not lens:
        lens = _infer_lens_from_spec(db, camera, meta)

    if lens:
        print(f"    -> Lens Matched    | {lens.maker} {lens.model}")
    else:
        print(
            "    -> Note: No unambiguous Lensfun profile for this lens. Skipping "
            "lens distortion correction (refusing to apply an arbitrary profile); "
            "color + perspective are still applied."
        )

    # Lens distortion correction requires both a camera and a matched lens.
    do_distortion = camera is not None and lens is not None
    crop_factor = camera.crop_factor if camera is not None else 1.0

    # 3. Prepare the image to correct.
    #    - RAW source: convert to a full-size, camera-colored JPEG using the
    #      portable converter workflow (produces correct colors and consumes the
    #      original RAW source on success).
    #    - Non-RAW source (already developed): skip conversion and use it as-is.
    output_directory = os.path.dirname(os.path.abspath(output_image_path))
    os.makedirs(output_directory, exist_ok=True)

    intermediate_jpg_path = None
    if is_raw:
        intermediate_jpg_path = (
            os.path.splitext(output_image_path)[0] + "_camera_color.jpg"
        )

        print("    -> Converting RAW to camera-colored JPEG...")
        converted = convert_raw_to_jpg_and_consume_source(
            input_raw_path=input_raw_path,
            output_jpg_path=intermediate_jpg_path,
            adobe_dng_cli=adobe_dng_cli,
            exiftool_executable=exiftool_executable,
        )
        if not converted:
            print("[!] Error: RAW to JPEG conversion failed. Aborting lens correction.")
            return False

        source_image_path = intermediate_jpg_path
    else:
        print("    -> Non-RAW source detected. Skipping conversion.")
        source_image_path = input_raw_path

    # 4. Load the image to correct (8-bit BGR)
    print("    -> Loading image for lens correction...")
    img_bgr = cv2.imread(source_image_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        print(f"[!] Error: Could not read the image: {source_image_path}")
        return False

    height, width = img_bgr.shape[:2]

    # 5. Lens distortion correction (only when a Lensfun profile is available).
    if do_distortion:
        modifier = lensfunpy.Modifier(lens, camera.crop_factor, width, height)
        modifier.initialize(
            focal=meta["focal_length"],
            aperture=meta["aperture"],
            distance=meta["distance"],
            # lensfunpy 1.18 accepts NumPy scalar types, but its internal lookup
            # rejects an equivalent dtype instance (dtype('uint8')).
            pixel_format=img_bgr.dtype.type,
            flags=lensfunpy.ModifyFlags.DISTORTION | lensfunpy.ModifyFlags.SCALE,
        )

        print("    -> Calculating lens distortion mapping vectors...")
        undist_coords = modifier.apply_geometry_distortion()
        if undist_coords is None:
            print(
                "    -> Note: profile has no usable geometry calibration at this "
                "focal length. Skipping lens distortion correction."
            )
            final_cropped_img = img_bgr
        else:
            # 6. Remap pixels using high-fidelity linear interpolation
            print("    -> Remapping pixel geometry...")
            undistorted_img = cv2.remap(
                img_bgr,
                undist_coords,
                None,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )

            # 7. Crop out the resulting warped black outer edges
            print("    -> Executing automated edge-border cropping...")
            final_cropped_img = crop_black_borders(undistorted_img, undist_coords)
    else:
        print("    -> Skipping lens distortion correction (no Lensfun profile).")
        final_cropped_img = img_bgr

    # 7b. Auto perspective (upright) correction. Runs AFTER any distortion
    #     correction (so detected lines are already straight) and only when a
    #     reliable vertical/horizontal reference exists; otherwise the image is
    #     returned unchanged. This straightens converging verticals and levels
    #     horizons.
    if enable_perspective:
        print("    -> Auto-straightening verticals/horizontals (perspective)...")
        final_cropped_img = auto_upright_correction(
            final_cropped_img, meta["focal_length"], crop_factor,
            strength=perspective_strength, max_zoom=perspective_max_zoom
        )

    # 8. Write the corrected image in the requested format
    output_extension = os.path.splitext(output_image_path)[1].casefold()

    if output_extension in {".jpg", ".jpeg"}:
        print(f"    -> Saving display-ready JPEG to: {output_image_path}")
        saved = cv2.imwrite(
            output_image_path,
            final_cropped_img,
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )
    elif output_extension in {".tif", ".tiff"}:
        print(
            "    -> Saving uncompressed TIFF to: "
            f"{output_image_path}"
        )
        saved = cv2.imwrite(
            output_image_path,
            final_cropped_img,
            [
                cv2.IMWRITE_TIFF_COMPRESSION,
                cv2.IMWRITE_TIFF_COMPRESSION_NONE,
                cv2.IMWRITE_TIFF_PREDICTOR,
                cv2.IMWRITE_TIFF_PREDICTOR_NONE,
            ],
        )
    else:
        print(
            f"[!] Error: Unsupported output extension '{output_extension}'. "
            "Use .jpg, .jpeg, .tif, or .tiff."
        )
        return False

    if not saved:
        print(f"[!] Error: OpenCV failed to write the image: {output_image_path}")
        return False

    # 8b. Non-RAW source: OpenCV re-encodes the JPEG without the original ICC
    #     color profile, which makes a wide-gamut (e.g. Adobe RGB) image render
    #     as sRGB and shift color. Copy the source profile back so the corrected
    #     image keeps the exact same colors as the input. (RAW path is sRGB
    #     already, so it is intentionally left untouched.)
    if not is_raw:
        print("    -> Restoring original color profile (ICC) from source...")
        try:
            subprocess.run(
                [
                    exiftool_executable,
                    "-tagsFromFile",
                    input_raw_path,
                    "-ICC_Profile",
                    "-overwrite_original",
                    output_image_path,
                ],
                check=True,
                stdout=subprocess.PIPE,
            )
        except (OSError, subprocess.SubprocessError) as e:
            print(f"[!] Warning: Could not copy ICC color profile. Error: {e}")

    # 9. Remove the intermediate camera-colored JPEG (keep only the final result).
    #    Only applies when a RAW was converted; a non-RAW source is never deleted.
    if (
        intermediate_jpg_path is not None
        and os.path.exists(intermediate_jpg_path)
        and os.path.abspath(intermediate_jpg_path) != os.path.abspath(output_image_path)
    ):
        os.remove(intermediate_jpg_path)

    print("[+=] Color + lens + perspective correction pipeline successfully completed.\n")
    return True


def process_input_folder(
    input_folder: str,
    results_folder: str,
    adobe_dng_cli: str,
    exiftool_executable: str,
    enable_perspective: bool = True,
    perspective_strength: float = _DEFAULT_STRENGTH,
    perspective_max_zoom: float = _DEFAULT_MAX_ZOOM,
) -> bool:
    """
    Process every supported image inside ``input_folder`` (recursively) and save
    the color-, lens- and perspective-corrected JPEG of each into
    ``results_folder``.
    """
    if not os.path.exists(input_folder):
        print(f"[!] Error: Input folder not found: {input_folder}")
        return False

    os.makedirs(results_folder, exist_ok=True)

    # Collect every supported image first so the summary count is accurate.
    image_files = []
    for current_dir, _subfolders, files in os.walk(input_folder):
        for file in files:
            if os.path.splitext(file)[1].casefold() in IMAGE_EXTENSIONS:
                image_files.append(os.path.join(current_dir, file))

    print(f"--- Found {len(image_files)} image(s) in: {input_folder} ---\n")

    succeeded = 0
    failed = 0
    for input_path in image_files:
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        output_path = os.path.join(results_folder, base_name + ".jpg")

        if raw_lens_correction_pipeline(
            input_path,
            output_path,
            adobe_dng_cli,
            exiftool_executable,
            enable_perspective=enable_perspective,
            perspective_strength=perspective_strength,
            perspective_max_zoom=perspective_max_zoom,
        ):
            succeeded += 1
        else:
            failed += 1

    print(
        f"--- Batch finished | {succeeded} succeeded, {failed} failed, "
        f"results saved in: {results_folder} ---"
    )
    return failed == 0


if __name__ == "__main__":
    # Point this to the folder holding the images you want to process.
    INPUT_FOLDER = r"C:\Users\faiza\Downloads\prespective correction 1"

    # Set to False to disable automatic vertical/horizontal (perspective) straightening.
    ENABLE_PERSPECTIVE = True
    # How strong the perspective straightening is (0..1). Lower = gentler.
    PERSPECTIVE_STRENGTH = 0.5
    # Never crop/zoom more than this to fill the frame (1.25 keeps >=80% of the image).
    PERSPECTIVE_MAX_ZOOM = 1.25

    # Portable binaries live inside the PortableImageConverter folder.
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    CONVERTER_DIR = os.path.join(SCRIPT_DIR, "PortableImageConverter")
    ADOBE_DNG_CLI = os.path.join(CONVERTER_DIR, "adobe_bin", "Adobe DNG Converter.exe")
    EXIFTOOL_EXECUTABLE = os.path.join(CONVERTER_DIR, "exiftool.exe")

    RESULTS_FOLDER = os.path.join(SCRIPT_DIR, "results1")

    raise SystemExit(
        0 if process_input_folder(
            INPUT_FOLDER,
            RESULTS_FOLDER,
            ADOBE_DNG_CLI,
            EXIFTOOL_EXECUTABLE,
            enable_perspective=ENABLE_PERSPECTIVE,
            perspective_strength=PERSPECTIVE_STRENGTH,
            perspective_max_zoom=PERSPECTIVE_MAX_ZOOM,
        ) else 1
    )
