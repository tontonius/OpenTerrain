"""Experimental, equally spaced colour bands using samples from one crop."""

import numpy as np


RGB_TO_LMS = np.array([
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
])
LMS_TO_LAB = np.array([
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
])
LAB_TO_LMS = np.linalg.inv(LMS_TO_LAB)
LMS_TO_RGB = np.linalg.inv(RGB_TO_LMS)
LUMA = np.array([0.2126, 0.7152, 0.0722])


def oklab(rgb):
    return np.cbrt(rgb @ RGB_TO_LMS.T) @ LMS_TO_LAB.T


def linear_rgb(lab):
    return np.clip(((lab @ LAB_TO_LMS.T) ** 3) @ LMS_TO_RGB.T, 0.0, 1.0)


def parse_anchor(color):
    rgb = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def cluster_colors(colors, count, rng):
    """Fit on a sample of the crop, weighting hue and chroma above lightness."""
    features = oklab(colors) * [0.45, 1, 1]
    pool = features[rng.choice(len(features), min(len(features), 12000), replace=False)]

    def distances(points, centers):
        return ((points[:, None] - np.array(centers)[None, :]) ** 2).sum(axis=-1)

    centers = [pool.mean(axis=0)]
    while len(centers) < count:
        weights = distances(pool, centers).min(axis=1)
        if weights.sum() == 0:
            raise ValueError("the crop has too few distinct colours")
        centers.append(pool[rng.choice(len(pool), p=weights / weights.sum())])
    for _ in range(24):
        labels = distances(pool, centers).argmin(axis=1)
        new = [pool[labels == i].mean(axis=0) if np.any(labels == i) else center
               for i, center in enumerate(centers)]
        if np.allclose(new, centers, atol=1e-5, rtol=0):
            break
        centers = new
    return distances(features, centers).argmin(axis=1)


def ordered_ramp(groups, length, rng=None):
    """Give each group one band and subdivide it along its ordering axis."""
    sizes = np.diff(np.linspace(0, length, len(groups) + 1, dtype=int))
    ramp = []
    for (colors, axis), size in zip(groups, sizes):
        order = np.argsort(axis, kind="stable")
        for chunk in np.array_split(order, size):
            if rng is None:
                ramp.append(np.median(colors[chunk], axis=0))
            else:
                ramp.append(colors[rng.choice(chunk)])
    return ramp


def build_bands(colors, elevation, slope, count, anchors):
    rng = np.random.default_rng(20261129)
    light = colors @ LUMA
    lo, hi = np.percentile(light, [1.0, 99.5])
    keep = (light >= lo) & (light <= hi)
    colors, elevation, slope = np.clip(colors[keep], 0, 1), elevation[keep], slope[keep]
    labels = cluster_colors(colors, count, rng)
    groups = [(colors[labels == i], elevation[labels == i], slope[labels == i]) for i in range(count)]
    if min(len(c) for c, _, _ in groups) < 256:
        raise ValueError("too few pixels in a colour group")
    groups.sort(key=lambda group: np.median(group[1]))

    if anchors:
        targets = oklab(np.stack([parse_anchor(color) for color in anchors]))
        graded = []
        for (c, e, s), target in zip(groups, targets, strict=True):
            lab = oklab(c)
            graded.append((linear_rgb(target + (lab - np.median(lab, axis=0)) * 0.70), e, s))
        groups = graded

    by_height = [(c, e) for c, e, _ in groups]
    by_light = sorted([(c, c @ LUMA) for c, _, _ in groups], key=lambda group: np.median(group[1]))
    rows, cols, slope_max = 16, 8, 64.0
    table = []
    for row in range(rows):
        c, _, s = groups[min(int((row + 0.5) * count / rows), count - 1)]
        ordered = np.argsort(s)
        # Take nearby measured slopes when a group has little or no data at a target slope.
        slope_indices = np.searchsorted(s[ordered], np.linspace(0, slope_max, cols))
        table.append([
            np.median(c[ordered[max(0, i - 32): min(len(c), i + 32)]], axis=0)
            for i in slope_indices
        ])
    return {
        "ramp": ordered_ramp(by_height, 32),
        "brightness": ordered_ramp(by_light, 32),
        "ramp_sampled": ordered_ramp(by_height, 256, rng),
        "brightness_sampled": ordered_ramp(by_light, 256, rng),
        "table": (rows, cols, slope_max, table),
        "centers": [np.median(c, axis=0) for c, _, _ in groups],
    }
